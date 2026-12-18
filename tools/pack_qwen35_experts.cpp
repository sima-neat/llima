// Convert the shared Qwen3.5 n1/n128 bank once using the runtime's exact rounding.
#include "language/ExpertRequantize.hpp"

#include <array>
#include <future>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
using Json = nlohmann::json;
using simaai::llima::ExpertRequantizer;

namespace {
constexpr int layers = 40;
constexpr int experts = 256;
constexpr size_t batch = 16;
constexpr uint64_t reserve_bytes = 6ULL << 30;

Json read_index(const fs::path& source, int width) {
    const auto path = source / ("n" + std::to_string(width)) / "index.json";
    std::ifstream stream(path);
    auto index = Json::parse(stream);
    if (index.at("format") != "sima-llima-expert-records/2"
        || index.at("source_model") != "Qwen/Qwen3.5-35B-A3B"
        || index.at("precision") != "A_BF16_W_INT8"
        || index.at("num_tokens") != width || index.at("num_layers") != layers
        || index.at("num_experts") != experts || index.at("layer_files").size() != layers
        || index.at("source_record_size") != 3158016 || index.at("record_size") != 1585152
        || index.at("section_alignment") != 4096 || index.contains("record_copies")) {
        throw std::invalid_argument("Expected Qwen3.5 merged INT8 source in " + path.string());
    }
    return index;
}

void require_space(const fs::path& dir, uint64_t bytes) {
    if (fs::space(dir).available < bytes + reserve_bytes) {
        throw std::runtime_error("Insufficient free space for packed bank and 6 GiB reserve");
    }
}

void pack_layer(const ExpertRequantizer& converter, const fs::path& input, const fs::path& output) {
    static_assert(experts % batch == 0);
    std::ifstream in(input, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::ofstream out(output, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<uint8_t> src(batch * converter.source_size);
    std::vector<uint8_t> dst(batch * converter.destination_size);
    for (int start = 0; start < experts; start += batch) {
        in.read(reinterpret_cast<char*>(src.data()), src.size());
        std::array<std::future<void>, batch> jobs;
        for (size_t i = 0; i < batch; ++i) {
            jobs[i] = std::async(std::launch::async, [&, i] {
                converter.convert(std::span(src).subspan(i * converter.source_size, converter.source_size),
                                  std::span(dst).subspan(i * converter.destination_size, converter.destination_size));
            });
        }
        for (auto& job : jobs) job.get();
        out.write(reinterpret_cast<const char*>(dst.data()), dst.size());
    }
    out.close();
}

void pack(const fs::path& source, const fs::path& dest) {
    if (fs::exists(dest)) throw std::invalid_argument("Choose a new destination");
    auto decode = read_index(source, 1);
    auto prefill = read_index(source, 128);
    for (auto key : {"revision", "sections", "template_weight_base"}) {
        if (decode.at(key) != prefill.at(key)) {
            throw std::invalid_argument(std::string("Incompatible expert indexes at ") + key);
        }
    }
    const auto shared = [&](const Json& a, const Json& b) {
        const auto path = fs::canonical(source / "n1" / a.get<std::string>());
        if (!fs::equivalent(path, source / "n128" / b.get<std::string>())) {
            throw std::invalid_argument("Expert indexes must share " + path.string());
        }
        return path;
    };
    ExpertRequantizer converter(shared(decode.at("requantize_config"), prefill.at("requantize_config")));
    if (converter.source_size != decode.at("source_record_size")
        || converter.destination_size != decode.at("record_size") || converter.projections.size() != 3) {
        throw std::invalid_argument("Requantization maps do not match the merged layout");
    }
    std::array<fs::path, layers> inputs;
    for (int i = 0; i < layers; ++i) {
        const auto key = std::to_string(i);
        inputs[i] = shared(decode.at("layer_files").at(key), prefill.at("layer_files").at(key));
        if (fs::file_size(inputs[i]) != converter.source_size * experts) {
            throw std::invalid_argument("Wrong expert count in " + inputs[i].string());
        }
    }
    const uint64_t layer_bytes = converter.destination_size * experts;
    require_space(dest.parent_path(), layers * layer_bytes);
    if (!fs::create_directory(dest)) throw std::runtime_error("Destination exists");
    try {
        fs::create_directory(dest / "bank");
        for (int i = 0; i < layers; ++i) {
            const auto key = std::to_string(i);
            const auto name = "layer_" + key + ".bin";
            require_space(dest, (layers - i) * layer_bytes);
            pack_layer(converter, inputs[i], dest / "bank" / name);
            decode["layer_files"][key] = prefill["layer_files"][key] = "../bank/" + name;
            std::cout << "Packed layer " << i + 1 << "/" << layers << std::endl;
        }
        for (auto* view : {&decode, &prefill}) {
            const auto dir = dest / ("n" + std::to_string(view->at("num_tokens").get<int>()));
            fs::create_directory(dir);
            view->erase("requantize_config");
            (*view)["source_record_size"] = converter.destination_size;
            (*view)["format"] = "sima-llima-expert-records/1";
            (*view)["precision"] = "A_BF16_W_INT4";
            std::ofstream out(dir / "index.json");
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << view->dump(2) << '\n';
            out.close();
        }
    } catch (...) {
        fs::remove_all(dest);
        throw;
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: pack_qwen35_experts SOURCE_EXPERT_FILES NEW_EXPERT_FILES");
    pack(fs::canonical(argv[1]), fs::absolute(argv[2]));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
