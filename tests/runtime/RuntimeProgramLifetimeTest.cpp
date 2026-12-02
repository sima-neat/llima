#include "MlaModel.hpp"
#include "RuntimeTestUtils.hpp"
#include "mla/RuntimeContext.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>

using namespace simaai::llima;

int main()
{
    try
    {
        const auto            root      = test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL",
                                                  test::DefaultTextModelName,
                                                  "program lifetime",
                                                  "devkit/vlm_config.json");
        const auto            cfg       = nlohmann::json::parse(std::ifstream(root / "devkit/vlm_config.json"));
        const auto            directory = root / "elf_files";
        const auto            prefix    = cfg.at("language_model_name").get<std::string>() + "_";
        std::filesystem::path path;
        for (const auto& entry : std::filesystem::directory_iterator(directory))
        {
            if (!entry.is_regular_file() || entry.path().extension() != ".elf"
                || !entry.path().filename().string().starts_with(prefix))
            {
                continue;
            }
            if (path.empty() || entry.path() < path)
            {
                path = entry.path();
            }
        }
        if (path.empty())
        {
            throw std::runtime_error("No compiled language program found in " + directory.string());
        }

        test::Connection connection("/tmp/llima-program-lifetime.log", spdlog::level::warn);

        auto& context = RuntimeContext::get_instance();
        auto  owner   = std::make_unique<MlaModelWithBuffer>(path, std::vector<MlaBufferSlice> {}, std::vector<MlaBufferSlice> {});
        owner->load();
        auto       old_lease = context.reserve(path);
        const auto index     = old_lease->index;
        MlaModelWithBuffer::free_all_models(path);
        if (context.models.at(index))
        {
            throw std::runtime_error("Bulk unload retained an idle wrapper's program");
        }
        owner->load();
        std::weak_ptr<RuntimeProgram> expired = old_lease;
        old_lease.reset();

        // Force the last destructor to wait while a replacement reserves/loads the same path.
        std::unique_lock lock(context.execution_mutex);
        std::jthread     retiring([instance = std::move(owner)]() mutable { instance.reset(); });
        while (!expired.expired())
        {
            std::this_thread::yield();
        }
        std::unique_ptr<MlaModelWithBuffer> survivor;
        try
        {
            survivor = std::make_unique<MlaModelWithBuffer>(path, std::vector<MlaBufferSlice> {}, std::vector<MlaBufferSlice> {});
            survivor->load();
        }
        catch (...)
        {
            lock.unlock();
            retiring.join();
            throw;
        }
        const auto replacement = context.models.at(index);
        lock.unlock();
        retiring.join();
        if (!replacement || context.models.at(index) != replacement)
        {
            throw std::runtime_error("Retiring lease unloaded the replacement program");
        }
        survivor.reset();
        if (context.models.at(index))
        {
            throw std::runtime_error("Last lease did not unload its program");
        }
        connection.close();
    }
    catch (const std::exception& error)
    {
        std::cerr << "Program lifetime test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "Program lifetime test passed\n";
}
