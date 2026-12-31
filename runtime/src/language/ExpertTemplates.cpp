#include "language/ExpertTemplates.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "FileProvider.hpp"
#include "language/LanguageModelState.hpp"
#include "mla/MlaModelInstances.hpp"

namespace simaai::llima
{

    namespace
    {
        // Package directory of the record indexes and the per-layer record files.
        constexpr const char* RecordsDir = "expert_files";

        std::string read_text(FileProvider& files, const std::string& name)
        {
            auto stream = files.open_stream(name);
            if (!stream || !*stream) { throw std::runtime_error(fmt::format("Cannot read {}", name)); }
            std::ostringstream text;
            text << stream->rdbuf();
            return text.str();
        }
    } // namespace

    ExpertTemplates::ExpertTemplates(LanguageModel& model, FileProvider& files, ExpertPlacement placement) :
        model_(model), files_(files), placement_(placement)
    {
        const auto& lm = model_.cfg_.lm_cfg;
        num_experts_   = lm.moe_cfg.value().num_experts;
        top_k_         = lm.moe_cfg.value().num_experts_per_tok;
        if (lm.is_spec_decode())
        {
            throw std::runtime_error("MoE expert templates do not support speculative decoding");
        }
        for (const uint16_t width : model_.get_compiled_widths())
        {
            const auto dir = fmt::format("{}/n{}", RecordsDir, width);
            std::string text;
            try
            {
                text = read_text(files_, dir + "/index.json");
            }
            catch (const std::exception&)
            {
                throw std::runtime_error(fmt::format("The package has no MoE expert records ({}/index.json); "
                                                     "recompile it with this llima version",
                                                     dir));
            }
            auto index = ExpertIndex::parse(text, dir);
            if (index.num_layers != lm.num_hidden_layers || index.num_experts != num_experts_)
            {
                throw std::runtime_error(fmt::format("Expert records in {} have {} layers x {} experts; the model has "
                                                     "{} x {}",
                                                     dir, index.num_layers, index.num_experts, lm.num_hidden_layers,
                                                     num_experts_));
            }
            if (!indexes_.empty() && index.record_size != indexes_.begin()->second.record_size)
            {
                throw std::runtime_error(fmt::format("Expert records of {} differ in size from the other widths", dir));
            }
            if (placement_ == ExpertPlacement::Streamed && !index.adapter_sections.empty())
            {
                throw std::runtime_error(fmt::format("The expert template of {} has LoRA sections; LoRA adapters are "
                                                     "not supported with streamed experts",
                                                     dir));
            }
            indexes_.emplace(width, std::move(index));
        }
        if (placement_ == ExpertPlacement::Streamed && !indexes_.contains(lm.get_single_num_tokens()))
        {
            throw std::runtime_error("Streamed MoE needs decode expert records");
        }
        // The widths share a record but may each read their own sections of it (the filters are common,
        // biases and scales can differ), so the placed regions are the union of every width's sections.
        for (const auto& [width, index] : indexes_)
        {
            for (const auto& section : index.sections) { regions_.emplace_back(section.offset, section.size); }
        }
        std::ranges::sort(regions_);
        regions_.erase(std::unique(regions_.begin(), regions_.end()), regions_.end());
        for (size_t r = 1; r < regions_.size(); ++r)
        {
            if (regions_[r].first < regions_[r - 1].first + regions_[r - 1].second)
            {
                throw std::runtime_error("Expert record sections of different widths overlap");
            }
        }
    }

    size_t ExpertTemplates::region_of(const ExpertSection& section) const
    {
        const auto found = std::ranges::lower_bound(regions_, std::pair { section.offset, section.size });
        if (found == regions_.end() || *found != std::pair { section.offset, section.size })
        {
            throw std::logic_error(fmt::format("Expert record section {} has no placed region", section.name));
        }
        return static_cast<size_t>(found - regions_.begin());
    }

    std::string ExpertTemplates::weights_buffer(uint16_t num_tokens)
    {
        return fmt::format("n{}_expert_weights", num_tokens);
    }

    void ExpertTemplates::define_buffers(uint16_t num_tokens)
    {
        // Decode: the top-k slot weights. Prefill: expert e's rows at [e * num_tokens, (e + 1) * num_tokens).
        const size_t rows = num_tokens == 1 ? top_k_ : static_cast<size_t>(num_experts_) * num_tokens;
        model_.define_buffer(weights_buffer(num_tokens), { rows, 1 });
    }

    const std::filesystem::path& ExpertTemplates::get_template_elf(uint16_t moe_nt)
    {
        auto [elf, inserted] = template_elfs_.try_emplace(moe_nt);
        if (inserted) { elf->second = model_.reserve_elf(fmt::format("n{}_moe_expert_template", moe_nt)); }
        return elf->second;
    }

    std::vector<MlaModelWithBuffer>& ExpertTemplates::create_pool(uint16_t moe_nt,
                                                                  uint32_t count,
                                                                  const std::vector<MlaBufferSlice>& ifms,
                                                                  const std::vector<MlaBufferSlice>& ofms)
    {
        if (placement_ != ExpertPlacement::Streamed)
        {
            throw std::logic_error("Expert template instance pools need streamed placement");
        }
        auto [pool, inserted] = pools_.try_emplace(moe_nt);
        if (!inserted) { throw std::logic_error(fmt::format("Expert template n{} has a pool already", moe_nt)); }
        const auto& elf = get_template_elf(moe_nt);
        pool->second.reserve(count);
        for (uint32_t s = 0; s < count; ++s)
        {
            pool->second.push_back(MlaModelInstanceAccess::create_instance(elf, ifms, ofms, s));
        }
        return pool->second;
    }

    void
    ExpertTemplates::bind_record(uint16_t moe_nt, MlaModelWithBuffer& instance, MlaBuffer& slab, uint64_t offset) const
    {
        std::map<std::string, MlaRelocBinding> sections;
        for (const auto& section : indexes_.at(moe_nt).sections)
        {
            sections.emplace(section.name, MlaRelocBinding { &slab, offset + section.offset, section.size });
        }
        MlaModelInstanceAccess::bind_relocation(instance, std::move(sections));
    }

    RelocationLayout ExpertTemplates::allocate_slabs(const std::vector<size_t>& lengths,
                                                     const char* heap,
                                                     bool until_full,
                                                     std::vector<std::unique_ptr<MlaBuffer>>& slabs,
                                                     const std::string& prefix)
    {
        size_t bytes = 0;
        return allocate_relocation_slabs(
            lengths,
            [&](size_t size) {
                auto slab = std::make_unique<MlaBuffer>(fmt::format("{}{}", prefix, slabs.size()),
                                                        std::vector<size_t> { size }, "int8", false);
                try
                {
                    slab->allocate(heap);
                }
                catch (const std::exception&)
                {
                    spdlog::info("MoE expert templates: no {}-byte slab from {} after {:.2f} GiB", size, heap,
                                 static_cast<double>(bytes) / double(1ull << 30));
                    return false;
                }
                bytes += size;
                slabs.push_back(std::move(slab));
                return true;
            },
            until_full);
    }

    void ExpertTemplates::define_experts(uint16_t num_tokens, uint8_t layer, uint16_t moe_nt)
    {
        if (placement_ != ExpertPlacement::Resident)
        {
            throw std::logic_error("Per-expert template instances need resident placement");
        }
        const auto& elf_path = get_template_elf(moe_nt);
        auto buffer          = [&](const std::string& name) {
            return MlaBufferSlice { &model_.get_buffer(name) };
        };
        MlaBuffer& weights = model_.get_buffer(weights_buffer(moe_nt));
        for (uint16_t e = 0; e < num_experts_; ++e)
        {
            const InstanceKey key { moe_nt, layer, e };
            users_[key].push_back(ExpertProgramKey { num_tokens, layer, e });
            if (instances_.contains(key)) { continue; }
            // As the per-expert model: norm(h) and the routing weight in, the weighted expert output out.
            // Decode jobs override the weight and the output with the expert's top-k slot.
            std::vector<MlaBufferSlice> ifms {
                buffer(fmt::format("n{}_norm_hidden", moe_nt)),
                moe_nt == 1 ? MlaBufferSlice { &weights, { 0, 0 }, { 1, 1 } } :
                              MlaBufferSlice { &weights, { static_cast<uint32_t>(e) * moe_nt, 0 }, { moe_nt, 1 } },
            };
            std::vector<MlaBufferSlice> ofms { buffer(fmt::format("n{}_expert{}", moe_nt, moe_nt == 1 ? 0 : e)) };
            const uint32_t record = static_cast<uint32_t>(layer) * num_experts_ + e;
            instances_.emplace(
                key, MlaModelInstanceAccess::create_instance(elf_path, std::move(ifms), std::move(ofms), record));
        }
        if (slot_ifm_.empty())
        {
            MlaBuffer& slots = model_.get_buffer(weights_buffer(1));
            for (uint32_t j = 0; j < top_k_; ++j)
            {
                slot_ifm_.push_back({ { 1, MlaBufferSlice { &slots, { j, 0 }, { 1, 1 } } } });
            }
        }
    }

    void ExpertTemplates::load_records()
    {
        // Reads each layer's records (back to back, expert order) and copies their regions to their places.
        // The files are read once, so their pages are dropped from the page cache as they are read: on a
        // board whose MLA memory falls back to system RAM, cached record pages compete with the model loads.
        const auto& index   = indexes_.begin()->second;
        const uint64_t size = index.record_size;
        std::vector<char> record(size);
        for (uint32_t layer = 0; layer < index.num_layers; ++layer)
        {
            const auto name = fmt::format("{}/layer_{}.bin", RecordsDir, layer);
            const auto path = files_.get_path(name);
            struct File
            {
                int fd;
                ~File()
                {
                    if (fd >= 0) { ::close(fd); }
                }
            } file { ::open(path.c_str(), O_RDONLY | O_CLOEXEC) };
            if (file.fd < 0) { throw std::runtime_error(fmt::format("Cannot read {}", name)); }
            for (uint32_t expert = 0; expert < index.num_experts; ++expert)
            {
                const auto start = static_cast<off_t>(static_cast<uint64_t>(expert) * size);
                size_t done      = 0;
                while (done < size)
                {
                    const ssize_t got =
                        ::pread(file.fd, record.data() + done, size - done, start + static_cast<off_t>(done));
                    if (got <= 0)
                    {
                        throw std::runtime_error(
                            fmt::format("{} holds fewer than {} records of {} bytes", name, index.num_experts, size));
                    }
                    done += static_cast<size_t>(got);
                }
                ::posix_fadvise(file.fd, start, static_cast<off_t>(size), POSIX_FADV_DONTNEED);
                const size_t first = (static_cast<size_t>(layer) * index.num_experts + expert) * regions_.size();
                for (size_t r = 0; r < regions_.size(); ++r)
                {
                    const auto [offset, length] = regions_[r];
                    const auto& place           = placements_.at(first + r);
                    MlaBuffer& slab             = *slabs_.at(place.slab);
                    std::memcpy(static_cast<char*>(slab.get_virtual_addr()) + place.offset, record.data() + offset,
                                length);
                    slab.flush_cache(place.offset, length);
                }
            }
            files_.release(name);
        }
    }

    void ExpertTemplates::place_records(const char* heap, bool until_full)
    {
        const auto start   = std::chrono::steady_clock::now();
        const auto& index  = indexes_.begin()->second;
        const size_t count = static_cast<size_t>(index.num_layers) * index.num_experts;
        if (!until_full && !zero_relocation_)
        {
            // The loaded models' ELF files were read once; dropping their cached pages leaves Linux RAM with
            // the contiguous runs the remaining regions need.
            std::error_code error;
            for (const auto& entry : std::filesystem::directory_iterator(model_.elf_dir_, error))
            {
                if (entry.path().extension() != ".elf") { continue; }
                const int fd = ::open(entry.path().c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) { continue; }
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
            zero_relocation_ = MlaModelInstanceAccess::reserve_zero_relocation();
        }
        if (order_.empty())
        {
            // Regions are placed one by one, the largest regions of every record first: on a heap that runs
            // out of contiguous memory, the slabs that follow it are the small regions, which fragmented
            // memory holds.
            std::vector<size_t> by_size(regions_.size());
            std::iota(by_size.begin(), by_size.end(), size_t { 0 });
            std::ranges::stable_sort(by_size,
                                     [&](size_t a, size_t b) { return regions_[a].second > regions_[b].second; });
            order_.reserve(count * regions_.size());
            for (const auto region : by_size)
            {
                for (size_t r = 0; r < count; ++r) { order_.push_back(r * regions_.size() + region); }
            }
            placements_.assign(order_.size(), {});
        }
        std::vector<size_t> lengths;
        lengths.reserve(order_.size() - placed_);
        for (size_t i = placed_; i < order_.size(); ++i)
        {
            lengths.push_back(regions_[order_[i] % regions_.size()].second);
        }
        const size_t first_slab = slabs_.size();
        const auto layout       = allocate_slabs(lengths, heap, until_full, slabs_, "expert_slab");
        uint64_t bytes          = 0;
        for (size_t slab = first_slab; slab < slabs_.size(); ++slab) { bytes += slabs_[slab]->get_allocation_size(); }
        for (size_t i = 0; i < layout.placements.size(); ++i)
        {
            placements_[order_[placed_ + i]] = { first_slab + layout.placements[i].slab, layout.placements[i].offset };
        }
        placed_ += layout.placements.size();
        spdlog::info("MoE expert templates: {:.2f} GiB of record regions placed from {} in {} slabs ({:.1f} s)",
                     static_cast<double>(bytes) / double(1ull << 30), heap, slabs_.size() - first_slab,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        // The records are read once, by the call that places their last region.
        if (placed_ == order_.size() && !loaded_)
        {
            load_records();
            loaded_ = true;
        }
    }

    void ExpertTemplates::initialize()
    {
        uint64_t zero_bytes = 0;
        for (const auto& [width, index] : indexes_)
        {
            for (const auto& section : index.adapter_sections) { zero_bytes = std::max(zero_bytes, section.size); }
        }
        if (zero_bytes != 0)
        {
            adapter_zero_ =
                std::make_unique<MlaBuffer>("expert_lora_zero", std::vector<size_t> { zero_bytes }, "int8", false);
            adapter_zero_->allocate();
            adapter_zero_->clear();
        }
        auto& experts = model_.workspace_->stages.experts;
        for (auto& [key, instance] : instances_)
        {
            const auto& [moe_nt, layer, expert] = key;
            const auto& index                   = indexes_.at(moe_nt);
            const size_t first = (static_cast<size_t>(layer) * num_experts_ + expert) * regions_.size();
            std::map<std::string, MlaRelocBinding> sections;
            for (const auto& section : index.sections)
            {
                const auto& place = placements_.at(first + region_of(section));
                sections.emplace(section.name,
                                 MlaRelocBinding { slabs_.at(place.slab).get(), place.offset, section.size });
            }
            for (const auto& section : index.adapter_sections)
            {
                sections.emplace(section.name, MlaRelocBinding { adapter_zero_.get(), 0, section.size });
            }
            if (sections.size() != index.sections.size() + index.adapter_sections.size())
            {
                throw std::runtime_error(fmt::format("Expert template n{} names a relocation section twice", moe_nt));
            }
            const size_t program    = MlaModelInstanceAccess::program_index(instance);
            base_sections_[program] = sections;
            MlaModelInstanceAccess::bind_relocation(instance, std::move(sections));
            // Every experts-map entry of this instance shares its binding, so none rebinds.
            for (const auto& user : users_.at(key)) { experts.insert_or_assign(user, instance); }
        }
        spdlog::info("MoE expert templates: {} instances bound", instances_.size());
    }

    std::optional<size_t> ExpertTemplates::instance_program(uint16_t moe_nt, uint8_t layer, uint16_t expert) const
    {
        const auto found = instances_.find({ moe_nt, layer, expert });
        if (found == instances_.end()) { return std::nullopt; }
        return MlaModelInstanceAccess::program_index(found->second);
    }

    const std::map<std::string, MlaRelocBinding>* ExpertTemplates::base_sections(size_t program) const
    {
        const auto found = base_sections_.find(program);
        return found == base_sections_.end() ? nullptr : &found->second;
    }

    void ExpertTemplates::upload_weights(uint16_t moe_nt,
                                         std::span<const Eigen::bfloat16> values,
                                         std::span<const Eigen::bfloat16> dense_weights)
    {
        MlaBuffer& weights = model_.get_buffer(weights_buffer(moe_nt));
        if (moe_nt == 1)
        {
            weights.upload(values.data());
            return;
        }
        // Expert-major: expert e's routing weight of row r at e * moe_nt + r.
        scratch_.resize(static_cast<size_t>(num_experts_) * moe_nt);
        for (uint16_t r = 0; r < moe_nt; ++r)
        {
            for (uint16_t e = 0; e < num_experts_; ++e)
            {
                scratch_[static_cast<size_t>(e) * moe_nt + r] =
                    dense_weights[static_cast<size_t>(r) * num_experts_ + e];
            }
        }
        weights.upload(scratch_.data());
    }

} // namespace simaai::llima
