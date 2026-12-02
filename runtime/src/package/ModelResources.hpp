#pragma once

// Private package assets; model instances keep their bindings and scratch
// separately.
#include "FileProvider.hpp"
#include "MlaBuffer.hpp"
#include "Utils.hpp"
#include "VlmConfig.hpp"
#include "WhisperConfig.hpp"
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <type_traits>

namespace simaai::llima
{

    // All package assets share the same disk/deferred-provider identity policy.
    template <class T_Resource>
    std::shared_ptr<T_Resource> acquire_package_resource(
        const std::filesystem::path&  path,
        std::shared_ptr<FileProvider> provider)
    {
        const auto root = std::filesystem::absolute(path).lexically_normal();
        if (!provider)
        {
            provider = std::make_shared<DiskFileProvider>(path);
        }
        if (std::filesystem::absolute(provider->reserve("elf_files"))
                .lexically_normal()
            != root / "elf_files")
        {
            throw std::invalid_argument(
                "FileProvider ELF location does not match model_path; "
                "pass the provider's staging root as model_path");
        }
        const auto        identity = dynamic_cast<DiskFileProvider*>(provider.get()) ? nullptr : provider.get();
        static std::mutex s_mutex;
        static std::map<std::pair<std::filesystem::path, FileProvider*>,
                        std::weak_ptr<T_Resource>>
                        s_cache;
        std::lock_guard lock(s_mutex);
        auto&           weak = s_cache[{ root, identity }];
        if (auto existing = weak.lock())
        {
            return existing;
        }
        auto created = std::make_shared<T_Resource>(path, std::move(provider));
        weak         = created;
        return created;
    }

    // Shared configuration, file provider and logging for one model-package identity.
    // Whisper also keeps its shared asset buffers here.
    template <class T_Config>
    struct ModelResources
    {
        static std::shared_ptr<ModelResources>
        acquire(const std::filesystem::path&  path,
                std::shared_ptr<FileProvider> provider)
        {
            return acquire_package_resource<ModelResources>(path, std::move(provider));
        }

        ModelResources(const std::filesystem::path&  path,
                       std::shared_ptr<FileProvider> provider) :
            elf_dir(path / "elf_files"), devkit_dir(path / "devkit"),
            files(std::move(provider))
        {
            constexpr bool language = std::is_same_v<T_Config, VlmConfig>;
            const char*    name =
                language ? "devkit/vlm_config.json" : "devkit/whisper_config.json";
            cfg =
                nlohmann::json::parse(*files->open_stream(name)).template get<T_Config>();
            logger = make_component_logger(language ? "VLM" : "Whisper");
            if constexpr (language)
            {
                // Normalize legacy metadata once, before sharing the configuration.
                if (cfg.lm_cfg.rope_cfg.rope_dimension_count == 0)
                {
                    cfg.lm_cfg.rope_cfg.rope_dimension_count = cfg.lm_cfg.attn_cfg.head_dim;
                }
                if (cfg.lm_cfg.layer_types.empty())
                {
                    for (uint8_t layer = 0; layer < cfg.lm_cfg.num_hidden_layers; ++layer)
                    {
                        cfg.lm_cfg.layer_types.emplace_back(
                            cfg.lm_cfg.attn_cfg.swa_enable && (layer + 1) % (cfg.lm_cfg.attn_cfg.swa_ratio + 1) ? LayerType::SlidingAttention : LayerType::FullAttention);
                    }
                }
            }
        }

        T_Config                         cfg;
        std::filesystem::path            elf_dir;
        std::filesystem::path            devkit_dir;
        std::shared_ptr<FileProvider>    files;
        std::shared_ptr<spdlog::logger>  logger;
        std::map<std::string, MlaBuffer> buffers;
        bool                             ready = false;
    };

} // namespace simaai::llima
