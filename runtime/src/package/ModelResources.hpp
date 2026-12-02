#pragma once

// Private package assets; model instances keep their bindings and scratch
// separately.
#include "FileProvider.hpp"
#include "MlaBuffer.hpp"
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
    std::shared_ptr<T_Resource> AcquirePackageResource(
        const std::filesystem::path&  path,
        std::shared_ptr<FileProvider> provider)
    {
        const auto root = std::filesystem::absolute(path).lexically_normal();
        if (!provider)
        {
            provider = std::make_shared<DiskFileProvider>(path);
        }
        if (std::filesystem::absolute(provider->Reserve("elf_files"))
                .lexically_normal()
            != root / "elf_files")
        {
            throw std::invalid_argument(
                "FileProvider ELF location does not match model_path; "
                "pass the provider's staging root as model_path");
        }
        const auto        identity = dynamic_cast<DiskFileProvider*>(provider.get()) ? nullptr : provider.get();
        static std::mutex s_Mutex;
        static std::map<std::pair<std::filesystem::path, FileProvider*>,
                        std::weak_ptr<T_Resource>>
                        s_Cache;
        std::lock_guard lock(s_Mutex);
        auto&           weak = s_Cache[{ root, identity }];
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
        Acquire(const std::filesystem::path&  path,
                std::shared_ptr<FileProvider> provider)
        {
            return AcquirePackageResource<ModelResources>(path, std::move(provider));
        }

        ModelResources(const std::filesystem::path&  path,
                       std::shared_ptr<FileProvider> provider) :
            ElfDir(path / "elf_files"), DevkitDir(path / "devkit"),
            Files(std::move(provider))
        {
            constexpr bool language = std::is_same_v<T_Config, VlmConfig>;
            const char*    name =
                language ? "devkit/vlm_config.json" : "devkit/whisper_config.json";
            Cfg =
                nlohmann::json::parse(*Files->OpenStream(name)).template get<T_Config>();
            auto runtime_logger = spdlog::get("llima");
            Logger              = runtime_logger ? runtime_logger->clone(language ? "VLM" : "Whisper") : spdlog::default_logger();
            if constexpr (language)
            {
                // Normalize legacy metadata once, before sharing the configuration.
                if (Cfg.lm_cfg.rope_cfg.rope_dimension_count == 0)
                {
                    Cfg.lm_cfg.rope_cfg.rope_dimension_count = Cfg.lm_cfg.attn_cfg.head_dim;
                }
                if (Cfg.lm_cfg.layer_types.empty())
                {
                    for (uint8_t layer = 0; layer < Cfg.lm_cfg.num_hidden_layers; ++layer)
                    {
                        Cfg.lm_cfg.layer_types.emplace_back(
                            Cfg.lm_cfg.attn_cfg.swa_enable && (layer + 1) % (Cfg.lm_cfg.attn_cfg.swa_ratio + 1) ? LayerType::SlidingAttention : LayerType::FullAttention);
                    }
                }
            }
        }

        T_Config                         Cfg;
        std::filesystem::path            ElfDir;
        std::filesystem::path            DevkitDir;
        std::shared_ptr<FileProvider>    Files;
        std::shared_ptr<spdlog::logger>  Logger;
        std::map<std::string, MlaBuffer> Buffers;
        bool                             Ready = false;
    };

} // namespace simaai::llima
