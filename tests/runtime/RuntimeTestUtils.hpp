#pragma once

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <spdlog/common.h>

#include "Setup.hpp"

namespace simaai::llima::test
{

    inline constexpr const char* LlimaModelsPathEnv     = "LLIMA_MODELS_PATH";
    inline constexpr const char* DefaultLlimaModelsPath = "/media/nvme/llima/models";
    inline constexpr const char* DefaultTextModelName   = "Qwen2.5-0.5B-Instruct-Autoround-a16w4";
    inline constexpr const char* DefaultVlmModelName    = "LFM2.5-VL-450M-Autoround-a16w4";
    inline constexpr const char* DefaultAsrModelName =
        "whisper-small-a16w8";
    inline constexpr const char* DefaultAssetsPath = "/usr/share/sima_lmm/assets";

    inline std::string Trim(const std::string& value)
    {
        const auto first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
        {
            return {};
        }
        const auto last = value.find_last_not_of(" \t\r\n");
        return value.substr(first, last - first + 1);
    }

    inline std::string GetEnvValue(const char* name)
    {
        const char* value = std::getenv(name);
        return value == nullptr ? std::string {} : Trim(value);
    }

    inline std::filesystem::path ResolveModelDir(
        const char* model_env,
        const char* default_model_name,
        const char* model_kind,
        const char* expected_config)
    {
        std::string model_name = GetEnvValue(model_env);
        if (model_name.empty())
        {
            model_name = default_model_name;
        }
        if (model_name.empty() || model_name.front() == '/'
            || model_name.find('/') != std::string::npos
            || model_name.find("..") != std::string::npos)
        {
            throw std::runtime_error(
                std::string(model_env)
                + " must be a model directory name under LLIMA_MODELS_PATH: " + model_name);
        }

        std::string model_root = GetEnvValue(LlimaModelsPathEnv);
        if (model_root.empty())
        {
            model_root = DefaultLlimaModelsPath;
        }
        const std::filesystem::path model_dir =
            std::filesystem::path(model_root) / model_name;
        if (!std::filesystem::is_regular_file(model_dir / expected_config))
        {
            throw std::runtime_error(
                std::string(model_env) + " resolves to a missing or invalid "
                + model_kind + " model directory: " + model_dir.string());
        }
        return model_dir;
    }

    inline std::filesystem::path ResolveAsset(const char* file_name)
    {
        std::string assets_root = GetEnvValue("SIMA_LMM_TEST_ASSETS_PATH");
        if (assets_root.empty())
        {
            assets_root = DefaultAssetsPath;
        }
        const std::filesystem::path asset = std::filesystem::path(assets_root) / file_name;
        if (!std::filesystem::is_regular_file(asset))
        {
            throw std::runtime_error("Missing installed runtime test asset: " + asset.string());
        }
        return asset;
    }

    // Connects the runtime for a test and disconnects it on every exit path. Declare it before the
    // models it serves so they are destroyed first. Close() reports a failed disconnect; the
    // destructor then retries once and ignores the error.
    class Connection
    {
    public:

        Connection(const std::filesystem::path& log_file, spdlog::level::level_enum log_level)
        {
            Connect({}, log_file, log_level);
        }

        ~Connection()
        {
            if (!m_Connected)
            {
                return;
            }
            try
            {
                Disconnect();
            }
            catch (...)
            {
            }
        }

        Connection(const Connection&)            = delete;
        Connection& operator=(const Connection&) = delete;

        void Close()
        {
            Disconnect();
            m_Connected = false;
        }

    private:

        bool m_Connected = true;
    };

} // namespace simaai::llima::test
