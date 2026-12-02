#pragma once

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "MlaBuffer.hpp"
#include "Utils.hpp"


namespace simaai::llima
{

    class FileProvider; // forward declaration; full type in FileProvider.hpp
    class LanguageModel;
    struct RuntimeProgram;
    struct RuntimeRelocation;
    class LayerExecutor;

    void ConnectMlaRt(const std::vector<std::string>& args);
    void DisconnectMlaRt();

    // Binds a compiled ELF program to input/output buffer slices and relocation data.
    // Shares the native program with other bindings. Queued runs keep its native resources alive.
    class MlaModelWithBuffer
    {
        friend class LanguageModel;
        friend class LayerExecutor;

    public:

        MlaModelWithBuffer(
            std::filesystem::path       model_path,
            std::vector<MlaBufferSlice> ifms,
            std::vector<MlaBufferSlice> ofms);
        ~MlaModelWithBuffer() = default;

        void Load();
        void Free();
        void Run(
            std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr = nullptr,
            std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr = nullptr);
        void AddToQueue(
            std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr = nullptr,
            std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr = nullptr);
        void UpdateReloc(const std::map<std::string, MlaBuffer*>& reloc_buffers);
        void ResetReloc();

        static void DiscardQueue();
        static void RunQueue();
        // Existing disk-loading overload.
        static void LoadAllModels(
            const std::optional<std::filesystem::path>& relative_dir = std::nullopt);
        // Loads through files (nullptr = from disk).
        static void LoadAllModels(
            const std::optional<std::filesystem::path>& relative_dir,
            FileProvider*                               files);
        static void FreeAllModels(
            const std::optional<std::filesystem::path>& relative_dir = std::nullopt);

        static void ReadEnvVars()
        {
            s_Profile     = GetEnvFlag("SIMA_LLIMA_RUN_PROFILE", s_Profile);
            s_PrintInouts = GetEnvFlag("SIMA_LLIMA_RUN_PRINT_INOUTS", s_PrintInouts);
            s_SaveInouts  = GetEnvFlag("SIMA_LLIMA_RUN_SAVE_INOUTS", s_SaveInouts);
            if (s_SaveInouts)
            {
                s_SaveInoutDir = GetEnvString(
                    "SIMA_LLIMA_RUN_SAVE_INOUT_DIR",
                    s_SaveInoutDir);
            }
            s_EnableQueue = !GetEnvFlag(
                "SIMA_LLIMA_RUN_DISABLE_QUEUE",
                !s_EnableQueue);
            s_DisableParallelLoad = GetEnvFlag(
                "SIMA_LLIMA_RUN_DISABLE_PARALLEL_LOAD",
                s_DisableParallelLoad);
        }

    private:

        void RecordCacheBindings(
            std::map<std::string, std::vector<MlaBuffer**>>& bindings);
        std::shared_ptr<const RuntimeRelocation> PrepareReloc(
            const std::map<std::string, MlaBuffer*>& buffers,
            bool                                     complete_sections = false);
        void RefreshReloc();
        void LogInputsAndOutputs(
            const std::string&                 name,
            std::map<uint8_t, MlaBufferSlice>* fm_map_ptr);
        void BindIfm(
            uint8_t                         index,
            MlaBuffer*                      buffer,
            std::initializer_list<uint32_t> begins);
        void BindOfm(
            uint8_t                         index,
            MlaBuffer*                      buffer,
            std::initializer_list<uint32_t> begins);

        std::shared_ptr<RuntimeProgram>          m_Program;
        std::vector<MlaBufferSlice>              m_Ifms;
        std::vector<MlaBufferSlice>              m_Ofms;
        std::map<std::string, MlaBuffer*>        m_RelocBuffers;
        std::shared_ptr<const RuntimeRelocation> m_Relocation;

        static inline bool        s_Profile             = false;
        static inline bool        s_PrintInouts         = false;
        static inline bool        s_SaveInouts          = false;
        static inline std::string s_SaveInoutDir        = "debug/model_io";
        static inline bool        s_EnableQueue         = true;
        static inline bool        s_DisableParallelLoad = false;
    };

} // namespace simaai::llima
