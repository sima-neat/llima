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

    // One relocation port binding: size bytes of buffer starting at offset.
    struct MlaRelocBinding
    {
        MlaBuffer* buffer                             = nullptr;
        uint64_t offset                               = 0;
        uint64_t size                                 = 0;
        bool operator==(const MlaRelocBinding&) const = default;
    };

    void connect_mla_rt(const std::vector<std::string>& args);
    void disconnect_mla_rt();

    // Binds a compiled ELF program to input/output buffer slices and relocation data.
    // Shares the native program with other bindings. Queued runs keep its native resources alive.
    // Imports `buffer` into the MLA run time now; otherwise its first submit imports it. The import lasts until
    // the buffer is freed.
    void import_mla_buffer(const MlaBuffer& buffer);

    class MlaModelWithBuffer
    {
        friend class LanguageModel;
        friend class LayerExecutor;
        friend struct MlaModelTestAccess;

    public:

        MlaModelWithBuffer(std::filesystem::path model_path,
                           std::vector<MlaBufferSlice> ifms,
                           std::vector<MlaBufferSlice> ofms);
        ~MlaModelWithBuffer() = default;

        void load();
        void free();
        void run(std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr = nullptr,
                 std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr = nullptr);
        void add_to_queue(std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr = nullptr,
                          std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr = nullptr);
        void update_reloc(const std::map<std::string, MlaBuffer*>& reloc_buffers);
        // The loaded program's port sizes from its ELF descriptors, by logical port (inputs, or outputs);
        // empty when the ELF names no ports.
        [[nodiscard]] std::vector<uint64_t> get_port_bytes(bool outputs) const;
        void reset_reloc();

        static void discard_queue();
        static void run_queue();
        // Existing disk-loading overload.
        static void load_all_models(const std::optional<std::filesystem::path>& relative_dir = std::nullopt);
        // Loads through files (nullptr = from disk).
        static void load_all_models(const std::optional<std::filesystem::path>& relative_dir, FileProvider* files);
        static void free_all_models(const std::optional<std::filesystem::path>& relative_dir = std::nullopt);

        static void read_env_vars()
        {
            s_profile      = get_env_flag("SIMA_LLIMA_RUN_PROFILE", s_profile);
            s_print_inouts = get_env_flag("SIMA_LLIMA_RUN_PRINT_INOUTS", s_print_inouts);
            s_save_inouts  = get_env_flag("SIMA_LLIMA_RUN_SAVE_INOUTS", s_save_inouts);
            if (s_save_inouts) { s_save_inout_dir = get_env_string("SIMA_LLIMA_RUN_SAVE_INOUT_DIR", s_save_inout_dir); }
            s_enable_queue          = !get_env_flag("SIMA_LLIMA_RUN_DISABLE_QUEUE", !s_enable_queue);
            s_disable_parallel_load = get_env_flag("SIMA_LLIMA_RUN_DISABLE_PARALLEL_LOAD", s_disable_parallel_load);
        }

    private:

        void record_cache_bindings(std::map<std::string, std::vector<MlaBuffer**>>& bindings);
        std::shared_ptr<const RuntimeRelocation> prepare_reloc(const std::map<std::string, MlaRelocBinding>& relocs,
                                                               bool complete_sections = false);
        void refresh_reloc();
        void log_inputs_and_outputs(const std::string& name, std::map<uint8_t, MlaBufferSlice>* fm_map_ptr);
        void bind_ifm(uint8_t index, MlaBuffer* buffer, std::initializer_list<uint32_t> begins);
        void bind_ofm(uint8_t index, MlaBuffer* buffer, std::initializer_list<uint32_t> begins);

        std::shared_ptr<RuntimeProgram> program_;
        std::vector<MlaBufferSlice> ifms_;
        std::vector<MlaBufferSlice> ofms_;
        std::map<std::string, MlaRelocBinding> reloc_buffers_;
        std::shared_ptr<const RuntimeRelocation> relocation_;

        static inline bool s_profile               = false;
        static inline bool s_print_inouts          = false;
        static inline bool s_save_inouts           = false;
        static inline std::string s_save_inout_dir = "debug/model_io";
        static inline bool s_enable_queue          = true;
        static inline bool s_disable_parallel_load = false;
    };

} // namespace simaai::llima
