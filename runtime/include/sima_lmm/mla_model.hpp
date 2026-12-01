#ifndef _SIMA_LLIMA_MLA_MODEL_
#define _SIMA_LLIMA_MLA_MODEL_

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <vector>

#include "mla_buffer.hpp"
#include "utils.hpp"

namespace simaai {
namespace llima {

class FileProvider;  // forward declaration; full type in file_provider.hpp
class LanguageModel;
struct RuntimeProgram;
struct RuntimeRelocation;
class LayerExecutor;

void connect_mla_rt(const std::vector<std::string>& args);
void disconnect_mla_rt();

// Binds a compiled ELF program to input/output buffer slices and relocation data.
// Shares the native program with other bindings. Queued runs keep its native resources alive.
class MLAModelWithBuffer {
    friend class LanguageModel;
    friend class LayerExecutor;

    public:
        MLAModelWithBuffer(
            std::filesystem::path model_path,
            std::vector<MLABufferSlice> ifms,
            std::vector<MLABufferSlice> ofms
        );
        ~MLAModelWithBuffer() = default;

        void load();
        void free();
        void run(
            std::map<uint8_t, MLABufferSlice>* ifm_map_ptr = nullptr,
            std::map<uint8_t, MLABufferSlice>* ofm_map_ptr = nullptr
        );
        void add_to_queue(
            std::map<uint8_t, MLABufferSlice>* ifm_map_ptr = nullptr,
            std::map<uint8_t, MLABufferSlice>* ofm_map_ptr = nullptr
        );
        void update_reloc(const std::map<std::string, MLABuffer*>& reloc_buffers);
        void reset_reloc();

        void rebind_buffers(const std::map<MLABuffer*, MLABuffer*>& replacements);
        static void discard_queue();
        static void run_queue();
        // Existing disk-loading overload.
        static void load_all_models(
            std::optional<std::filesystem::path> relative_dir = std::nullopt
        );
        // Loads through files (nullptr = from disk).
        static void load_all_models(
            std::optional<std::filesystem::path> relative_dir,
            FileProvider* files
        );
        static void free_all_models(
            std::optional<std::filesystem::path> relative_dir = std::nullopt
        );

        static void read_env_vars() {
            _profile = get_env_var("SIMA_LLIMA_RUN_PROFILE", _profile);
            _print_inouts = get_env_var("SIMA_LLIMA_RUN_PRINT_INOUTS", _print_inouts);
            _save_inouts = get_env_var("SIMA_LLIMA_RUN_SAVE_INOUTS", _save_inouts);
            if (_save_inouts) {
                _save_inout_dir = get_env_var(
                    "SIMA_LLIMA_RUN_SAVE_INOUT_DIR", _save_inout_dir
                );
            }
            _enable_queue = !get_env_var(
                "SIMA_LLIMA_RUN_DISABLE_QUEUE", !_enable_queue
            );
            _disable_parallel_load = get_env_var(
                "SIMA_LLIMA_RUN_DISABLE_PARALLEL_LOAD", _disable_parallel_load
            );
        }

    private:
        void _record_cache_bindings(
            std::map<std::string, std::vector<MLABuffer**>>& bindings);
        std::shared_ptr<const RuntimeRelocation> _prepare_reloc(
            const std::map<std::string, MLABuffer*>& buffers, bool complete_sections = false);
        void _refresh_reloc();
        void _debug_inouts(
            const std::string& name,
            std::map<uint8_t, MLABufferSlice>* fm_map_ptr
        );
        void _bind_ifm(
            uint8_t index,
            MLABuffer* buffer,
            std::initializer_list<uint32_t> begins
        );
        void _bind_ofm(
            uint8_t index,
            MLABuffer* buffer,
            std::initializer_list<uint32_t> begins
        );

        std::shared_ptr<RuntimeProgram> _program;
        std::size_t _model_idx;
        std::vector<MLABufferSlice> _ifms;
        std::vector<MLABufferSlice> _ofms;
        std::map<std::string, MLABuffer*> _reloc_buffers;
        std::shared_ptr<const RuntimeRelocation> _relocation;

        static inline bool _profile = false;
        static inline bool _print_inouts = false;
        static inline bool _save_inouts = false;
        static inline std::string _save_inout_dir = "debug/model_io";
        static inline bool _enable_queue = true;
        static inline bool _disable_parallel_load = false;
};

}
}

#endif
