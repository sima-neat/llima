#pragma once

// Backend ownership stays private; model wrappers own bindings and lease programs.
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <simaai/gst-api.h>
#include <unordered_map>
#include <vector>

namespace simaai::llima
{

    class RuntimeContext;
    class MlaBuffer;
    // Tracks one imported DMA buffer and the MLA connection that imported it.
    struct RuntimeBufferImport
    {
        RuntimeContext* Context;
        uint32_t        Id;
        uint64_t        ConnectionGeneration;
        ~RuntimeBufferImport();
    };
    // Buffer addresses applied to a program's relocatable sections.
    // Keeps the corresponding DMA-buffer imports alive while that relocation is used.
    struct RuntimeRelocation
    {
        std::vector<mla_tensor>                           Ports;
        std::vector<std::shared_ptr<RuntimeBufferImport>> Imports;
        // Keep the zero binding with the candidate until its native update succeeds.
        std::shared_ptr<const RuntimeRelocation> Neutral;
    };
    // Shared native program and relocation state.
    // Unloading is deferred while queued runs still retain the program.
    struct RuntimeProgram
    {
        RuntimeContext* Context;
        size_t          Index;
        ~RuntimeProgram();
        void                                     ActivateRelocation(const std::shared_ptr<const RuntimeRelocation>& desired);
        void                                     Unload();
        size_t                                   QueuedRuns      = 0;
        bool                                     UnloadRequested = false;
        std::shared_ptr<const RuntimeRelocation> NeutralReloc;
        std::shared_ptr<const RuntimeRelocation> ActiveReloc; // Null selects the base model.
    };

    // Tracks the MLA connection, loaded programs and imported buffers for the process.
    // Its mutex prevents hardware calls and registry updates from running at the same time.
    class RuntimeContext
    {
    public:

        static RuntimeContext&          GetInstance();
        std::shared_ptr<RuntimeProgram> Reserve(std::filesystem::path path);
        // Serializes MLA calls and the program/import ownership registry.
        std::recursive_mutex                       ExecutionMutex;
        mla_handle_p                               Handle = nullptr;
        std::map<std::filesystem::path, size_t>    PathToIndex;
        std::vector<std::filesystem::path>         Paths;
        std::vector<mla_model_p>                   Models;
        std::vector<std::weak_ptr<RuntimeProgram>> Programs;
        // Queued work and imports can only be released on their original connection.
        uint64_t              ConnectionGeneration = 0;
        std::vector<uint32_t> FailedBufferReleases;
        // Allocation identity follows storage when recurrent state swaps buffers.
        std::unordered_map<uint64_t, std::shared_ptr<RuntimeBufferImport>> ImportedBuffers;
    };

} // namespace simaai::llima
