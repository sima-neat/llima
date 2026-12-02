#pragma once

#include <atomic>
#include <csignal>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "VisionLanguageModel.hpp"
#include "WhisperModel.hpp"


namespace simaai::llima
{

    // Models a frontend serves: the target, an optional Whisper model and an optional draft
    // that the target uses for speculative decoding. The draft is destroyed first.
    struct FrontendModels
    {
        FrontendModels(
            const std::filesystem::path&                model_path,
            const std::optional<std::filesystem::path>& draft_model_path,
            const std::optional<std::filesystem::path>& whisper_model_path = std::nullopt,
            const ModelOptions&                         options            = {});

        std::unique_ptr<VisionLanguageModel> Target;
        std::unique_ptr<WhisperModel>        Whisper;
        std::unique_ptr<VisionLanguageModel> Draft;
    };


    // Allows one live instance of T_Owner. Declare it as the owner's first member: the slot is
    // claimed before any model loads, so a second instance fails before loading anything, and it
    // is released when the owner is destroyed or its construction throws.
    template <class T_Owner>
    class SingleInstance
    {
    public:

        explicit SingleInstance(std::string_view name)
        {
            if (s_Taken.exchange(true))
            {
                throw std::runtime_error("Only one " + std::string(name) + " instance can be created");
            }
        }

        ~SingleInstance()
        {
            s_Taken = false;
        }

        SingleInstance(const SingleInstance&)            = delete;
        SingleInstance& operator=(const SingleInstance&) = delete;

    private:

        inline static std::atomic<bool> s_Taken = false;
    };


    // Routes Ctrl-C to the owner's Stop(). Declare it as the owner's last member: the handler is
    // installed after the other members are constructed and the previous action is restored
    // before they are destroyed; the owner's constructor and destructor bodies run with the
    // handler installed. Frontends of different types destroyed in other than reverse order
    // restore each other's handlers out of order; one frontend per process is the supported use.
    template <class T_Owner>
    class SigintStop
    {
    public:

        explicit SigintStop(T_Owner& owner)
        {
            s_Owner                 = &owner;
            struct sigaction action = {};
            action.sa_handler       = &HandleSigint;
            sigemptyset(&action.sa_mask);
            sigaction(SIGINT, &action, &m_OldAction);
        }

        ~SigintStop()
        {
            sigaction(SIGINT, &m_OldAction, nullptr);
            s_Owner = nullptr;
        }

        SigintStop(const SigintStop&)            = delete;
        SigintStop& operator=(const SigintStop&) = delete;

    private:

        static void HandleSigint(int /*signal*/)
        {
            if (T_Owner* owner = s_Owner.load())
            {
                owner->Stop();
            }
        }

        inline static std::atomic<T_Owner*> s_Owner     = nullptr;
        struct sigaction                    m_OldAction = {};
    };

} // namespace simaai::llima
