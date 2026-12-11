#pragma once

#include "ZonosModel.hpp"
#include "speech/ZonosSession.hpp"

#include <bit>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>

namespace simaai::llima
{

    using ZonosTensor  = std::vector<float>;
    using ZonosInputs  = std::map<std::string, std::span<const float>>;
    using ZonosOutputs = std::vector<ZonosTensor>;
    using ZonosExecute = std::function<ZonosOutputs(const std::string&, const ZonosInputs&)>;

    // All compiled codec ports carry BF16. Keep the stored bits between graphs.
    using ZonosCodecTensor  = std::vector<uint16_t>;
    using ZonosCodecInputs  = std::map<std::string, std::span<const uint16_t>>;
    using ZonosCodecOutputs = std::vector<ZonosCodecTensor>;
    using ZonosCodecExecute = std::function<ZonosCodecOutputs(const std::string&, const ZonosCodecInputs&)>;

    inline constexpr uint16_t zonos_pack_bf16(float value)
    {
        auto bits = std::bit_cast<uint32_t>(value);
        return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }

    inline constexpr float zonos_unpack_bf16(uint16_t value)
    {
        return std::bit_cast<float>(uint32_t(value) << 16);
    }

    float zonos_softcap_logit(float value, float cap);

    // Results follow the selected expert order. All experts consume the same router output.
    using ZonosExpertResult = std::function<void(int expert, std::span<const uint16_t> bf16_output)>;
    using ZonosExperts =
        std::function<void(const std::string& prefix, std::span<const int> selected, const ZonosExpertResult& consume)>;
    // Device-backed blocks keep the bank and recurrent state between graph calls.
    struct ZonosResidentCalls
    {
        std::function<void(int rows, int valid, int position)> begin;
        std::function<void(const std::string&, std::span<const int>, const ZonosRoutes&)> experts;
        // The MLA head applies the configured softcap directly to its BF16 output.
        std::function<ZonosTensor(std::span<const float> bank)> capped_logits;
    };
    using ZonosWeights = std::function<std::span<const float>(const std::string&)>;

    ZonosRow zonos_condition_buckets(const nlohmann::json& lm, const std::map<std::string, double>& values);

    // Configs and host weight spans must remain valid for the lifetime of the call.
    // An utterance owns its complete GDN, attention, codec and DSP history.
    class ZonosGraphExecutor
    {
    public:

        ZonosGraphExecutor(nlohmann::json config,
                           nlohmann::json pipeline,
                           ZonosWeights,
                           ZonosExecute,
                           ZonosCodecExecute,
                           ZonosExperts,
                           ZonosResidentCalls resident = {});
        std::vector<ZonosRow> speak(
            const ZonosRow& tokens,
            std::span<const float> speaker,
            const ZonosRow& controls,
            int silence,
            const ZonosSampling&,
            uint32_t seed,
            int budget,
            const std::function<void(std::span<const float>)>& audio,
            const std::function<bool()>& keep_running      = [] { return true; },
            const std::function<float()>& exponential_draw = {},
            ZonosOutput output                             = ZonosOutput::DelayedRows,
            ZonosWaveformMode mode                         = ZonosWaveformMode::Synchronous);

    private:

        nlohmann::json config_, pipeline_;
        ZonosWeights weights_;
        ZonosExecute execute_;
        ZonosCodecExecute codec_execute_;
        ZonosExperts experts_;
        ZonosResidentCalls resident_;
    };
} // namespace simaai::llima
