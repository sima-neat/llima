#include "language/LanguageModelState.hpp"

#include <algorithm>
#include <stdexcept>

namespace simaai::llima
{

    void LanguageModel::InitMoeHostCache()
    {
        const auto&    moe         = m_Cfg.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;

        // Same num_tokens set the MoE buffers were defined for, and the set of moe_nt values
        // _run_moe_post can ask for.
        std::vector<uint16_t> num_tokens_vec { m_Cfg.lm_cfg.GetSingleNumTokens() };
        if (m_UseGroupTokenModels)
        {
            num_tokens_vec.emplace_back(m_Cfg.pipeline_cfg.input_token_group_size);
        }

        m_MoeHost.clear();
        m_MoeHost.reserve(num_tokens_vec.size());
        for (const auto& nt : num_tokens_vec)
        {
            MoeHostCache mh;
            mh.NumTokens               = nt;
            mh.Values                  = &GetBuffer(fmt::format("n{}_router_values", nt));
            mh.Indices                 = &GetBuffer(fmt::format("n{}_router_indices", nt));
            mh.Weights                 = &GetBuffer(fmt::format("n{}_router_weights", nt));
            const uint16_t num_outputs = nt == 1 ? top_k : num_experts;
            mh.ExpertOut.reserve(num_outputs);
            for (uint16_t e = 0; e < num_outputs; ++e)
            {
                mh.ExpertOut.emplace_back(&GetBuffer(fmt::format("n{}_expert{}", nt, e)));
            }
            // Only the single-token variant takes the slot-routing path in _run_moe_post.
            if (nt == 1)
            {
                mh.SlotOfm.resize(top_k);
                for (uint16_t slot = 0; slot < top_k; ++slot)
                {
                    mh.SlotOfm[slot].emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(0),
                        std::forward_as_tuple(
                            mh.ExpertOut[slot],
                            std::vector<uint32_t> { 0, 0 },
                            std::vector<uint32_t> { 1, m_Cfg.lm_cfg.hidden_size }));
                }
            }
            mh.ValuesScratch.resize(static_cast<size_t>(nt) * top_k);
            mh.IndicesScratch.resize(static_cast<size_t>(nt) * top_k);
            mh.WeightsScratch.resize(static_cast<size_t>(nt) * num_experts);
            mh.ActivatedScratch.resize(num_experts);
            m_MoeHost.emplace_back(std::move(mh));
        }
    }


    LanguageModel::MoeHostCache& LanguageModel::GetMoeHost(uint16_t moe_nt)
    {
        // At most two entries (single-token and group), so a scan beats any container.
        for (auto& mh : m_MoeHost)
        {
            if (mh.NumTokens == moe_nt)
            {
                return mh;
            }
        }
        throw std::runtime_error(
            fmt::format("No MoE host cache defined for num_tokens = {}", moe_nt));
    }


    void LanguageModel::RunMoePost(
        std::map<uint8_t, MlaBufferSlice>* ifm_map,
        uint16_t                           num_tokens,
        uint8_t                            layer_idx)
    {
        const auto&    moe         = m_Cfg.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;
        const bool     is_last     = (layer_idx == m_Cfg.lm_cfg.num_hidden_layers - 1);
        // The last layer processes only the last token (n1), like the non-MoE last post.
        const uint16_t moe_nt = (is_last && !m_Cfg.lm_cfg.IsSpecDecode()) ? 1 : num_tokens;

        const LayerProgramKey model_key { num_tokens, layer_idx };

        // Router -> values + indices + residual + norm(h) (TopK+softmax on MLA).
        m_Workspace->Stages.Router.at(model_key).AddToQueue(ifm_map);

        // Flush this layer's pre+cache+router (+ prev layer's experts+ws) so indices are ready.
        MlaModelWithBuffer::RunQueue();

        // Host: scatter the k weights into dense router_weights (indices are int32 from the MLA).
        MoeHostCache& mh        = GetMoeHost(moe_nt);
        auto&         values    = mh.ValuesScratch;
        auto&         indices   = mh.IndicesScratch;
        auto&         weights   = mh.WeightsScratch;
        auto&         activated = mh.ActivatedScratch;
        mh.Values->Download(values.data());
        mh.Indices->Download(indices.data());
        std::fill(weights.begin(), weights.end(), Eigen::bfloat16(0.0f));
        std::fill(activated.begin(), activated.end(), uint8_t { 0 });

        // Scatter each row's selections and record the experts needed by prefill.
        for (uint16_t r = 0; r < moe_nt; ++r)
        {
            for (uint16_t j = 0; j < top_k; ++j)
            {
                const size_t  sel    = static_cast<size_t>(r) * top_k + j;
                const int32_t expert = indices[sel];
                if (expert < 0 || expert >= num_experts)
                {
                    throw std::runtime_error(fmt::format(
                        "MoE router emitted out-of-range expert index {} at selection {} "
                        "(layer {}, num_experts {})",
                        expert,
                        sel,
                        layer_idx,
                        num_experts));
                }
                weights[static_cast<size_t>(r) * num_experts + expert] = values[sel];
                activated[expert]                                      = 1;
            }
        }
        mh.Weights->Upload(weights.data());

        // Experts. Prefill runs the selected experts (rest zeroed); decode runs the top-k,
        // routing each into the first combine slots.
        if (moe_nt > 1)
        {
            for (uint16_t e = 0; e < num_experts; ++e)
            {
                if (activated[e])
                {
                    m_Workspace->Stages.Experts.at({ num_tokens, layer_idx, e }).AddToQueue();
                }
                else
                {
                    mh.ExpertOut[e]->Clear();
                }
            }
        }
        else
        {
            for (uint16_t slot = 0; slot < top_k; ++slot)
            {
                const uint16_t e = static_cast<uint16_t>(indices[slot]); // moe_nt==1 row 0
                // Route this expert's output into combine slot `slot` (prebuilt override).
                m_Workspace->Stages.Experts.at({ num_tokens, layer_idx, e })
                    .AddToQueue(nullptr, &mh.SlotOfm[slot]);
            }
        }

        // Weighted sum -> layer output. No flush: experts+ws ride to the next router flush.
        m_Workspace->Stages.Weightedsum.at(model_key).AddToQueue();
    }

} // namespace simaai::llima
