#include "language/speculative/Gemma4MtpHelpers.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>


namespace simaai::llima::gemma4_mtp_helpers
{

    namespace
    {
        uint8_t GetTargetKvLayer(const LanguageModelConfig& model, LayerType layer_type)
        {
            for (int idx = static_cast<int>(model.num_hidden_layers) - 1; idx >= 0; --idx)
            {
                const auto layer_idx = static_cast<uint8_t>(idx);
                if (!model.IsKvSharedLayer(layer_idx)
                    && model.layer_types[layer_idx] == layer_type)
                {
                    return layer_idx;
                }
            }
            throw std::runtime_error(fmt::format(
                "No target KV layer found for Gemma4 MTP layer type {}",
                GetLayerTypeName(layer_type)));
        }
    } // namespace

    std::vector<uint8_t> ResolveTargetKvLayers(
        const VlmConfig& target,
        const VlmConfig& assistant)
    {
        if (assistant.pipeline_cfg.use_strided_kv_cache != target.pipeline_cfg.use_strided_kv_cache)
        {
            throw std::runtime_error("Gemma4 MTP target/draft strided-KV settings must match");
        }
        if (assistant.pipeline_cfg.quantize_kv_cache != target.pipeline_cfg.quantize_kv_cache)
        {
            throw std::runtime_error("Gemma4 MTP target/draft KV quantization settings must match");
        }
        if (assistant.pipeline_cfg.max_num_tokens != target.pipeline_cfg.max_num_tokens)
        {
            throw std::runtime_error("Gemma4 MTP target/draft max_num_tokens must match");
        }

        const uint32_t source_kv_heads   = target.lm_cfg.attn_cfg.num_key_value_heads;
        const uint32_t consumer_kv_heads = assistant.lm_cfg.attn_cfg.num_key_value_heads;
        if (assistant.lm_cfg.layer_types.size() != assistant.lm_cfg.num_hidden_layers)
        {
            throw std::runtime_error("Gemma4 MTP assistant layer_types must match num_hidden_layers");
        }
        std::vector<uint8_t> sources;
        sources.reserve(assistant.lm_cfg.num_hidden_layers);
        for (const auto& layer_type : assistant.lm_cfg.layer_types)
        {
            if (layer_type != LayerType::FullAttention && layer_type != LayerType::SlidingAttention)
            {
                throw std::runtime_error("Gemma4 MTP draft supports attention-only assistant layers");
            }
            const uint8_t  source_layer      = GetTargetKvLayer(target.lm_cfg, layer_type);
            const uint32_t source_head_dim   = target.lm_cfg.attn_cfg.GetHeadDim(layer_type);
            const uint32_t consumer_head_dim = assistant.lm_cfg.attn_cfg.GetHeadDim(layer_type);
            if (source_head_dim != consumer_head_dim || source_kv_heads != consumer_kv_heads)
            {
                throw std::runtime_error(fmt::format(
                    "Gemma4 MTP shared KV shape mismatch for {}: target {}x{}, draft {}x{}",
                    GetLayerTypeName(layer_type),
                    source_kv_heads,
                    source_head_dim,
                    consumer_kv_heads,
                    consumer_head_dim));
            }
            sources.push_back(source_layer);
        }
        return sources;
    }

    uint16_t GetDraftQueryPosition(size_t input_length, size_t max_num_tokens)
    {
        if (input_length == 0)
        {
            throw std::runtime_error("Gemma4 MTP draft requires at least one input token");
        }
        const size_t position_id = input_length - 1;
        if (position_id >= max_num_tokens
            || position_id > std::numeric_limits<uint16_t>::max())
        {
            throw std::runtime_error("Gemma4 MTP draft position exceeds cache capacity");
        }
        return static_cast<uint16_t>(position_id);
    }

    uint16_t GetDraftVisibleSharedKvLen(
        size_t input_length,
        size_t available_shared_kv_len,
        size_t max_num_tokens)
    {
        if (input_length == 0 || available_shared_kv_len == 0)
        {
            throw std::runtime_error(
                "Gemma4 MTP draft requires at least one target KV row");
        }
        if (input_length > max_num_tokens
            || available_shared_kv_len > max_num_tokens
            || max_num_tokens > std::numeric_limits<uint16_t>::max())
        {
            throw std::runtime_error("Gemma4 MTP shared KV length exceeds cache capacity");
        }
        // After rejection, speculative KV remains visible up to the current input length.
        // Cap visibility at the rows actually produced by the target.
        return static_cast<uint16_t>(std::min(input_length, available_shared_kv_len));
    }

    std::vector<Eigen::bfloat16> BuildCausalMask(
        uint16_t num_tokens,
        uint16_t first_visible_token_count,
        uint16_t valid_tokens,
        uint16_t cache_token_idx_begin,
        uint16_t context_length,
        uint16_t sliding_window)
    {
        if (valid_tokens == 0 || valid_tokens > num_tokens
            || first_visible_token_count <= cache_token_idx_begin
            || static_cast<size_t>(first_visible_token_count) + valid_tokens - 1
                   > static_cast<size_t>(cache_token_idx_begin) + context_length)
        {
            throw std::runtime_error("Invalid Gemma4 MTP causal-mask range");
        }
        const Eigen::bfloat16        neg_inf { -std::numeric_limits<float>::infinity() };
        std::vector<Eigen::bfloat16> mask(
            static_cast<size_t>(num_tokens) * context_length,
            neg_inf);
        const size_t first_visible_columns = first_visible_token_count - cache_token_idx_begin;
        for (uint16_t row = 0; row < valid_tokens; ++row)
        {
            const size_t end   = first_visible_columns + row;
            const size_t begin = sliding_window > 0 && end > sliding_window ? end - sliding_window : 0;
            std::fill_n(
                mask.begin() + static_cast<size_t>(row) * context_length + begin,
                end - begin,
                Eigen::bfloat16 { 0.0f });
        }
        return mask;
    }

    std::vector<std::pair<uint32_t, bool>> ResolveDraftTokens(
        std::span<const uint32_t> draft_token_ids,
        std::span<const uint32_t> target_next_token_ids)
    {
        if (target_next_token_ids.empty()
            || target_next_token_ids.size() > draft_token_ids.size() + 1)
        {
            throw std::runtime_error(
                "Invalid Gemma4 MTP verification result");
        }

        std::vector<std::pair<uint32_t, bool>> emitted_tokens;
        emitted_tokens.reserve(draft_token_ids.size() + 1);
        for (size_t depth = 0; depth < target_next_token_ids.size(); ++depth)
        {
            if (depth == draft_token_ids.size())
            {
                emitted_tokens.emplace_back(target_next_token_ids[depth], false);
                return emitted_tokens;
            }
            if (draft_token_ids[depth] != target_next_token_ids[depth])
            {
                emitted_tokens.emplace_back(target_next_token_ids[depth], false);
                return emitted_tokens;
            }
            emitted_tokens.emplace_back(draft_token_ids[depth], true);
        }

        throw std::runtime_error(
            "Gemma4 MTP verification ended without a mismatch or bonus token");
    }

    std::vector<uint32_t> SelectCandidateTokens(
        std::span<const Eigen::bfloat16> centroid_logits,
        std::span<const uint32_t>        token_ordering,
        uint32_t                         top_k_centroids)
    {
        if (centroid_logits.empty() || token_ordering.empty()
            || token_ordering.size() % centroid_logits.size() != 0)
        {
            throw std::runtime_error(
                "Gemma4 masked lm_head vocabulary must divide evenly across centroids");
        }
        if (top_k_centroids == 0 || top_k_centroids > centroid_logits.size())
        {
            throw std::runtime_error("Invalid Gemma4 masked lm_head centroid top-k");
        }

        std::vector<uint32_t> centroid_indices(centroid_logits.size());
        std::iota(centroid_indices.begin(), centroid_indices.end(), 0);
        std::partial_sort(
            centroid_indices.begin(),
            centroid_indices.begin() + top_k_centroids,
            centroid_indices.end(),
            [&](uint32_t left, uint32_t right) {
                const float left_value  = static_cast<float>(centroid_logits[left]);
                const float right_value = static_cast<float>(centroid_logits[right]);
                return left_value != right_value ? left_value > right_value : left < right;
            });

        const size_t          tokens_per_centroid = (token_ordering.size() / centroid_logits.size());
        std::vector<uint32_t> candidate_tokens;
        candidate_tokens.reserve(
            static_cast<size_t>(top_k_centroids) * tokens_per_centroid);
        for (uint32_t rank = 0; rank < top_k_centroids; ++rank)
        {
            const size_t ordering_begin = (static_cast<size_t>(centroid_indices[rank]) * tokens_per_centroid);
            for (size_t offset = 0; offset < tokens_per_centroid; ++offset)
            {
                const uint32_t token = token_ordering[ordering_begin + offset];
                if (token >= token_ordering.size())
                {
                    throw std::runtime_error(
                        "Gemma4 token_ordering contains an out-of-range token ID");
                }
                candidate_tokens.emplace_back(token);
            }
        }
        return candidate_tokens;
    }

} // namespace simaai::llima::gemma4_mtp_helpers
