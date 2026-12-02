#include "language/EmbeddingOffload.hpp"
#include "language/LanguageModelState.hpp"

#include <algorithm>
#include <cstring>
#include <fmt/ranges.h>
#include <stdexcept>

namespace simaai::llima
{

    std::vector<std::map<uint8_t, MlaBufferSlice>> LanguageModel::CreateInputBuffers(
        std::span<const uint32_t> input_token_ids)
    {
        // Log.
        m_Logger->info("Input token ids: [{}]", fmt::join(input_token_ids, ", "));

        // Determine the shape of the buffer for input embeds.
        const uint16_t num_input_tokens        = input_token_ids.size();
        uint16_t       num_padded_input_tokens = num_input_tokens;
        if (m_UseGroupTokenModels)
        {
            for (const auto& offset : m_Cfg.pipeline_cfg.input_token_group_offsets.value())
            {
                if (offset + m_Cfg.pipeline_cfg.input_token_group_size > num_input_tokens)
                {
                    num_padded_input_tokens = offset + m_Cfg.pipeline_cfg.input_token_group_size;
                    break;
                }
            }
        }

        // Allocate the input embeds with padding to the buffer.
        if (m_Assets->OffloadedEmbeddings)
        {
            m_Workspace->OffloadChunkStaging = !m_ImageTokenId.has_value()
                                               || std::find(input_token_ids.begin(), input_token_ids.end(), *m_ImageTokenId) == input_token_ids.end();
            if (m_Workspace->OffloadChunkStaging)
            {
                num_padded_input_tokens = std::max<uint16_t>(
                    m_Cfg.lm_cfg.GetSingleNumTokens(),
                    m_UseGroupTokenModels ? m_Cfg.pipeline_cfg.input_token_group_size : 1);
            }
        }
        DefineBuffer(
            "input_embeds",
            { num_padded_input_tokens, m_Cfg.lm_cfg.hidden_size },
            m_Cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
        MlaBuffer& input_embeds_buf = GetBuffer("input_embeds");
        input_embeds_buf.Allocate();
        input_embeds_buf.Clear();
        if (m_Cfg.pipeline_cfg.quantize_embeddings)
        {
            DefineBuffer("input_embedding_scales", { num_padded_input_tokens, 1 });
            auto& scale_buf = GetBuffer("input_embedding_scales");
            scale_buf.Allocate();
            scale_buf.Clear();
        }

        std::vector<std::map<uint8_t, MlaBufferSlice>> vision_ofm_maps;
        if (m_Cfg.vm_cfg.has_value())
        {
            // Allocate the deepstack feature caches for qwen3 with the same size as input embeds.
            for (size_t i = 0; i < m_Cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
            {
                auto& buf = GetBuffer(fmt::format("deepstack_feature_l{}_active_cache", i));
                buf.Clear();
            }

            // Find all the start idx of the image tokens and create the ofm_maps for each image.
            auto     mm_tokens_per_image = m_Cfg.mm_cfg.value().mm_tokens_per_image;
            uint32_t token_idx           = 0;
            do {
                auto it = std::find(
                    input_token_ids.begin() + token_idx,
                    input_token_ids.end(),
                    m_ImageTokenId);
                if (it == input_token_ids.end())
                {
                    break;
                }

                // Move the token_idx to the start of an image.
                token_idx = std::distance(input_token_ids.begin(), it);

                // Fill the ofm map.
                std::map<uint8_t, MlaBufferSlice> ofm_map;
                ofm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        &GetBuffer("input_embeds"),
                        std::vector<uint32_t> { token_idx, 0 },
                        std::vector<uint32_t> { mm_tokens_per_image, m_Cfg.lm_cfg.hidden_size }));
                const uint8_t deepstack_ofm_begin = m_Cfg.pipeline_cfg.quantize_embeddings ? 2 : 1;
                if (m_Cfg.pipeline_cfg.quantize_embeddings)
                {
                    ofm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(1),
                        std::forward_as_tuple(
                            &GetBuffer("input_embedding_scales"),
                            std::vector<uint32_t> { token_idx, 0 },
                            std::vector<uint32_t> { mm_tokens_per_image, 1 }));
                }
                for (size_t i = 0; i < m_Cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
                {
                    ofm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(i + deepstack_ofm_begin),
                        std::forward_as_tuple(
                            &GetBuffer(fmt::format("deepstack_feature_l{}_active_cache", i)),
                            std::vector<uint32_t> { token_idx, 0 },
                            std::vector<uint32_t> { mm_tokens_per_image, m_Cfg.lm_cfg.hidden_size }));
                }
                vision_ofm_maps.emplace_back(ofm_map);
                token_idx += m_Cfg.mm_cfg.value().mm_tokens_per_image;
            } while (token_idx < input_token_ids.size());
        }
        m_Workspace->PublishBufferBytes();
        return vision_ofm_maps;
    }

    void LanguageModel::PrepareOffloadedPrompt(uint16_t num_tokens, uint16_t token_idx)
    {
        auto& state       = *m_Workspace;
        auto& destination = GetBuffer("input_embeds");
        auto* scales      = m_Cfg.pipeline_cfg.quantize_embeddings ? &GetBuffer("input_embedding_scales") : nullptr;
        if (state.OffloadChunkStaging)
        {
            destination.Clear(false);
            if (scales)
            {
                scales->Clear(false);
            }
        }
        const size_t end   = std::min<size_t>(state.OffloadPromptIds.size(), static_cast<size_t>(token_idx) + num_tokens);
        size_t       begin = token_idx;
        while (begin < end)
        {
            if (m_ImageTokenId && state.OffloadPromptIds[begin] == *m_ImageTokenId)
            {
                ++begin; // Vision has already written this position.
                continue;
            }
            size_t next = begin + 1;
            while (next < end && (!m_ImageTokenId || state.OffloadPromptIds[next] != *m_ImageTokenId))
            {
                ++next;
            }
            GatherEmbeddingRows(
                std::span<const uint32_t>(state.OffloadPromptIds).subspan(begin, next - begin),
                destination,
                scales,
                state.OffloadChunkStaging ? begin - token_idx : begin);
            begin = next;
        }
        if (state.OffloadChunkStaging)
        {
            destination.FlushCache();
            if (scales)
            {
                scales->FlushCache();
            }
        }
    }


    uint16_t LanguageModel::SetInputTextEmbeds(std::span<const uint32_t> input_token_ids)
    {
        // Log.
        m_Logger->info("Cached token ids: [{}]", fmt::join(m_ActiveCache->CachedTokenIds, ", "));

        const uint16_t num_input_tokens = input_token_ids.size();
        if (m_Assets->OffloadedEmbeddings)
        {
            m_Workspace->OffloadPromptIds.assign(input_token_ids.begin(), input_token_ids.end());
        }
        MlaBuffer& buf               = GetBuffer("input_embeds");
        MlaBuffer* scales_buf        = m_Cfg.pipeline_cfg.quantize_embeddings ? &GetBuffer("input_embedding_scales") : nullptr;
        uint32_t   token_idx         = 0;
        uint32_t   num_images        = 0;
        uint16_t   num_cached_tokens = 0;
        while (token_idx < num_input_tokens)
        {
            const auto& token_id = input_token_ids[token_idx];
            if (m_ImageTokenId.has_value() && token_id == m_ImageTokenId.value())
            {
                auto next_token_idx = token_idx + m_Cfg.mm_cfg.value().mm_tokens_per_image;
                ++num_images;
                token_idx = next_token_idx;
            }
            else
            {
                auto next_token_idx = token_idx + 1;
                while (next_token_idx < num_input_tokens
                       && (!m_ImageTokenId
                           || input_token_ids[next_token_idx] != *m_ImageTokenId))
                {
                    ++next_token_idx;
                }
                if (!m_Assets->OffloadedEmbeddings)
                {
                    GatherEmbeddingRows(
                        input_token_ids.subspan(token_idx, next_token_idx - token_idx),
                        buf,
                        scales_buf,
                        token_idx);
                }
                for (auto idx = token_idx; idx < next_token_idx; ++idx)
                {
                    if (num_images == 0
                        && idx == num_cached_tokens
                        && idx < m_ActiveCache->CachedTokenIds.size()
                        && input_token_ids[idx] == m_ActiveCache->CachedTokenIds[idx])
                    {
                        ++num_cached_tokens;
                    }
                }
                token_idx = next_token_idx;
            }
        }
        // Update rope table if needed.
        if (m_Cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope"
            && (m_Workspace->Rope.HasImagePositions || num_images > 0))
        {
            // Previous or current input has image.
            m_Logger->info("Update rope table");
            auto rope_table = CalcMropeWithImage(
                m_Cfg,
                m_Assets->MasterRopeTable,
                m_ImageTokenId.value(),
                input_token_ids);
            UploadRopeTables(rope_table);
        }
        m_Workspace->Rope.HasImagePositions = num_images > 0;

        m_Logger->info("Matching prompt tokens: {:d}", num_cached_tokens);
        return num_cached_tokens;
    }


    std::vector<uint32_t> LanguageModel::GetPerLayerTokenIds(
        std::span<const uint32_t> input_token_ids) const
    {
        // Text-only Gemma4 uses per-layer inputs without defining an image token.
        if (!m_ImageTokenId.has_value())
        {
            return std::vector<uint32_t>(input_token_ids.begin(), input_token_ids.end());
        }

        const uint32_t img_id = m_ImageTokenId.value();
        if (std::find(input_token_ids.begin(), input_token_ids.end(), img_id) == input_token_ids.end())
        {
            return std::vector<uint32_t>(input_token_ids.begin(), input_token_ids.end());
        }
        std::vector<uint32_t> token_ids(input_token_ids.begin(), input_token_ids.end());
        const uint32_t        pad_id = m_PadTokenId.value();
        for (auto& token_id : token_ids)
        {
            if (token_id == img_id)
            {
                token_id = pad_id;
            }
        }
        return token_ids;
    }


    void LanguageModel::UploadPerLayerEmbeddingRows(
        std::span<const uint32_t> token_ids,
        uint16_t                  num_tokens,
        uint16_t                  valid_tokens)
    {
        if (!UsesPerLayerInputs())
        {
            return;
        }
        if (valid_tokens == 0)
        {
            valid_tokens = num_tokens;
        }
        if (valid_tokens > num_tokens || token_ids.size() < valid_tokens)
        {
            throw std::runtime_error("Invalid per-layer embedding staging row count");
        }
        auto&          staging        = GetBuffer(fmt::format("per_layer_emb_staging_n{}", num_tokens));
        const size_t   row_size       = staging.GetShape().back() * staging.GetElemSize();
        auto*          dst            = reinterpret_cast<uint8_t*>(staging.GetVirtualAddr());
        MlaBuffer*     scale_staging  = nullptr;
        const uint8_t* scale_src_base = nullptr;
        size_t         scale_row_size = 0;
        uint8_t*       scale_dst      = nullptr;
        if (m_Cfg.pipeline_cfg.quantize_embeddings)
        {
            scale_staging = &GetBuffer(
                fmt::format("per_layer_emb_staging_scale_n{}", num_tokens));
            scale_row_size = scale_staging->GetBufLen(std::vector<uint32_t> { 1, 1 });
            scale_dst      = reinterpret_cast<uint8_t*>(scale_staging->GetVirtualAddr());
            scale_src_base = reinterpret_cast<const uint8_t*>(
                GetBuffer("per_layer_embedding_scales").GetVirtualAddr());
        }
        if (m_Assets->OffloadedEmbeddings)
        {
            m_Assets->OffloadedEmbeddings->PerLayer->Gather(
                token_ids.first(valid_tokens),
                dst,
                row_size);
        }
        for (uint16_t i = 0; i < valid_tokens; ++i)
        {
            if (!m_Assets->OffloadedEmbeddings)
            {
                const size_t shard_idx    = token_ids[i] / m_Assets->PerLayerEmbeddingRowsPerShard;
                const size_t row_in_shard = token_ids[i] % m_Assets->PerLayerEmbeddingRowsPerShard;
                const auto*  src          = reinterpret_cast<const uint8_t*>(
                                      m_Assets->PerLayerEmbeddingShards[shard_idx]->GetVirtualAddr())
                                  + row_in_shard * row_size;
                std::memcpy(dst + i * row_size, src, row_size);
            }
            if (scale_staging != nullptr)
            {
                const auto* scale_src = scale_src_base
                                        + static_cast<size_t>(token_ids[i]) * scale_row_size;
                std::memcpy(scale_dst + i * scale_row_size, scale_src, scale_row_size);
            }
        }
        staging.FlushCache();
        if (scale_staging != nullptr)
        {
            scale_staging->FlushCache();
        }
    }


    void LanguageModel::ComputeAndUploadPerLayerInputsPrefill(
        uint16_t num_tokens,
        uint16_t token_idx,
        uint16_t num_input_tokens)
    {
        std::vector<uint32_t> token_ids(num_tokens, 0);
        const auto            num_prompt_tokens = std::min<uint16_t>(num_tokens, num_input_tokens - token_idx);
        for (uint16_t i = 0; i < num_prompt_tokens; ++i)
        {
            token_ids[i] = m_Workspace->PromptPerLayerTokenIds[token_idx + i];
        }
        UploadPerLayerEmbeddingRows(token_ids, num_tokens);
    }

    void LanguageModel::UploadRopeTables(const RopeTable& global, const RopeTable* local)
    {
        const auto& rope = m_Workspace->Rope;
        rope.GlobalReal->Upload(global.Re.data());
        rope.GlobalImag->Upload(global.Im.data());
        if (local)
        {
            rope.LocalReal->Upload(local->Re.data());
            rope.LocalImag->Upload(local->Im.data());
        }
    }

    void LanguageModel::UploadRopeRows(const RopeTable& host, std::span<const int32_t> positions, uint16_t width, MlaBuffer& real, MlaBuffer& imag)
    {
        if (positions.size() > width)
        {
            throw std::invalid_argument("RoPE row count exceeds the compiled width");
        }
        const auto                   dim = real.GetShape().back();
        std::vector<Eigen::bfloat16> real_rows(static_cast<size_t>(width) * dim, Eigen::bfloat16 { 0.0f });
        std::vector<Eigen::bfloat16> imag_rows(real_rows.size(), Eigen::bfloat16 { 0.0f });
        for (size_t row = 0; row < positions.size(); ++row)
        {
            const auto position = positions[row];
            if (position < 0 || (static_cast<size_t>(position) + 1) * dim > std::min(host.Re.size(), host.Im.size()))
            {
                throw std::out_of_range("RoPE position exceeds the host table");
            }
            const auto source = static_cast<size_t>(position) * dim;
            std::copy_n(host.Re.data() + source, dim, real_rows.data() + row * dim);
            std::copy_n(host.Im.data() + source, dim, imag_rows.data() + row * dim);
        }
        const auto bytes = real_rows.size() * sizeof(Eigen::bfloat16);
        real.UploadRaw(real_rows.data(), 0, bytes);
        imag.UploadRaw(imag_rows.data(), 0, bytes);
    }

    LanguageModel::StepInput LanguageModel::DecodeEmbedding(uint32_t token_id)
    {
        const bool offloaded = static_cast<bool>(m_Assets->OffloadedEmbeddings);
        auto&      values    = GetBuffer(offloaded ? "offload_decode_embeds" : "embeddings");
        auto*      scales    = m_Cfg.pipeline_cfg.quantize_embeddings ? &GetBuffer(offloaded ? "offload_decode_scales" : "embedding_scales") : nullptr;
        if (offloaded)
        {
            GatherEmbeddingRows({ &token_id, 1 }, values, scales);
        }
        return { &values, scales, offloaded ? 0 : token_id, 1 };
    }

    std::vector<Eigen::bfloat16> LanguageModel::ReadEmbeddingRowBf16(uint32_t token_id)
    {
        if (token_id >= m_Cfg.lm_cfg.token_cfg.vocab_size)
        {
            throw std::out_of_range(fmt::format("Embedding token ID {} is outside the vocabulary", token_id));
        }
        const auto  input      = DecodeEmbedding(token_id);
        auto&       embeddings = *input.Values;
        const auto& shape      = embeddings.GetShape();
        if (shape.size() != 2 || input.Row >= shape.front())
        {
            throw std::runtime_error("Invalid token embedding table");
        }
        const uint32_t hidden_size = static_cast<uint32_t>(shape.back());
        const size_t   row_bytes   = embeddings.GetBufLen(
            std::vector<uint32_t> { 1, hidden_size });
        const auto* row_base = reinterpret_cast<const uint8_t*>(
                                   embeddings.GetVirtualAddr())
                               + static_cast<size_t>(input.Row) * row_bytes;

        std::vector<Eigen::bfloat16> row(hidden_size);
        if (embeddings.GetDtype() == "bfloat16")
        {
            std::memcpy(row.data(), row_base, hidden_size * sizeof(Eigen::bfloat16));
            return row;
        }

        if (embeddings.GetDtype() != "int8")
        {
            throw std::runtime_error(fmt::format(
                "Unsupported embedding dtype: {}",
                embeddings.GetDtype()));
        }

        auto&        scales          = *input.Scales;
        const size_t scale_row_bytes = scales.GetBufLen(std::vector<uint32_t> { 1, 1 });
        const auto*  scale_base      = reinterpret_cast<const uint8_t*>(
                                     scales.GetVirtualAddr())
                                 + static_cast<size_t>(input.Row) * scale_row_bytes;
        const auto  scale     = *reinterpret_cast<const Eigen::bfloat16*>(scale_base);
        const float scale_f   = static_cast<float>(scale) / 127.0f;
        const auto* quantized = reinterpret_cast<const int8_t*>(row_base);
        for (uint32_t i = 0; i < hidden_size; ++i)
        {
            row[i] = Eigen::bfloat16(static_cast<float>(quantized[i]) * scale_f);
        }
        return row;
    }

    void LanguageModel::GatherEmbeddingRows(std::span<const uint32_t> ids, MlaBuffer& destination, MlaBuffer* scales, size_t row_begin)
    {
        const auto& shape = destination.GetShape();
        const auto  dtype = m_Cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16";
        if (shape.size() != 2 || shape.back() != m_Cfg.lm_cfg.hidden_size || row_begin > shape.front() || ids.size() > shape.front() - row_begin || destination.GetDtype() != dtype || (m_Cfg.pipeline_cfg.quantize_embeddings != (scales != nullptr)))
        {
            throw std::runtime_error("Invalid embedding staging shape or dtype");
        }
        const size_t stride =
            destination.GetBufLen(std::vector<uint32_t> { 1, m_Cfg.lm_cfg.hidden_size });
        auto* dst = static_cast<uint8_t*>(destination.GetVirtualAddr()) + row_begin * stride;
        if (m_Assets->OffloadedEmbeddings)
        {
            m_Assets->OffloadedEmbeddings->Normal->Gather(ids, dst, stride);
        }
        else
        {
            const auto& source = GetBuffer("embeddings");
            if (source.GetShape().size() != 2 || source.GetShape().back() != shape.back() || source.GetDtype() != destination.GetDtype() || source.GetBufLen(std::vector<uint32_t> { 1, m_Cfg.lm_cfg.hidden_size }) != stride)
            {
                throw std::runtime_error("Embedding staging source shape, dtype, or stride mismatch");
            }
            for (auto id : ids)
            {
                if (id >= source.GetShape().front())
                {
                    throw std::out_of_range("Embedding token ID exceeds vocabulary");
                }
            }
            const auto* src = static_cast<const uint8_t*>(source.GetVirtualAddr());
            for (size_t i = 0; i < ids.size(); ++i)
            {
                std::memcpy(dst + i * stride, src + ids[i] * stride, stride);
            }
        }
        if (scales)
        {
            if (scales->GetShape().size() != 2 || scales->GetShape().back() != 1 || row_begin > scales->GetShape().front() || ids.size() > scales->GetShape().front() - row_begin)
            {
                throw std::runtime_error("Invalid embedding scale staging shape");
            }
            auto&        source       = GetBuffer("embedding_scales");
            const size_t scale_stride = source.GetBufLen(std::vector<uint32_t> { 1, 1 });
            if (scales->GetBufLen(std::vector<uint32_t> { 1, 1 }) != scale_stride)
            {
                throw std::runtime_error("Invalid embedding scale stride");
            }
            for (size_t i = 0; i < ids.size(); ++i)
            {
                std::memcpy(
                    static_cast<uint8_t*>(scales->GetVirtualAddr()) + (row_begin + i) * scale_stride,
                    static_cast<const uint8_t*>(source.GetVirtualAddr()) + ids[i] * scale_stride,
                    scale_stride);
            }
            if (!ids.empty())
            {
                scales->FlushCache(row_begin * scale_stride, ids.size() * scale_stride);
            }
        }
        if (!ids.empty())
        {
            destination.FlushCache(row_begin * stride, ids.size() * stride);
        }
    }

    void LanguageModel::StageEmbeddingRows(LanguageModel&            source_model,
                                           std::span<const uint32_t> token_ids,
                                           MlaBuffer&                destination,
                                           MlaBuffer*                destination_scales)
    {
        const bool fills_destination =
            (destination.GetShape().size() == 2 && token_ids.size() == destination.GetShape().front() && (destination_scales == nullptr || (destination_scales->GetShape().size() == 2 && token_ids.size() == destination_scales->GetShape().front())));
        if (!fills_destination)
        {
            destination.Clear(false);
            if (destination_scales)
            {
                destination_scales->Clear(false);
            }
        }
        source_model.GatherEmbeddingRows(token_ids, destination, destination_scales);
        // Speculative batches can have fewer valid rows than their MLA shape.
        // Publish the cleared padding as well as the gathered rows.
        if (!fills_destination)
        {
            destination.FlushCache();
            if (destination_scales)
            {
                destination_scales->FlushCache();
            }
        }
    }

} // namespace simaai::llima
