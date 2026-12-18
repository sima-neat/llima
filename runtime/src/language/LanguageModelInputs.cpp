#include "language/EmbeddingOffload.hpp"
#include "language/LanguageModelState.hpp"

#include <algorithm>
#include <cstring>
#include <fmt/ranges.h>
#include <stdexcept>

namespace simaai::llima
{

    LanguageModel::MediaOutputMaps LanguageModel::create_input_buffers(std::span<const uint32_t> input_token_ids,
                                                                       std::span<const ImageTokenLayout> image_layouts)
    {
        workspace_->pooled_grid.reset();
        // Log.
        logger_->info("Input token ids: [{}]", fmt::join(input_token_ids, ", "));
        workspace_->image_layouts.assign(image_layouts.begin(), image_layouts.end());

        // Determine the shape of the buffer for input embeds.
        const auto num_input_tokens    = input_token_ids.size();
        size_t num_padded_input_tokens = num_input_tokens;
        if (use_group_token_models_)
        {
            for (const auto& offset : cfg_.pipeline_cfg.input_token_group_offsets.value())
            {
                if (offset + cfg_.pipeline_cfg.input_token_group_size > num_input_tokens)
                {
                    num_padded_input_tokens = offset + cfg_.pipeline_cfg.input_token_group_size;
                    break;
                }
            }
        }

        std::vector<uint32_t> audio_starts;
        if (audio_token_id_)
        {
            for (uint32_t i = 0; i < num_input_tokens; ++i)
            {
                if (input_token_ids[i] == *audio_token_id_ && (i == 0 || input_token_ids[i - 1] != *audio_token_id_))
                {
                    audio_starts.push_back(i);
                    // The audio ELF writes the compiled extent, including padded rows.
                    num_padded_input_tokens =
                        std::max(num_padded_input_tokens, size_t { i } + cfg_.audio_cfg->max_tokens);
                }
            }
        }

        // Allocate the input embeds with padding to the buffer.
        if (assets_->offloaded_embeddings)
        {
            workspace_->offload_chunk_staging =
                audio_starts.empty()
                && (!image_token_id_
                    || std::find(input_token_ids.begin(), input_token_ids.end(), *image_token_id_)
                           == input_token_ids.end());
            if (workspace_->offload_chunk_staging)
            {
                num_padded_input_tokens =
                    std::max<uint16_t>(cfg_.lm_cfg.get_single_num_tokens(),
                                       use_group_token_models_ ? cfg_.pipeline_cfg.input_token_group_size : 1);
            }
        }
        define_buffer("input_embeds", { num_padded_input_tokens, cfg_.lm_cfg.hidden_size },
                      cfg_.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
        MlaBuffer& input_embeds_buf = get_buffer("input_embeds");
        input_embeds_buf.allocate();
        input_embeds_buf.clear();
        if (cfg_.pipeline_cfg.quantize_embeddings)
        {
            define_buffer("input_embedding_scales", { num_padded_input_tokens, 1 });
            auto& scale_buf = get_buffer("input_embedding_scales");
            scale_buf.allocate();
            scale_buf.clear();
        }

        const auto embedding_outputs = [&](uint32_t begin, uint32_t rows) {
            std::map<uint8_t, MlaBufferSlice> outputs {
                { 0, { &input_embeds_buf, { begin, 0 }, { rows, cfg_.lm_cfg.hidden_size } } }
            };
            if (cfg_.pipeline_cfg.quantize_embeddings)
            {
                outputs.emplace(1, MlaBufferSlice { &get_buffer("input_embedding_scales"), { begin, 0 }, { rows, 1 } });
            }
            return outputs;
        };
        MediaOutputMaps outputs;
        for (const auto start : audio_starts)
        {
            outputs.audio.push_back(embedding_outputs(start, cfg_.audio_cfg->max_tokens));
        }
        if (cfg_.vm_cfg.has_value())
        {
            // Allocate the deepstack feature caches for qwen3 with the same size as input embeds.
            for (size_t i = 0; i < cfg_.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
            {
                auto& buf = get_buffer(fmt::format("deepstack_feature_l{}_active_cache", i));
                buf.clear();
            }

            // Find all the start idx of the image tokens and create the ofm_maps for each image.
            uint32_t token_idx = 0;
            do {
                auto it = std::find(input_token_ids.begin() + token_idx, input_token_ids.end(), image_token_id_);
                if (it == input_token_ids.end()) { break; }

                // Move the token_idx to the start of an image.
                token_idx                      = std::distance(input_token_ids.begin(), it);
                const auto mm_tokens_per_image = static_cast<uint32_t>(get_image_token_rows(outputs.images.size()));
                if (!image_layouts.empty())
                {
                    // A merged image is one contiguous span of its kept tokens.
                    const auto span_end =
                        std::find_if(it, input_token_ids.end(), [this](uint32_t id) { return id != image_token_id_; });
                    if (outputs.images.size() >= image_layouts.size()
                        || std::distance(it, span_end) != mm_tokens_per_image)
                    {
                        throw std::invalid_argument("The prompt's image tokens do not match the merged images");
                    }
                }

                // Fill the ofm map.
                auto ofm_map                      = embedding_outputs(token_idx, mm_tokens_per_image);
                const uint8_t deepstack_ofm_begin = cfg_.pipeline_cfg.quantize_embeddings ? 2 : 1;
                for (size_t i = 0; i < cfg_.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
                {
                    ofm_map.emplace(
                        std::piecewise_construct, std::forward_as_tuple(i + deepstack_ofm_begin),
                        std::forward_as_tuple(&get_buffer(fmt::format("deepstack_feature_l{}_active_cache", i)),
                                              std::vector<uint32_t> { token_idx, 0 },
                                              std::vector<uint32_t> { mm_tokens_per_image, cfg_.lm_cfg.hidden_size }));
                }
                outputs.images.emplace_back(std::move(ofm_map));
                token_idx += mm_tokens_per_image;
            } while (token_idx < input_token_ids.size());
            if (!image_layouts.empty() && outputs.images.size() != image_layouts.size())
            {
                throw std::invalid_argument("The prompt's image tokens do not match the merged images");
            }
        }
        workspace_->publish_buffer_bytes();
        return outputs;
    }

    size_t LanguageModel::get_image_token_rows(size_t image_idx) const
    {
        if (const auto& grid = workspace_->pooled_grid) { return grid->tokens(); }
        const auto& layouts = workspace_->image_layouts;
        if (image_idx < layouts.size() && !layouts[image_idx].cells.empty()) { return layouts[image_idx].cells.size(); }
        return cfg_.mm_cfg.value().mm_tokens_per_image;
    }

    void LanguageModel::prepare_offloaded_prompt(uint16_t num_tokens, uint16_t token_idx)
    {
        auto& state       = *workspace_;
        auto& destination = get_buffer("input_embeds");
        auto* scales      = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        if (state.offload_chunk_staging)
        {
            destination.clear(false);
            if (scales) { scales->clear(false); }
        }
        const size_t end =
            std::min<size_t>(state.offload_prompt_ids.size(), static_cast<size_t>(token_idx) + num_tokens);
        size_t begin = token_idx;
        while (begin < end)
        {
            if (is_media_token(state.offload_prompt_ids[begin]))
            {
                ++begin; // Vision has already written this position.
                continue;
            }
            size_t next = begin + 1;
            while (next < end && !is_media_token(state.offload_prompt_ids[next])) { ++next; }
            gather_embedding_rows(std::span<const uint32_t>(state.offload_prompt_ids).subspan(begin, next - begin),
                                  destination, scales, state.offload_chunk_staging ? begin - token_idx : begin);
            begin = next;
        }
        if (state.offload_chunk_staging)
        {
            destination.flush_cache();
            if (scales) { scales->flush_cache(); }
        }
    }


    uint16_t LanguageModel::set_input_text_embeds(std::span<const uint32_t> input_token_ids)
    {
        // Log.
        logger_->info("Cached token ids: [{}]", fmt::join(active_cache_->cached_token_ids, ", "));

        const uint16_t num_input_tokens = input_token_ids.size();
        if (assets_->offloaded_embeddings)
        {
            workspace_->offload_prompt_ids.assign(input_token_ids.begin(), input_token_ids.end());
        }
        MlaBuffer& buf        = get_buffer("input_embeds");
        MlaBuffer* scales_buf = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        uint32_t token_idx    = 0;
        uint32_t num_images   = 0;
        bool seen_media       = false;
        uint16_t num_cached_tokens = 0;
        while (token_idx < num_input_tokens)
        {
            const auto& token_id = input_token_ids[token_idx];
            if (is_media_token(token_id))
            {
                seen_media = true;
                if (token_id == audio_token_id_)
                {
                    do {
                        ++token_idx;
                    } while (token_idx < num_input_tokens && input_token_ids[token_idx] == token_id);
                }
                else
                {
                    token_idx += get_image_token_rows(num_images);
                    ++num_images;
                }
            }
            else
            {
                auto next_token_idx = token_idx + 1;
                while (next_token_idx < num_input_tokens && !is_media_token(input_token_ids[next_token_idx]))
                {
                    ++next_token_idx;
                }
                if (!assets_->offloaded_embeddings)
                {
                    gather_embedding_rows(input_token_ids.subspan(token_idx, next_token_idx - token_idx), buf,
                                          scales_buf, token_idx);
                }
                for (auto idx = token_idx; idx < next_token_idx; ++idx)
                {
                    if (!seen_media && idx == num_cached_tokens && idx < active_cache_->cached_token_ids.size()
                        && input_token_ids[idx] == active_cache_->cached_token_ids[idx])
                    {
                        ++num_cached_tokens;
                    }
                }
                token_idx = next_token_idx;
            }
        }
        const auto& cached_ids = active_cache_->cached_token_ids;
        if (num_cached_tokens == num_input_tokens && num_cached_tokens > 0 && (image_token_id_ || audio_token_id_)
            && std::any_of(cached_ids.begin() + num_cached_tokens, cached_ids.end(),
                           [this](uint32_t token) { return is_media_token(token); }))
        {
            // Recompute the last row if the new text prompt ends before old media.
            // The next cached token came from the old prompt, not a prediction for this prefix.
            --num_cached_tokens;
        }
        // Update rope table if needed.
        if (cfg_.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope"
            && (workspace_->rope.has_image_positions || num_images > 0))
        {
            // Previous or current input has image.
            logger_->info("Update rope table");
            std::optional<VlmConfig> compact;
            if (const auto& grid = workspace_->pooled_grid; grid && num_images)
            {
                compact.emplace(cfg_);
                compact->mm_cfg->mm_tokens_per_image = grid->tokens();
                compact->vm_cfg->num_spatial_patches = { static_cast<uint16_t>(2 * grid->rows),
                                                         static_cast<uint16_t>(2 * grid->columns) };
            }
            auto rope_table =
                calc_mrope_with_image(compact ? *compact : cfg_, assets_->master_rope_table, image_token_id_.value(),
                                      input_token_ids, workspace_->image_layouts);
            upload_rope_tables(rope_table);
        }
        workspace_->rope.has_image_positions = num_images > 0;

        logger_->info("Matching prompt tokens: {:d}", num_cached_tokens);
        return num_cached_tokens;
    }


    std::vector<uint32_t> LanguageModel::get_per_layer_token_ids(std::span<const uint32_t> input_token_ids) const
    {
        std::vector<uint32_t> token_ids(input_token_ids.begin(), input_token_ids.end());
        for (auto& token_id : token_ids)
        {
            if (is_media_token(token_id)) { token_id = pad_token_id_.value(); }
        }
        return token_ids;
    }


    void LanguageModel::upload_per_layer_embedding_rows(std::span<const uint32_t> token_ids,
                                                        uint16_t num_tokens,
                                                        uint16_t valid_tokens)
    {
        if (!uses_per_layer_inputs()) { return; }
        if (valid_tokens == 0) { valid_tokens = num_tokens; }
        if (valid_tokens > num_tokens || token_ids.size() < valid_tokens)
        {
            throw std::runtime_error("Invalid per-layer embedding staging row count");
        }
        auto& staging                 = get_buffer(fmt::format("per_layer_emb_staging_n{}", num_tokens));
        const size_t row_size         = staging.get_shape().back() * staging.get_elem_size();
        auto* dst                     = reinterpret_cast<uint8_t*>(staging.get_virtual_addr());
        MlaBuffer* scale_staging      = nullptr;
        const uint8_t* scale_src_base = nullptr;
        size_t scale_row_size         = 0;
        uint8_t* scale_dst            = nullptr;
        if (cfg_.pipeline_cfg.quantize_embeddings)
        {
            scale_staging  = &get_buffer(fmt::format("per_layer_emb_staging_scale_n{}", num_tokens));
            scale_row_size = scale_staging->get_buf_len(std::vector<uint32_t> { 1, 1 });
            scale_dst      = reinterpret_cast<uint8_t*>(scale_staging->get_virtual_addr());
            scale_src_base =
                reinterpret_cast<const uint8_t*>(get_buffer("per_layer_embedding_scales").get_virtual_addr());
        }
        if (assets_->offloaded_embeddings)
        {
            assets_->offloaded_embeddings->per_layer->gather(token_ids.first(valid_tokens), dst, row_size);
        }
        for (uint16_t i = 0; i < valid_tokens; ++i)
        {
            if (!assets_->offloaded_embeddings)
            {
                const size_t shard_idx    = token_ids[i] / assets_->per_layer_embedding_rows_per_shard;
                const size_t row_in_shard = token_ids[i] % assets_->per_layer_embedding_rows_per_shard;
                const auto* src =
                    reinterpret_cast<const uint8_t*>(assets_->per_layer_embedding_shards[shard_idx]->get_virtual_addr())
                    + row_in_shard * row_size;
                std::memcpy(dst + i * row_size, src, row_size);
            }
            if (scale_staging != nullptr)
            {
                const auto* scale_src = scale_src_base + static_cast<size_t>(token_ids[i]) * scale_row_size;
                std::memcpy(scale_dst + i * scale_row_size, scale_src, scale_row_size);
            }
        }
        staging.flush_cache();
        if (scale_staging != nullptr) { scale_staging->flush_cache(); }
    }


    void LanguageModel::compute_and_upload_per_layer_inputs_prefill(uint16_t num_tokens,
                                                                    uint16_t token_idx,
                                                                    uint16_t num_input_tokens)
    {
        std::vector<uint32_t> token_ids(num_tokens, 0);
        const auto num_prompt_tokens = std::min<uint16_t>(num_tokens, num_input_tokens - token_idx);
        for (uint16_t i = 0; i < num_prompt_tokens; ++i)
        {
            token_ids[i] = workspace_->prompt_per_layer_token_ids[token_idx + i];
        }
        upload_per_layer_embedding_rows(token_ids, num_tokens);
    }

    void LanguageModel::upload_rope_tables(const RopeTable& global, const RopeTable* local)
    {
        const auto& rope = workspace_->rope;
        rope.global_real->upload(global.re.data());
        rope.global_imag->upload(global.im.data());
        if (local)
        {
            rope.local_real->upload(local->re.data());
            rope.local_imag->upload(local->im.data());
        }
    }

    void LanguageModel::upload_rope_rows(const RopeTable& host,
                                         std::span<const int32_t> positions,
                                         uint16_t width,
                                         MlaBuffer& real,
                                         MlaBuffer& imag)
    {
        if (positions.size() > width) { throw std::invalid_argument("RoPE row count exceeds the compiled width"); }
        const auto dim = real.get_shape().back();
        std::vector<Eigen::bfloat16> real_rows(static_cast<size_t>(width) * dim, Eigen::bfloat16 { 0.0f });
        std::vector<Eigen::bfloat16> imag_rows(real_rows.size(), Eigen::bfloat16 { 0.0f });
        for (size_t row = 0; row < positions.size(); ++row)
        {
            const auto position = positions[row];
            if (position < 0 || (static_cast<size_t>(position) + 1) * dim > std::min(host.re.size(), host.im.size()))
            {
                throw std::out_of_range("RoPE position exceeds the host table");
            }
            const auto source = static_cast<size_t>(position) * dim;
            std::copy_n(host.re.data() + source, dim, real_rows.data() + row * dim);
            std::copy_n(host.im.data() + source, dim, imag_rows.data() + row * dim);
        }
        const auto bytes = real_rows.size() * sizeof(Eigen::bfloat16);
        real.upload_raw(real_rows.data(), 0, bytes);
        imag.upload_raw(imag_rows.data(), 0, bytes);
    }

    LanguageModel::StepInput LanguageModel::decode_embedding(uint32_t token_id)
    {
        const bool offloaded = static_cast<bool>(assets_->offloaded_embeddings);
        auto& values         = get_buffer(offloaded ? "offload_decode_embeds" : "embeddings");
        auto* scales         = cfg_.pipeline_cfg.quantize_embeddings ?
                                   &get_buffer(offloaded ? "offload_decode_scales" : "embedding_scales") :
                                   nullptr;
        if (offloaded) { gather_embedding_rows({ &token_id, 1 }, values, scales); }
        return { &values, scales, offloaded ? 0 : token_id, 1 };
    }

    std::vector<Eigen::bfloat16> LanguageModel::read_embedding_row_bf16(uint32_t token_id)
    {
        if (token_id >= cfg_.lm_cfg.token_cfg.vocab_size)
        {
            throw std::out_of_range(fmt::format("Embedding token ID {} is outside the vocabulary", token_id));
        }
        const auto input  = decode_embedding(token_id);
        auto& embeddings  = *input.values;
        const auto& shape = embeddings.get_shape();
        if (shape.size() != 2 || input.row >= shape.front())
        {
            throw std::runtime_error("Invalid token embedding table");
        }
        const uint32_t hidden_size = static_cast<uint32_t>(shape.back());
        const size_t row_bytes     = embeddings.get_buf_len(std::vector<uint32_t> { 1, hidden_size });
        const auto* row_base       = reinterpret_cast<const uint8_t*>(embeddings.get_virtual_addr())
                               + static_cast<size_t>(input.row) * row_bytes;

        std::vector<Eigen::bfloat16> row(hidden_size);
        if (embeddings.get_dtype() == "bfloat16")
        {
            std::memcpy(row.data(), row_base, hidden_size * sizeof(Eigen::bfloat16));
            return row;
        }

        if (embeddings.get_dtype() != "int8")
        {
            throw std::runtime_error(fmt::format("Unsupported embedding dtype: {}", embeddings.get_dtype()));
        }

        auto& scales                 = *input.scales;
        const size_t scale_row_bytes = scales.get_buf_len(std::vector<uint32_t> { 1, 1 });
        const auto* scale_base       = reinterpret_cast<const uint8_t*>(scales.get_virtual_addr())
                                 + static_cast<size_t>(input.row) * scale_row_bytes;
        const auto scale      = *reinterpret_cast<const Eigen::bfloat16*>(scale_base);
        const float scale_f   = static_cast<float>(scale) / 127.0f;
        const auto* quantized = reinterpret_cast<const int8_t*>(row_base);
        for (uint32_t i = 0; i < hidden_size; ++i)
        {
            row[i] = Eigen::bfloat16(static_cast<float>(quantized[i]) * scale_f);
        }
        return row;
    }

    void LanguageModel::gather_embedding_rows(std::span<const uint32_t> ids,
                                              MlaBuffer& destination,
                                              MlaBuffer* scales,
                                              size_t row_begin)
    {
        const auto& shape = destination.get_shape();
        const auto dtype  = cfg_.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16";
        if (shape.size() != 2 || shape.back() != cfg_.lm_cfg.hidden_size || row_begin > shape.front()
            || ids.size() > shape.front() - row_begin || destination.get_dtype() != dtype
            || (cfg_.pipeline_cfg.quantize_embeddings != (scales != nullptr)))
        {
            throw std::runtime_error("Invalid embedding staging shape or dtype");
        }
        const size_t stride = destination.get_buf_len(std::vector<uint32_t> { 1, cfg_.lm_cfg.hidden_size });
        auto* dst           = static_cast<uint8_t*>(destination.get_virtual_addr()) + row_begin * stride;
        if (assets_->offloaded_embeddings) { assets_->offloaded_embeddings->normal->gather(ids, dst, stride); }
        else
        {
            const auto& source = get_buffer("embeddings");
            if (source.get_shape().size() != 2 || source.get_shape().back() != shape.back()
                || source.get_dtype() != destination.get_dtype()
                || source.get_buf_len(std::vector<uint32_t> { 1, cfg_.lm_cfg.hidden_size }) != stride)
            {
                throw std::runtime_error("Embedding staging source shape, dtype, or stride mismatch");
            }
            for (auto id : ids)
            {
                if (id >= source.get_shape().front())
                {
                    throw std::out_of_range("Embedding token ID exceeds vocabulary");
                }
            }
            const auto* src = static_cast<const uint8_t*>(source.get_virtual_addr());
            for (size_t i = 0; i < ids.size(); ++i) { std::memcpy(dst + i * stride, src + ids[i] * stride, stride); }
        }
        if (scales)
        {
            if (scales->get_shape().size() != 2 || scales->get_shape().back() != 1
                || row_begin > scales->get_shape().front() || ids.size() > scales->get_shape().front() - row_begin)
            {
                throw std::runtime_error("Invalid embedding scale staging shape");
            }
            auto& source              = get_buffer("embedding_scales");
            const size_t scale_stride = source.get_buf_len(std::vector<uint32_t> { 1, 1 });
            if (scales->get_buf_len(std::vector<uint32_t> { 1, 1 }) != scale_stride)
            {
                throw std::runtime_error("Invalid embedding scale stride");
            }
            for (size_t i = 0; i < ids.size(); ++i)
            {
                std::memcpy(static_cast<uint8_t*>(scales->get_virtual_addr()) + (row_begin + i) * scale_stride,
                            static_cast<const uint8_t*>(source.get_virtual_addr()) + ids[i] * scale_stride,
                            scale_stride);
            }
            if (!ids.empty()) { scales->flush_cache(row_begin * scale_stride, ids.size() * scale_stride); }
        }
        if (!ids.empty()) { destination.flush_cache(row_begin * stride, ids.size() * stride); }
    }

    void LanguageModel::stage_embedding_rows(LanguageModel& source_model,
                                             std::span<const uint32_t> token_ids,
                                             MlaBuffer& destination,
                                             MlaBuffer* destination_scales)
    {
        const bool fills_destination =
            (destination.get_shape().size() == 2 && token_ids.size() == destination.get_shape().front()
             && (destination_scales == nullptr
                 || (destination_scales->get_shape().size() == 2
                     && token_ids.size() == destination_scales->get_shape().front())));
        if (!fills_destination)
        {
            destination.clear(false);
            if (destination_scales) { destination_scales->clear(false); }
        }
        source_model.gather_embedding_rows(token_ids, destination, destination_scales);
        // Speculative batches can have fewer valid rows than their MLA shape.
        // Publish the cleared padding as well as the gathered rows.
        if (!fills_destination)
        {
            destination.flush_cache();
            if (destination_scales) { destination_scales->flush_cache(); }
        }
    }

} // namespace simaai::llima
