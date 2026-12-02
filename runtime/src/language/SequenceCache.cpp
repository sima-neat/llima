#include "language/LanguageModelState.hpp"
#include "mla/RuntimeContext.hpp"
#include <algorithm>
#include <cstring>
#include <fmt/format.h>
#include <utility>

namespace simaai::llima
{

    SequenceCache::SequenceCache(const CacheLayout& layout)
    {
        for (const auto& [name, spec] : layout.buffers)
        {
            buffers.try_emplace(name, name, spec.shape, spec.dtype, true);
        }
        for (const auto& checkpoint : layout.checkpoint_layouts)
        {
            cached_states.emplace_back(checkpoint);
        }
    }

    void SequenceCache::allocate()
    {
        if (allocated)
        {
            return;
        }
        try
        {
            for (auto& [name, buffer] : buffers)
            {
                buffer.allocate();
                buffer.clear();
            }
        }
        catch (...)
        {
            for (auto& [name, buffer] : buffers)
            {
                buffer.free();
            }
            throw;
        }
        allocated = true;
    }

    CacheSlots::Selection LanguageModel::select_cache(
        const std::optional<std::string>& id,
        LanguageModel*                    draft)
    {
        if (!cache_ids_)
        {
            throw std::invalid_argument("A speculative draft cannot select its own cache");
        }

        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        const bool      new_pair   = draft && !is_paired_with(*draft);
        auto            mtp_layers = new_pair ? validate_pair(*draft) : std::vector<uint8_t> {};
        const auto      selection  = cache_ids_->acquire(id);
        try
        {
            const auto index = selection.index;
            prepare_cache_slot(index);
            if (draft)
            {
                draft->prepare_cache_slot(index);
            }
            if (active_cache_ != cache_slots_[index].get() || new_pair || (draft && draft->active_cache_ != draft->cache_slots_[index].get()))
            {
                MlaModelWithBuffer::run_queue();
            }

            if (new_pair)
            {
                commit_pair(*draft, std::move(mtp_layers));
            }
            else if (!draft && workspace_->speculative_pair)
            {
                invalidate_all_prompt_reuse();
            }

            bind_cache(index);
            if (draft)
            {
                draft->bind_cache(index);
            }
        }
        catch (...)
        {
            if (selection.assigned_new_id)
            {
                cache_ids_->remove(id);
            }
            throw;
        }
        return selection;
    }

    void LanguageModel::prepare_cache_slot(size_t index)
    {
        if (index >= cache_slots_.size())
        {
            cache_slots_.resize(index + 1);
        }
        auto& slot = cache_slots_[index];
        if (slot)
        {
            slot->allocate();
            return;
        }
        auto cache = std::make_unique<SequenceCache>(*cache_layout_);
        cache->allocate();
        slot = std::move(cache);
    }

    void LanguageModel::bind_cache(size_t index)
    {
        auto* selected = cache_slots_.at(index).get();
        if (active_cache_ == selected)
        {
            return;
        }
        for (const auto& [name, bindings] : workspace_->cache_bindings)
        {
            auto* buffer = &selected->buffers.at(name);
            for (auto** binding : bindings)
            {
                *binding = buffer;
            }
        }
        active_cache_ = selected;
        workspace_->reset_speculative_scratch();
    }

    size_t LanguageModel::get_cache_count() const
    {
        return cache_ids_ ? cache_ids_->count() : 0;
    }

    size_t LanguageModel::get_cache_bytes_per_slot() const
    {
        return cache_layout_->bytes_per_slot;
    }

    bool LanguageModel::remove_cache(const std::optional<std::string>& id, LanguageModel* draft)
    {
        if (!cache_ids_)
        {
            return false;
        }
        const auto index = cache_ids_->remove(id);
        if (!index)
        {
            return false;
        }
        reset_cache_slot(*index);
        if (draft && is_paired_with(*draft))
        {
            draft->reset_cache_slot(*index);
        }
        return true;
    }

    void LanguageModel::reset_cache_slot(size_t index)
    {
        if (index >= cache_slots_.size())
        {
            return;
        }
        auto* cache = cache_slots_[index].get();
        if (!cache)
        {
            return;
        }
        cache->reset();
        if (cache == active_cache_)
        {
            workspace_->reset_speculative_scratch();
        }
    }

    void LanguageModel::invalidate_cache_slots(bool reset_slots)
    {
        workspace_->reset_speculative_scratch();
        workspace_->speculative_pair.reset();
        for (auto& cache : cache_slots_)
        {
            if (!cache)
            {
                continue;
            }
            if (reset_slots)
            {
                cache->reset();
            }
            else
            {
                cache->invalidate_reuse();
            }
        }
    }

    void LanguageModel::invalidate_all_prompt_reuse()
    {
        invalidate_cache_slots(false);
    }

    void LanguageModel::clear_caches(LanguageModel* draft)
    {
        if (draft && is_paired_with(*draft))
        {
            draft->clear_caches();
        }
        invalidate_cache_slots(true);
        if (cache_ids_)
        {
            cache_ids_->clear();
        }
    }

    void SequenceCache::reset()
    {
        invalidate_reuse();
        image_identity.clear();
    }

    void SequenceCache::invalidate_reuse()
    {
        cached_token_ids.clear();
        cached_first_generated_token = 0;
        cached_eagle3_tree           = {};
        cached_eagle3_prompt_len     = 0;
        kv_cache_len                 = 0;
        state_checkpoint_positions.fill(0);
    }

    void LanguageModel::init_cache_layout()
    {
        if (!use_group_token_models_)
        {
            return;
        }
        std::vector<uint8_t> conv_layers;
        std::vector<uint8_t> linear_layers;
        for (uint8_t layer = 0; layer < cfg_.lm_cfg.num_hidden_layers; ++layer)
        {
            if (cfg_.lm_cfg.layer_types[layer] == LayerType::Conv)
            {
                conv_layers.push_back(layer);
            }
            else if (cfg_.lm_cfg.layer_types[layer] == LayerType::LinearAttention)
            {
                linear_layers.push_back(layer);
            }
        }
        if (conv_layers.empty() && linear_layers.empty())
        {
            return;
        }

        // Each grouped boundary records the state tail before that block.
        const auto& offsets = cfg_.pipeline_cfg.input_token_group_offsets.value();
        for (const auto offset : offsets)
        {
            if (offset)
            {
                cache_layout_->checkpoint_boundaries.push_back(offset);
            }
        }
        if (!offsets.empty())
        {
            const uint32_t after_last = offsets.back() + cfg_.pipeline_cfg.input_token_group_size;
            if (after_last < cfg_.pipeline_cfg.max_num_tokens)
            {
                cache_layout_->checkpoint_boundaries.push_back(after_last);
            }
        }

        const auto add_state = [&](std::string prefix, uint16_t tail_len, uint32_t num_elems, std::vector<uint8_t> layers, bool single_output = false) {
            const size_t element_size = sizeof(Eigen::bfloat16);
            cache_layout_->checkpoint_layouts.push_back(CheckpointLayout {
                std::move(layers),
                std::move(prefix),
                tail_len,
                num_elems,
                element_size,
                static_cast<size_t>(tail_len) * num_elems * element_size,
                single_output });
        };
        if (!conv_layers.empty())
        {
            add_state("conv_cache_history_l", std::max<uint16_t>(1, cfg_.lm_cfg.conv_L_cache - 1), cfg_.lm_cfg.hidden_size, std::move(conv_layers));
        }
        if (!linear_layers.empty())
        {
            const auto& cfg = get_linear_attn_cfg();
            add_state("linear_conv_cache_history_l", static_cast<uint16_t>(cfg.conv_kernel_dim - 1), cfg.get_conv_dim(), linear_layers);
            add_state("linear_delta_state_history_l", 1, cfg.get_recurrent_state_size(), std::move(linear_layers), true);
        }
    }

    void LanguageModel::init_state_checkpoint_capture(
        size_t   input_token_count,
        uint16_t stable_prefix_token_count)
    {
        if (active_cache_->cached_states.empty())
        {
            return;
        }
        workspace_->checkpoints.enabled        = true;
        workspace_->checkpoints.rolling_slot   = 0;
        workspace_->checkpoints.writable_slots = 0;
        const auto system_boundary             = std::upper_bound(
            cache_layout_->checkpoint_boundaries.begin(),
            cache_layout_->checkpoint_boundaries.end(),
            std::min<size_t>(stable_prefix_token_count, input_token_count));
        workspace_->checkpoints.system_position = system_boundary == cache_layout_->checkpoint_boundaries.begin() ? 0 : *std::prev(system_boundary);
        if (workspace_->checkpoints.system_position && active_cache_->state_checkpoint_positions[0] != workspace_->checkpoints.system_position)
        {
            active_cache_->state_checkpoint_positions[0] = 0;
        }
    }


    // Restore the latest checkpoint, or clear state when checkpoints are unavailable.
    uint16_t LanguageModel::prepare_state_checkpoints_for_prefill(uint16_t num_cached_tokens)
    {
        if (active_cache_->cached_states.empty())
        {
            bool cleared_state = false;
            for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
            {
                if (cfg_.lm_cfg.layer_types[layer_idx] == LayerType::Conv)
                {
                    get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)).clear();
                    cleared_state = true;
                }
                else if (cfg_.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
                {
                    get_buffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)).clear();
                    get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).clear();
                    get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)).clear();
                    cleared_state = true;
                }
            }
            return cleared_state ? 0 : num_cached_tokens;
        }

        // Manual clamp semantics: if cache reuse asks past the last grouped block,
        // clamp to last_offset + group_size before selecting a checkpoint boundary.
        const auto&    offsets = cfg_.pipeline_cfg.input_token_group_offsets.value();
        const uint16_t clamp_token_count =
            static_cast<uint16_t>(offsets.back() + cfg_.pipeline_cfg.input_token_group_size);
        if (num_cached_tokens > clamp_token_count)
        {
            num_cached_tokens = clamp_token_count;
        }

        // Invalidate checkpoints from the old conversation branch and select the newest match.
        size_t checkpoint_slot = 0;
        for (size_t i = 0; i < active_cache_->state_checkpoint_positions.size(); ++i)
        {
            if (active_cache_->state_checkpoint_positions[i] > num_cached_tokens)
            {
                active_cache_->state_checkpoint_positions[i] = 0;
            }
            if (active_cache_->state_checkpoint_positions[i] > active_cache_->state_checkpoint_positions[checkpoint_slot])
            {
                checkpoint_slot = i;
            }
        }
        if (!active_cache_->state_checkpoint_positions[checkpoint_slot])
        {
            for (const auto& state : active_cache_->cached_states)
            {
                for (const auto& layer_idx : state.layout.layer_indices)
                {
                    get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx)).clear();
                }
            }
            return 0;
        }
        const auto     restored_token_count = active_cache_->state_checkpoint_positions[checkpoint_slot];
        const uint32_t tail_begin           = cfg_.pipeline_cfg.input_token_group_size - 1;
        for (auto& state : active_cache_->cached_states)
        {
            const uint32_t restore_row_offset = state.layout.prefill_single_output ? 0 : tail_begin;
            const size_t   dst_offset         = static_cast<size_t>(
                restore_row_offset * state.layout.num_elems * state.layout.elem_size);
            for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot)
            {
                auto  layer_idx   = state.layout.layer_indices[layer_slot];
                auto& checkpoints = state.checkpoints[layer_slot];
                auto& buf         = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
                buf.upload_raw(
                    checkpoints[checkpoint_slot].data(),
                    dst_offset,
                    state.layout.tail_bytes);
            }
        }
        return restored_token_count;
    }


    std::optional<size_t> LanguageModel::select_state_checkpoint_slot(
        uint16_t token_count,
        bool     is_prefill)
    {
        if (token_count < workspace_->checkpoints.system_position)
        {
            return std::nullopt;
        }

        size_t checkpoint_slot = 0;
        if (token_count != workspace_->checkpoints.system_position)
        {
            if (!workspace_->checkpoints.writable_slots)
            {
                const size_t first_slot              = workspace_->checkpoints.system_position ? 1 : 0;
                workspace_->checkpoints.rolling_slot = first_slot;
                for (size_t i = first_slot; i < active_cache_->state_checkpoint_positions.size(); ++i)
                {
                    if (!active_cache_->state_checkpoint_positions[i])
                    {
                        workspace_->checkpoints.writable_slots |= 1u << i;
                    }
                    if (active_cache_->state_checkpoint_positions[i] < active_cache_->state_checkpoint_positions[workspace_->checkpoints.rolling_slot])
                    {
                        workspace_->checkpoints.rolling_slot = i;
                    }
                }
                workspace_->checkpoints.writable_slots |= 1u << workspace_->checkpoints.rolling_slot;
            }
            // Prefill keeps the latest boundaries in spare slots; decode advances only the newest one.
            if (is_prefill)
            {
                for (size_t i = 0; i < active_cache_->state_checkpoint_positions.size(); ++i)
                {
                    if ((workspace_->checkpoints.writable_slots & (1u << i))
                        && active_cache_->state_checkpoint_positions[i] < active_cache_->state_checkpoint_positions[workspace_->checkpoints.rolling_slot])
                    {
                        workspace_->checkpoints.rolling_slot = i;
                    }
                }
            }
            checkpoint_slot = workspace_->checkpoints.rolling_slot;
        }
        return checkpoint_slot;
    }


    void LanguageModel::save_state_checkpoint(
        uint16_t token_count,
        uint16_t num_tokens,
        uint16_t valid_tokens,
        bool     is_prefill)
    {
        const auto checkpoint_slot = select_state_checkpoint_slot(token_count, is_prefill);
        if (!checkpoint_slot.has_value())
        {
            return;
        }

        // Save the L-1 tail of each stateful layer's MLA buffer
        // so a future prefill can resume from this boundary without replay.
        const uint32_t tail_begin = cfg_.pipeline_cfg.input_token_group_size - 1;

        for (auto& state : active_cache_->cached_states)
        {
            const uint32_t tail_row_offset  = state.layout.prefill_single_output ? 0 : (num_tokens > 1 ? static_cast<uint32_t>(valid_tokens - 1) : tail_begin);
            const size_t   src_offset_bytes = tail_row_offset * state.layout.num_elems * state.layout.elem_size;
            for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot)
            {
                auto  layer_idx = state.layout.layer_indices[layer_slot];
                auto& buf       = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
                buf.invalidate_cache(src_offset_bytes, state.layout.tail_bytes);
                auto* ptr      = static_cast<const uint8_t*>(buf.get_virtual_addr());
                auto& snapshot = state.checkpoints[layer_slot][*checkpoint_slot];
                snapshot.assign(ptr + src_offset_bytes, ptr + src_offset_bytes + state.layout.tail_bytes);
            }
        }
        active_cache_->state_checkpoint_positions[*checkpoint_slot] = token_count;
    }


    void LanguageModel::move_state_tail_for_decode(uint16_t valid_tokens)
    {
        // After a partial last group, move the valid tail to the end of the conv buffer,
        //  where the decode MLAModel expects it.
        const uint32_t tail_begin = cfg_.pipeline_cfg.input_token_group_size - 1;
        for (auto& state : active_cache_->cached_states)
        {
            if (state.layout.prefill_single_output)
            {
                continue;
            }
            const size_t src_offset_bytes = (valid_tokens - 1) * state.layout.num_elems * state.layout.elem_size;
            const size_t dst_offset_bytes = tail_begin * state.layout.num_elems * state.layout.elem_size;
            for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot)
            {
                auto         layer_idx    = state.layout.layer_indices[layer_slot];
                auto&        buf          = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
                const size_t access_begin = std::min(src_offset_bytes, dst_offset_bytes);
                const size_t access_end   = std::max(
                    src_offset_bytes + state.layout.tail_bytes,
                    dst_offset_bytes + state.layout.tail_bytes);
                buf.invalidate_cache(access_begin, access_end - access_begin);
                auto* ptr = static_cast<uint8_t*>(buf.get_virtual_addr());
                std::memmove(
                    ptr + dst_offset_bytes,
                    ptr + src_offset_bytes,
                    state.layout.tail_bytes);
                buf.flush_cache(dst_offset_bytes, state.layout.tail_bytes);
            }
        }
    }


} // namespace simaai::llima
