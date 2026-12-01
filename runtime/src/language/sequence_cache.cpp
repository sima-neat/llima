#include "language/language_model_state.hpp"
#include "mla/runtime_context.hpp"
#include <algorithm>
#include <cstring>
#include <utility>
#include <fmt/format.h>

namespace simaai::llima {

SequenceCache::SequenceCache(const CacheLayout& layout) {
    for (const auto& [name, spec] : layout.buffers)
        buffers.try_emplace(name, name, spec.shape, spec.dtype, true);
    for (const auto& checkpoint : layout.checkpoint_layouts)
        cached_states.emplace_back(checkpoint);
}

void SequenceCache::allocate() {
    if (allocated) return;
    try {
        for (auto& [name, buffer] : buffers) {
            buffer.allocate();
            buffer.clear();
        }
    } catch (...) {
        for (auto& [name, buffer] : buffers) buffer.free();
        throw;
    }
    allocated = true;
}

CacheSlots::Selection LanguageModel::_select_cache(
    const std::optional<std::string>& id, LanguageModel* draft
) {
    if (!_cache_ids)
        throw std::invalid_argument("A speculative draft cannot select its own cache");

    std::lock_guard execution_lock(RuntimeContext::instance().execution_mutex);
    const bool new_pair = draft && !_is_paired_with(*draft);
    auto mtp_layers = new_pair ? _validate_pair(*draft) : std::vector<uint8_t>{};
    const auto selection = _cache_ids->acquire(id);
    try {
        const auto index = selection.index;
        _prepare_cache_slot(index);
        if (draft)
            draft->_prepare_cache_slot(index);
        if (_active_cache != _cache_slots[index].get() || new_pair ||
            (draft && draft->_active_cache != draft->_cache_slots[index].get()))
            MLAModelWithBuffer::run_queue();

        if (new_pair)
            _commit_pair(*draft, std::move(mtp_layers));
        else if (!draft && _workspace->speculative_pair)
            invalidate_all_prompt_reuse();

        _bind_cache(index);
        if (draft) draft->_bind_cache(index);
    } catch (...) {
        if (selection.assigned_new_id) _cache_ids->remove(id);
        throw;
    }
    return selection;
}

void LanguageModel::_prepare_cache_slot(size_t index) {
    if (index >= _cache_slots.size())
        _cache_slots.resize(index + 1);
    auto& slot = _cache_slots[index];
    if (slot) {
        slot->allocate();
        return;
    }
    auto cache = std::make_unique<SequenceCache>(*_cache_layout);
    cache->allocate();
    slot = std::move(cache);
}

void LanguageModel::_bind_cache(size_t index) {
    auto* selected = _cache_slots.at(index).get();
    if (_active_cache == selected) return;
    for (const auto& [name, bindings] : _workspace->cache_bindings) {
        auto* buffer = &selected->buffers.at(name);
        for (auto** binding : bindings) *binding = buffer;
    }
    _active_cache = selected;
    _workspace->reset_speculative_scratch();
}

size_t LanguageModel::cache_count() const { return _cache_ids ? _cache_ids->count() : 0; }

size_t LanguageModel::cache_bytes_per_slot() const { return _cache_layout->bytes_per_slot; }

bool LanguageModel::_remove_cache(const std::optional<std::string>& id, LanguageModel* draft) {
    if (!_cache_ids) return false;
    const auto index = _cache_ids->remove(id);
    if (!index) return false;
    _reset_cache_slot(*index);
    if (draft && _is_paired_with(*draft))
        draft->_reset_cache_slot(*index);
    return true;
}

void LanguageModel::_reset_cache_slot(size_t index) {
    if (index >= _cache_slots.size()) return;
    auto* cache = _cache_slots[index].get();
    if (!cache) return;
    cache->reset();
    if (cache == _active_cache) _workspace->reset_speculative_scratch();
}

void LanguageModel::_invalidate_cache_slots(bool reset_slots) {
    _workspace->reset_speculative_scratch();
    _workspace->speculative_pair.reset();
    for (auto& cache : _cache_slots) {
        if (!cache) continue;
        if (reset_slots) cache->reset();
        else cache->invalidate_reuse();
    }
}

void LanguageModel::invalidate_all_prompt_reuse() {
    _invalidate_cache_slots(false);
}

void LanguageModel::clear_caches(LanguageModel* draft) {
    if (draft && _is_paired_with(*draft))
        draft->clear_caches();
    _invalidate_cache_slots(true);
    if (_cache_ids) _cache_ids->clear();
}

void SequenceCache::reset() {
    invalidate_reuse();
    image_identity.clear();
}

void SequenceCache::invalidate_reuse() {
    cached_token_ids.clear();
    cached_first_generated_token = 0;
    cached_eagle3_tree = {};
    cached_eagle3_prompt_len = 0;
    kv_cache_len = 0;
    state_checkpoint_positions.fill(0);
}

void LanguageModel::_init_cache_layout() {
    if (!_use_group_token_models)
        return;
    std::vector<uint8_t> conv_layers;
    std::vector<uint8_t> linear_layers;
    for (uint8_t layer = 0; layer < _cfg.lm_cfg.num_hidden_layers; ++layer) {
        if (_cfg.lm_cfg.layer_types[layer] == LayerType::Conv)
            conv_layers.push_back(layer);
        else if (_cfg.lm_cfg.layer_types[layer] == LayerType::LinearAttention)
            linear_layers.push_back(layer);
    }
    if (conv_layers.empty() && linear_layers.empty())
        return;

    // Each grouped boundary records the state tail before that block.
    const auto& offsets = _cfg.pipeline_cfg.input_token_group_offsets.value();
    for (const auto offset : offsets) {
        if (offset)
            _cache_layout->checkpoint_boundaries.push_back(offset);
    }
    if (!offsets.empty()) {
        const uint32_t after_last = offsets.back() + _cfg.pipeline_cfg.input_token_group_size;
        if (after_last < _cfg.pipeline_cfg.max_num_tokens)
            _cache_layout->checkpoint_boundaries.push_back(after_last);
    }

    const auto add_state = [&](std::string prefix, uint16_t tail_len, uint32_t num_elems,
                               std::vector<uint8_t> layers, bool single_output = false) {
        const size_t element_size = sizeof(Eigen::bfloat16);
        _cache_layout->checkpoint_layouts.push_back(CheckpointLayout{
            std::move(layers), std::move(prefix), tail_len, num_elems, element_size,
            static_cast<size_t>(tail_len) * num_elems * element_size, single_output});
    };
    if (!conv_layers.empty()) {
        add_state("conv_cache_history_l", std::max<uint16_t>(1, _cfg.lm_cfg.conv_L_cache - 1),
                  _cfg.lm_cfg.hidden_size, std::move(conv_layers));
    }
    if (!linear_layers.empty()) {
        const auto& cfg = _linear_attn_cfg();
        add_state("linear_conv_cache_history_l", static_cast<uint16_t>(cfg.conv_kernel_dim - 1),
                  cfg.get_conv_dim(), linear_layers);
        add_state("linear_delta_state_history_l", 1, cfg.get_recurrent_state_size(),
                  std::move(linear_layers), true);
    }
}

void LanguageModel::_init_state_checkpoint_capture(
    size_t input_token_count, uint16_t stable_prefix_token_count
) {
    if (_active_cache->cached_states.empty())
        return;
    _workspace->checkpoints.enabled = true;
    _workspace->checkpoints.rolling_slot = 0;
    _workspace->checkpoints.writable_slots = 0;
    const auto system_boundary = std::upper_bound(
        _cache_layout->checkpoint_boundaries.begin(), _cache_layout->checkpoint_boundaries.end(),
        std::min<size_t>(stable_prefix_token_count, input_token_count)
    );
    _workspace->checkpoints.system_position = system_boundary == _cache_layout->checkpoint_boundaries.begin()
        ? 0 : *std::prev(system_boundary);
    if (_workspace->checkpoints.system_position && _active_cache->state_checkpoint_positions[0] != _workspace->checkpoints.system_position)
        _active_cache->state_checkpoint_positions[0] = 0;
}


// Restore the latest checkpoint, or clear state when checkpoints are unavailable.
uint16_t LanguageModel::_prepare_state_checkpoints_for_prefill(uint16_t num_cached_tokens) {
    if (_active_cache->cached_states.empty()) {
        bool cleared_state = false;
        for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
            if (_cfg.lm_cfg.layer_types[layer_idx] == LayerType::Conv) {
                get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)).clear();
                cleared_state = true;
            } else if (_cfg.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention) {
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
    const auto& offsets = _cfg.pipeline_cfg.input_token_group_offsets.value();
    const uint16_t clamp_token_count =
        static_cast<uint16_t>(offsets.back() + _cfg.pipeline_cfg.input_token_group_size);
    if (num_cached_tokens > clamp_token_count) {
        num_cached_tokens = clamp_token_count;
    }

    // Invalidate checkpoints from the old conversation branch and select the newest match.
    size_t checkpoint_slot = 0;
    for (size_t i = 0; i < _active_cache->state_checkpoint_positions.size(); ++i) {
        if (_active_cache->state_checkpoint_positions[i] > num_cached_tokens)
            _active_cache->state_checkpoint_positions[i] = 0;
        if (_active_cache->state_checkpoint_positions[i] > _active_cache->state_checkpoint_positions[checkpoint_slot])
            checkpoint_slot = i;
    }
    if (!_active_cache->state_checkpoint_positions[checkpoint_slot]) {
        for (const auto& state: _active_cache->cached_states) {
            for (const auto& layer_idx: state.layout.layer_indices) {
                get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx)).clear();
            }
        }
        return 0;
    }
    const auto restored_token_count = _active_cache->state_checkpoint_positions[checkpoint_slot];
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;
    for (auto& state: _active_cache->cached_states) {
        const uint32_t restore_row_offset = state.layout.prefill_single_output ? 0 : tail_begin;
        const size_t dst_offset = static_cast<size_t>(
            restore_row_offset * state.layout.num_elems * state.layout.elem_size
        );
        for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layout.layer_indices[layer_slot];
            auto& checkpoints = state.checkpoints[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
            buf.upload_raw(
                checkpoints[checkpoint_slot].data(),
                dst_offset,
                state.layout.tail_bytes
            );
        }
    }
    return restored_token_count;
}


std::optional<size_t> LanguageModel::_select_state_checkpoint_slot(
    uint16_t token_count, bool is_prefill
) {
    if (token_count < _workspace->checkpoints.system_position)
        return std::nullopt;

    size_t checkpoint_slot = 0;
    if (token_count != _workspace->checkpoints.system_position) {
        if (!_workspace->checkpoints.writable_slots) {
            const size_t first_slot = _workspace->checkpoints.system_position ? 1 : 0;
            _workspace->checkpoints.rolling_slot = first_slot;
            for (size_t i = first_slot; i < _active_cache->state_checkpoint_positions.size(); ++i) {
                if (!_active_cache->state_checkpoint_positions[i])
                    _workspace->checkpoints.writable_slots |= 1u << i;
                if (_active_cache->state_checkpoint_positions[i] < _active_cache->state_checkpoint_positions[_workspace->checkpoints.rolling_slot])
                    _workspace->checkpoints.rolling_slot = i;
            }
            _workspace->checkpoints.writable_slots |= 1u << _workspace->checkpoints.rolling_slot;
        }
        // Prefill keeps the latest boundaries in spare slots; decode advances only the newest one.
        if (is_prefill) {
            for (size_t i = 0; i < _active_cache->state_checkpoint_positions.size(); ++i) {
                if ((_workspace->checkpoints.writable_slots & (1u << i))
                    && _active_cache->state_checkpoint_positions[i] < _active_cache->state_checkpoint_positions[_workspace->checkpoints.rolling_slot])
                    _workspace->checkpoints.rolling_slot = i;
            }
        }
        checkpoint_slot = _workspace->checkpoints.rolling_slot;
    }
    return checkpoint_slot;
}


void LanguageModel::_save_state_checkpoint(
    uint16_t token_count, uint16_t num_tokens, uint16_t valid_tokens, bool is_prefill
) {
    const auto checkpoint_slot = _select_state_checkpoint_slot(token_count, is_prefill);
    if (!checkpoint_slot.has_value())
        return;

    // Save the L-1 tail of each stateful layer's MLA buffer
    // so a future prefill can resume from this boundary without replay.
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;

    for (auto& state: _active_cache->cached_states) {
        const uint32_t tail_row_offset = state.layout.prefill_single_output
            ? 0
            : (
                num_tokens > 1
                    ? static_cast<uint32_t>(valid_tokens - 1)
                    : tail_begin
            );
        const size_t src_offset_bytes = tail_row_offset * state.layout.num_elems * state.layout.elem_size;
        for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layout.layer_indices[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
            buf.invalidate_cache(src_offset_bytes, state.layout.tail_bytes);
            auto* ptr = static_cast<const uint8_t*>(buf.get_virtual_addr());
            auto& snapshot = state.checkpoints[layer_slot][*checkpoint_slot];
            snapshot.assign(ptr + src_offset_bytes, ptr + src_offset_bytes + state.layout.tail_bytes);
        }
    }
    _active_cache->state_checkpoint_positions[*checkpoint_slot] = token_count;
}


void LanguageModel::_move_state_tail_for_decode(uint16_t valid_tokens) {
    // After a partial last group, move the valid tail to the end of the conv buffer,
    //  where the decode MLAModel expects it.
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;
    for (auto& state: _active_cache->cached_states) {
        if (state.layout.prefill_single_output)
            continue;
        const size_t src_offset_bytes = (valid_tokens - 1) * state.layout.num_elems * state.layout.elem_size;
        const size_t dst_offset_bytes = tail_begin * state.layout.num_elems * state.layout.elem_size;
        for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layout.layer_indices[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.layout.buffer_name_prefix, layer_idx));
            const size_t access_begin = std::min(src_offset_bytes, dst_offset_bytes);
            const size_t access_end = std::max(
                src_offset_bytes + state.layout.tail_bytes,
                dst_offset_bytes + state.layout.tail_bytes
            );
            buf.invalidate_cache(access_begin, access_end - access_begin);
            auto* ptr = static_cast<uint8_t*>(buf.get_virtual_addr());
            std::memmove(
                ptr + dst_offset_bytes,
                ptr + src_offset_bytes,
                state.layout.tail_bytes
            );
            buf.flush_cache(dst_offset_bytes, state.layout.tail_bytes);
        }
    }
}


} // namespace simaai::llima
