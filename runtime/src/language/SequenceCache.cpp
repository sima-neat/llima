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
        for (const auto& [name, spec] : layout.Buffers)
        {
            Buffers.try_emplace(name, name, spec.Shape, spec.Dtype, true);
        }
        for (const auto& checkpoint : layout.CheckpointLayouts)
        {
            CachedStates.emplace_back(checkpoint);
        }
    }

    void SequenceCache::Allocate()
    {
        if (Allocated)
        {
            return;
        }
        try
        {
            for (auto& [name, buffer] : Buffers)
            {
                buffer.Allocate();
                buffer.Clear();
            }
        }
        catch (...)
        {
            for (auto& [name, buffer] : Buffers)
            {
                buffer.Free();
            }
            throw;
        }
        Allocated = true;
    }

    CacheSlots::Selection LanguageModel::SelectCache(
        const std::optional<std::string>& id,
        LanguageModel*                    draft)
    {
        if (!m_CacheIds)
        {
            throw std::invalid_argument("A speculative draft cannot select its own cache");
        }

        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        const bool      new_pair   = draft && !IsPairedWith(*draft);
        auto            mtp_layers = new_pair ? ValidatePair(*draft) : std::vector<uint8_t> {};
        const auto      selection  = m_CacheIds->Acquire(id);
        try
        {
            const auto index = selection.Index;
            PrepareCacheSlot(index);
            if (draft)
            {
                draft->PrepareCacheSlot(index);
            }
            if (m_ActiveCache != m_CacheSlots[index].get() || new_pair || (draft && draft->m_ActiveCache != draft->m_CacheSlots[index].get()))
            {
                MlaModelWithBuffer::RunQueue();
            }

            if (new_pair)
            {
                CommitPair(*draft, std::move(mtp_layers));
            }
            else if (!draft && m_Workspace->SpeculativePair)
            {
                InvalidateAllPromptReuse();
            }

            BindCache(index);
            if (draft)
            {
                draft->BindCache(index);
            }
        }
        catch (...)
        {
            if (selection.AssignedNewId)
            {
                m_CacheIds->Remove(id);
            }
            throw;
        }
        return selection;
    }

    void LanguageModel::PrepareCacheSlot(size_t index)
    {
        if (index >= m_CacheSlots.size())
        {
            m_CacheSlots.resize(index + 1);
        }
        auto& slot = m_CacheSlots[index];
        if (slot)
        {
            slot->Allocate();
            return;
        }
        auto cache = std::make_unique<SequenceCache>(*m_CacheLayout);
        cache->Allocate();
        slot = std::move(cache);
    }

    void LanguageModel::BindCache(size_t index)
    {
        auto* selected = m_CacheSlots.at(index).get();
        if (m_ActiveCache == selected)
        {
            return;
        }
        for (const auto& [name, bindings] : m_Workspace->CacheBindings)
        {
            auto* buffer = &selected->Buffers.at(name);
            for (auto** binding : bindings)
            {
                *binding = buffer;
            }
        }
        m_ActiveCache = selected;
        m_Workspace->ResetSpeculativeScratch();
    }

    size_t LanguageModel::GetCacheCount() const
    {
        return m_CacheIds ? m_CacheIds->Count() : 0;
    }

    size_t LanguageModel::GetCacheBytesPerSlot() const
    {
        return m_CacheLayout->BytesPerSlot;
    }

    bool LanguageModel::RemoveCache(const std::optional<std::string>& id, LanguageModel* draft)
    {
        if (!m_CacheIds)
        {
            return false;
        }
        const auto index = m_CacheIds->Remove(id);
        if (!index)
        {
            return false;
        }
        ResetCacheSlot(*index);
        if (draft && IsPairedWith(*draft))
        {
            draft->ResetCacheSlot(*index);
        }
        return true;
    }

    void LanguageModel::ResetCacheSlot(size_t index)
    {
        if (index >= m_CacheSlots.size())
        {
            return;
        }
        auto* cache = m_CacheSlots[index].get();
        if (!cache)
        {
            return;
        }
        cache->Reset();
        if (cache == m_ActiveCache)
        {
            m_Workspace->ResetSpeculativeScratch();
        }
    }

    void LanguageModel::InvalidateCacheSlots(bool reset_slots)
    {
        m_Workspace->ResetSpeculativeScratch();
        m_Workspace->SpeculativePair.reset();
        for (auto& cache : m_CacheSlots)
        {
            if (!cache)
            {
                continue;
            }
            if (reset_slots)
            {
                cache->Reset();
            }
            else
            {
                cache->InvalidateReuse();
            }
        }
    }

    void LanguageModel::InvalidateAllPromptReuse()
    {
        InvalidateCacheSlots(false);
    }

    void LanguageModel::ClearCaches(LanguageModel* draft)
    {
        if (draft && IsPairedWith(*draft))
        {
            draft->ClearCaches();
        }
        InvalidateCacheSlots(true);
        if (m_CacheIds)
        {
            m_CacheIds->Clear();
        }
    }

    void SequenceCache::Reset()
    {
        InvalidateReuse();
        ImageIdentity.clear();
    }

    void SequenceCache::InvalidateReuse()
    {
        CachedTokenIds.clear();
        CachedFirstGeneratedToken = 0;
        CachedEagle3Tree          = {};
        CachedEagle3PromptLen     = 0;
        KvCacheLen                = 0;
        StateCheckpointPositions.fill(0);
    }

    void LanguageModel::InitCacheLayout()
    {
        if (!m_UseGroupTokenModels)
        {
            return;
        }
        std::vector<uint8_t> conv_layers;
        std::vector<uint8_t> linear_layers;
        for (uint8_t layer = 0; layer < m_Cfg.lm_cfg.num_hidden_layers; ++layer)
        {
            if (m_Cfg.lm_cfg.layer_types[layer] == LayerType::Conv)
            {
                conv_layers.push_back(layer);
            }
            else if (m_Cfg.lm_cfg.layer_types[layer] == LayerType::LinearAttention)
            {
                linear_layers.push_back(layer);
            }
        }
        if (conv_layers.empty() && linear_layers.empty())
        {
            return;
        }

        // Each grouped boundary records the state tail before that block.
        const auto& offsets = m_Cfg.pipeline_cfg.input_token_group_offsets.value();
        for (const auto offset : offsets)
        {
            if (offset)
            {
                m_CacheLayout->CheckpointBoundaries.push_back(offset);
            }
        }
        if (!offsets.empty())
        {
            const uint32_t after_last = offsets.back() + m_Cfg.pipeline_cfg.input_token_group_size;
            if (after_last < m_Cfg.pipeline_cfg.max_num_tokens)
            {
                m_CacheLayout->CheckpointBoundaries.push_back(after_last);
            }
        }

        const auto add_state = [&](std::string prefix, uint16_t tail_len, uint32_t num_elems, std::vector<uint8_t> layers, bool single_output = false) {
            const size_t element_size = sizeof(Eigen::bfloat16);
            m_CacheLayout->CheckpointLayouts.push_back(CheckpointLayout {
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
            add_state("conv_cache_history_l", std::max<uint16_t>(1, m_Cfg.lm_cfg.conv_L_cache - 1), m_Cfg.lm_cfg.hidden_size, std::move(conv_layers));
        }
        if (!linear_layers.empty())
        {
            const auto& cfg = GetLinearAttnCfg();
            add_state("linear_conv_cache_history_l", static_cast<uint16_t>(cfg.conv_kernel_dim - 1), cfg.GetConvDim(), linear_layers);
            add_state("linear_delta_state_history_l", 1, cfg.GetRecurrentStateSize(), std::move(linear_layers), true);
        }
    }

    void LanguageModel::InitStateCheckpointCapture(
        size_t   input_token_count,
        uint16_t stable_prefix_token_count)
    {
        if (m_ActiveCache->CachedStates.empty())
        {
            return;
        }
        m_Workspace->Checkpoints.Enabled       = true;
        m_Workspace->Checkpoints.RollingSlot   = 0;
        m_Workspace->Checkpoints.WritableSlots = 0;
        const auto system_boundary             = std::upper_bound(
            m_CacheLayout->CheckpointBoundaries.begin(),
            m_CacheLayout->CheckpointBoundaries.end(),
            std::min<size_t>(stable_prefix_token_count, input_token_count));
        m_Workspace->Checkpoints.SystemPosition = system_boundary == m_CacheLayout->CheckpointBoundaries.begin() ? 0 : *std::prev(system_boundary);
        if (m_Workspace->Checkpoints.SystemPosition && m_ActiveCache->StateCheckpointPositions[0] != m_Workspace->Checkpoints.SystemPosition)
        {
            m_ActiveCache->StateCheckpointPositions[0] = 0;
        }
    }


    // Restore the latest checkpoint, or clear state when checkpoints are unavailable.
    uint16_t LanguageModel::PrepareStateCheckpointsForPrefill(uint16_t num_cached_tokens)
    {
        if (m_ActiveCache->CachedStates.empty())
        {
            bool cleared_state = false;
            for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers; ++layer_idx)
            {
                if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::Conv)
                {
                    GetBuffer(fmt::format("conv_cache_history_l{}", layer_idx)).Clear();
                    cleared_state = true;
                }
                else if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
                {
                    GetBuffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)).Clear();
                    GetBuffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).Clear();
                    GetBuffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)).Clear();
                    cleared_state = true;
                }
            }
            return cleared_state ? 0 : num_cached_tokens;
        }

        // Manual clamp semantics: if cache reuse asks past the last grouped block,
        // clamp to last_offset + group_size before selecting a checkpoint boundary.
        const auto&    offsets = m_Cfg.pipeline_cfg.input_token_group_offsets.value();
        const uint16_t clamp_token_count =
            static_cast<uint16_t>(offsets.back() + m_Cfg.pipeline_cfg.input_token_group_size);
        if (num_cached_tokens > clamp_token_count)
        {
            num_cached_tokens = clamp_token_count;
        }

        // Invalidate checkpoints from the old conversation branch and select the newest match.
        size_t checkpoint_slot = 0;
        for (size_t i = 0; i < m_ActiveCache->StateCheckpointPositions.size(); ++i)
        {
            if (m_ActiveCache->StateCheckpointPositions[i] > num_cached_tokens)
            {
                m_ActiveCache->StateCheckpointPositions[i] = 0;
            }
            if (m_ActiveCache->StateCheckpointPositions[i] > m_ActiveCache->StateCheckpointPositions[checkpoint_slot])
            {
                checkpoint_slot = i;
            }
        }
        if (!m_ActiveCache->StateCheckpointPositions[checkpoint_slot])
        {
            for (const auto& state : m_ActiveCache->CachedStates)
            {
                for (const auto& layer_idx : state.Layout.LayerIndices)
                {
                    GetBuffer(fmt::format("{}{}", state.Layout.BufferNamePrefix, layer_idx)).Clear();
                }
            }
            return 0;
        }
        const auto     restored_token_count = m_ActiveCache->StateCheckpointPositions[checkpoint_slot];
        const uint32_t tail_begin           = m_Cfg.pipeline_cfg.input_token_group_size - 1;
        for (auto& state : m_ActiveCache->CachedStates)
        {
            const uint32_t restore_row_offset = state.Layout.PrefillSingleOutput ? 0 : tail_begin;
            const size_t   dst_offset         = static_cast<size_t>(
                restore_row_offset * state.Layout.NumElems * state.Layout.ElemSize);
            for (size_t layer_slot = 0; layer_slot < state.Layout.LayerIndices.size(); ++layer_slot)
            {
                auto  layer_idx   = state.Layout.LayerIndices[layer_slot];
                auto& checkpoints = state.Checkpoints[layer_slot];
                auto& buf         = GetBuffer(fmt::format("{}{}", state.Layout.BufferNamePrefix, layer_idx));
                buf.UploadRaw(
                    checkpoints[checkpoint_slot].data(),
                    dst_offset,
                    state.Layout.TailBytes);
            }
        }
        return restored_token_count;
    }


    std::optional<size_t> LanguageModel::SelectStateCheckpointSlot(
        uint16_t token_count,
        bool     is_prefill)
    {
        if (token_count < m_Workspace->Checkpoints.SystemPosition)
        {
            return std::nullopt;
        }

        size_t checkpoint_slot = 0;
        if (token_count != m_Workspace->Checkpoints.SystemPosition)
        {
            if (!m_Workspace->Checkpoints.WritableSlots)
            {
                const size_t first_slot              = m_Workspace->Checkpoints.SystemPosition ? 1 : 0;
                m_Workspace->Checkpoints.RollingSlot = first_slot;
                for (size_t i = first_slot; i < m_ActiveCache->StateCheckpointPositions.size(); ++i)
                {
                    if (!m_ActiveCache->StateCheckpointPositions[i])
                    {
                        m_Workspace->Checkpoints.WritableSlots |= 1u << i;
                    }
                    if (m_ActiveCache->StateCheckpointPositions[i] < m_ActiveCache->StateCheckpointPositions[m_Workspace->Checkpoints.RollingSlot])
                    {
                        m_Workspace->Checkpoints.RollingSlot = i;
                    }
                }
                m_Workspace->Checkpoints.WritableSlots |= 1u << m_Workspace->Checkpoints.RollingSlot;
            }
            // Prefill keeps the latest boundaries in spare slots; decode advances only the newest one.
            if (is_prefill)
            {
                for (size_t i = 0; i < m_ActiveCache->StateCheckpointPositions.size(); ++i)
                {
                    if ((m_Workspace->Checkpoints.WritableSlots & (1u << i))
                        && m_ActiveCache->StateCheckpointPositions[i] < m_ActiveCache->StateCheckpointPositions[m_Workspace->Checkpoints.RollingSlot])
                    {
                        m_Workspace->Checkpoints.RollingSlot = i;
                    }
                }
            }
            checkpoint_slot = m_Workspace->Checkpoints.RollingSlot;
        }
        return checkpoint_slot;
    }


    void LanguageModel::SaveStateCheckpoint(
        uint16_t token_count,
        uint16_t num_tokens,
        uint16_t valid_tokens,
        bool     is_prefill)
    {
        const auto checkpoint_slot = SelectStateCheckpointSlot(token_count, is_prefill);
        if (!checkpoint_slot.has_value())
        {
            return;
        }

        // Save the L-1 tail of each stateful layer's MLA buffer
        // so a future prefill can resume from this boundary without replay.
        const uint32_t tail_begin = m_Cfg.pipeline_cfg.input_token_group_size - 1;

        for (auto& state : m_ActiveCache->CachedStates)
        {
            const uint32_t tail_row_offset  = state.Layout.PrefillSingleOutput ? 0 : (num_tokens > 1 ? static_cast<uint32_t>(valid_tokens - 1) : tail_begin);
            const size_t   src_offset_bytes = tail_row_offset * state.Layout.NumElems * state.Layout.ElemSize;
            for (size_t layer_slot = 0; layer_slot < state.Layout.LayerIndices.size(); ++layer_slot)
            {
                auto  layer_idx = state.Layout.LayerIndices[layer_slot];
                auto& buf       = GetBuffer(fmt::format("{}{}", state.Layout.BufferNamePrefix, layer_idx));
                buf.InvalidateCache(src_offset_bytes, state.Layout.TailBytes);
                auto* ptr      = static_cast<const uint8_t*>(buf.GetVirtualAddr());
                auto& snapshot = state.Checkpoints[layer_slot][*checkpoint_slot];
                snapshot.assign(ptr + src_offset_bytes, ptr + src_offset_bytes + state.Layout.TailBytes);
            }
        }
        m_ActiveCache->StateCheckpointPositions[*checkpoint_slot] = token_count;
    }


    void LanguageModel::MoveStateTailForDecode(uint16_t valid_tokens)
    {
        // After a partial last group, move the valid tail to the end of the conv buffer,
        //  where the decode MLAModel expects it.
        const uint32_t tail_begin = m_Cfg.pipeline_cfg.input_token_group_size - 1;
        for (auto& state : m_ActiveCache->CachedStates)
        {
            if (state.Layout.PrefillSingleOutput)
            {
                continue;
            }
            const size_t src_offset_bytes = (valid_tokens - 1) * state.Layout.NumElems * state.Layout.ElemSize;
            const size_t dst_offset_bytes = tail_begin * state.Layout.NumElems * state.Layout.ElemSize;
            for (size_t layer_slot = 0; layer_slot < state.Layout.LayerIndices.size(); ++layer_slot)
            {
                auto         layer_idx    = state.Layout.LayerIndices[layer_slot];
                auto&        buf          = GetBuffer(fmt::format("{}{}", state.Layout.BufferNamePrefix, layer_idx));
                const size_t access_begin = std::min(src_offset_bytes, dst_offset_bytes);
                const size_t access_end   = std::max(
                    src_offset_bytes + state.Layout.TailBytes,
                    dst_offset_bytes + state.Layout.TailBytes);
                buf.InvalidateCache(access_begin, access_end - access_begin);
                auto* ptr = static_cast<uint8_t*>(buf.GetVirtualAddr());
                std::memmove(
                    ptr + dst_offset_bytes,
                    ptr + src_offset_bytes,
                    state.Layout.TailBytes);
                buf.FlushCache(dst_offset_bytes, state.Layout.TailBytes);
            }
        }
    }


} // namespace simaai::llima
