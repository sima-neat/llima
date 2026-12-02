#include <cnpy.h>
#include <fmt/std.h>
#include <fstream>

#include "language/LanguageModelState.hpp"

namespace simaai::llima
{
    namespace
    {
        // Reject trailing bytes as well as truncated embedding tables.
        void LoadWholeFile(MlaBuffer& buffer, std::istream& stream, const std::string& name)
        {
            buffer.LoadStream(stream);
            if (stream.peek() != std::char_traits<char>::eof())
            {
                throw std::runtime_error(
                    fmt::format("Invalid size for {}: file is larger than buffer {}", name, buffer.GetName()));
            }
        }
    } // namespace

    std::shared_ptr<LanguageAssets>
    LanguageAssets::Acquire(const std::filesystem::path&  path,
                            std::shared_ptr<FileProvider> files)
    {
        auto              package = ModelResources<VlmConfig>::Acquire(path, std::move(files));
        static std::mutex s_Mutex;
        static std::map<std::pair<ModelResources<VlmConfig>*, EmbeddingOffloadMode>,
                        std::weak_ptr<LanguageAssets>>
                        s_Resources;
        std::lock_guard lock(s_Mutex);
        auto&           weak = s_Resources[{ package.get(), GetEmbeddingOffloadMode() }];
        if (auto shared = weak.lock())
        {
            return shared;
        }
        auto shared = std::make_shared<LanguageAssets>(std::move(package));
        weak        = shared;
        return shared;
    }

    size_t LanguageModel::GetSharedResourceBytes() const
    {
        return m_Assets->BufferBytes;
    }

    size_t LanguageModel::GetWorkspaceMemoryBytes() const
    {
        return m_Workspace->BufferBytes.load(std::memory_order_relaxed);
    }

    void LanguageAssets::PrepareEmbeddings()
    {
        if (Ready || Cfg.lm_cfg.IsSpeculativeDraft())
        {
            return;
        }
        const auto mode = GetEmbeddingOffloadMode();
        if (mode == EmbeddingOffloadMode::Off)
        {
            Package->Logger->info("Embedding offload disabled: resident DRAM");
            return;
        }
        const auto normal        = Package->DevkitDir / (Cfg.language_model_name + "_embeddings.bin");
        const auto per_layer     = Package->DevkitDir / (Cfg.language_model_name + "_per_layer_embeddings.bin");
        const bool has_per_layer = Cfg.model_type == "vlm-gemma4" && Cfg.lm_cfg.hidden_size_per_layer_input > 0;
        if (mode != EmbeddingOffloadMode::On && (!std::filesystem::is_regular_file(normal) || (has_per_layer && !std::filesystem::is_regular_file(per_layer))))
        {
            Package->Logger->info("Embedding offload auto: resident DRAM (raw tables are unavailable)");
            return;
        }
        auto         offload = std::make_shared<EmbeddingOffload>();
        const size_t elem    = Cfg.pipeline_cfg.quantize_embeddings ? 1 : 2;
        const size_t vocab   = Cfg.lm_cfg.token_cfg.vocab_size;
        offload->Normal      = std::make_unique<DiskEmbeddingTable>(normal, vocab, Cfg.lm_cfg.hidden_size * elem);
        if (has_per_layer)
        {
            offload->PerLayer = std::make_unique<DiskEmbeddingTable>(
                per_layer,
                vocab,
                static_cast<size_t>(Cfg.lm_cfg.num_hidden_layers) * Cfg.lm_cfg.hidden_size_per_layer_input * elem);
        }
        OffloadedEmbeddings = std::move(offload);
        Package->Logger->info("Embedding offload enabled (scales remain in DRAM)");
        if (!IsEmbeddingFileOnNvme(normal) || (has_per_layer && !IsEmbeddingFileOnNvme(per_layer)))
        {
            Package->Logger->warn("Embedding offload is enabled on non-NVMe storage; performance may be reduced. "
                                  "Set SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off to keep embeddings in DRAM.");
        }
    }

    void LanguageAssets::Load()
    {
        if (Ready)
        {
            return;
        }
        const bool draft_model = Cfg.lm_cfg.IsSpeculativeDraft();
        // Upload language embeddings (drafts use the target's embeddings, so skip).
        const bool is_eagle3_draft = Cfg.lm_cfg.IsEagle3Draft();
        if (is_eagle3_draft)
        {
            const auto                      topk = Cfg.lm_cfg.speculative_decoding_cfg->speculative_budget;
            std::vector<std::vector<float>> identity(topk, std::vector<float>(topk, 0.0f));
            for (size_t i = 0; i < topk; ++i)
            {
                identity[i][i] = 1.0f;
            }
            Eagle3InitialMask.Data = { { std::move(identity) } };
        }
        if (!draft_model)
        {
            if (!OffloadedEmbeddings)
            {
                const auto embeddings_bin =
                    "devkit/" + Cfg.language_model_name + "_embeddings.bin";
                // The .bin file is optional. Use exists() to check softly: if it
                // is there, exists() pulls it and we use it; if it is missing we
                // fall back to the required .npy below with get_path(), which
                // pulls it and fails loudly if it is not there either. Both go
                // through package->files, so PCIe and disk take the same path. Do NOT use
                // get_path() for the optional check — it throws when the file is
                // missing.
                if (Package->Files->Exists(embeddings_bin))
                {
                    LoadWholeFile(Buffers.at("embeddings"),
                                  *Package->Files->OpenStream(embeddings_bin),
                                  embeddings_bin);
                }
                else
                {
                    // Compatibility with packages generated before raw embedding files were
                    // introduced.
                    const auto embeddings_npy =
                        "devkit/" + Cfg.language_model_name + "_embeddings.npy";
                    auto embeddings_tensor =
                        cnpy::npy_load(Package->Files->GetPath(embeddings_npy));
                    // cnpy has read the whole file into memory, so the disk copy
                    // is no longer needed (over PCIe this frees recv_root space).
                    Package->Files->Release(embeddings_npy);
                    Buffers.at("embeddings").Upload(embeddings_tensor.data<void>());
                }
            }
            if (Cfg.pipeline_cfg.quantize_embeddings)
            {
                const auto scale_file =
                    "devkit/" + Cfg.language_model_name + "_embedding_scales.bin";
                LoadWholeFile(Buffers.at("embedding_scales"),
                              *Package->Files->OpenStream(scale_file),
                              scale_file);
            }
        }
        else if (is_eagle3_draft)
        {
            // Load d2t mapping (int64 in npy, narrows to int32 — values fit easily).
            auto d2t_tensor =
                cnpy::npy_load(Package->Files->GetPath("devkit/d2t.npy"));
            Package->Files->Release("devkit/d2t.npy"); // already in memory
            const int64_t* src = d2t_tensor.data<int64_t>();
            const size_t   n   = d2t_tensor.num_vals;
            D2t.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                D2t[i] = static_cast<int32_t>(src[i]);
            }
            Package->Logger->info("Loaded d2t mapping with {} entries", D2t.size());
        }
        else if (Cfg.lm_cfg.speculative_decoding_cfg && Cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings)
        {
            const auto ordering_file_name =
                Package->Files->GetPath("devkit/gemma4_token_ordering.npy");
            const auto ordering_tensor = cnpy::npy_load(ordering_file_name);
            Package->Files->Release("devkit/gemma4_token_ordering.npy");
            const size_t vocab_size = Cfg.lm_cfg.token_cfg.vocab_size;
            if (ordering_tensor.word_size != sizeof(int64_t) || ordering_tensor.num_vals != vocab_size)
            {
                throw std::runtime_error(fmt::format(
                    "Invalid Gemma4 MTP token ordering in {}: expected {} int64 entries",
                    ordering_file_name.string(),
                    vocab_size));
            }
            if (Cfg.lm_cfg.speculative_decoding_cfg->num_centroids == 0 || vocab_size % Cfg.lm_cfg.speculative_decoding_cfg->num_centroids != 0 || Cfg.lm_cfg.speculative_decoding_cfg->centroid_intermediate_top_k == 0 || Cfg.lm_cfg.speculative_decoding_cfg->centroid_intermediate_top_k > Cfg.lm_cfg.speculative_decoding_cfg->num_centroids)
            {
                throw std::runtime_error(
                    "Invalid Gemma4 MTP ordered-embedding configuration");
            }

            const int64_t*       source = ordering_tensor.data<int64_t>();
            std::vector<uint8_t> seen(vocab_size, 0);
            Gemma4TokenOrdering.resize(vocab_size);
            for (size_t index = 0; index < vocab_size; ++index)
            {
                const int64_t token_id = source[index];
                if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size || seen[static_cast<size_t>(token_id)] != 0)
                {
                    throw std::runtime_error(fmt::format(
                        "Invalid Gemma4 MTP token ordering entry at index {}",
                        index));
                }
                seen[static_cast<size_t>(token_id)] = 1;
                Gemma4TokenOrdering[index]          = static_cast<uint32_t>(token_id);
            }
            Package->Logger->info("Loaded Gemma4 MTP token ordering with {} entries",
                                  Gemma4TokenOrdering.size());
        }

        // Upload attention sinks (gpt_oss): broadcast each layer's per-head vector
        // across its buffer rows. Raw bf16, shape (num_layers, num_heads).
        if (Cfg.lm_cfg.UsesAttentionSinks())
        {
            const auto    sinks_asset     = "devkit/" + Cfg.language_model_name + "_sinks.bin";
            const auto    sinks_file_name = Package->Files->GetPath(sinks_asset);
            std::ifstream sinks_file(sinks_file_name, std::ios::binary);
            if (!sinks_file)
            {
                throw std::runtime_error(fmt::format("Missing attention sinks file: {}",
                                                     sinks_file_name.string()));
            }
            const uint16_t        num_heads = Cfg.lm_cfg.attn_cfg.num_attention_heads;
            std::vector<uint16_t> sinks( // raw bf16, 2 bytes/elem
                static_cast<size_t>(Cfg.lm_cfg.num_hidden_layers) * num_heads);
            // A stale or truncated file would leave entries zeroed, and a zero sink is
            // not neutral: it is a logit in the softmax, so it silently reweights
            // attention. Require an exact match.
            const auto expected_bytes =
                static_cast<std::uintmax_t>(sinks.size() * sizeof(uint16_t));
            const auto actual_bytes = std::filesystem::file_size(sinks_file_name);
            if (actual_bytes != expected_bytes)
            {
                throw std::runtime_error(fmt::format(
                    "Attention sinks file {} has {} bytes, expected {} for {} layers x "
                    "{} heads. "
                    "The file is stale or truncated; recompile the model.",
                    sinks_file_name.string(),
                    actual_bytes,
                    expected_bytes,
                    static_cast<unsigned>(Cfg.lm_cfg.num_hidden_layers),
                    num_heads));
            }
            sinks_file.read(reinterpret_cast<char*>(sinks.data()),
                            static_cast<std::streamsize>(expected_bytes));
            sinks_file.close();
            Package->Files->Release(sinks_asset);
            for (uint8_t layer = 0; layer < Cfg.lm_cfg.num_hidden_layers; ++layer)
            {
                auto&                 buf  = Buffers.at(fmt::format("sinks_l{}", layer));
                const size_t          rows = buf.GetShape()[0];
                std::vector<uint16_t> host(rows * num_heads);
                for (size_t r = 0; r < rows; ++r)
                {
                    std::copy_n(sinks.data() + static_cast<size_t>(layer) * num_heads,
                                num_heads,
                                host.begin() + r * num_heads);
                }
                buf.Upload(host.data());
            }
        }

        // Upload freq real and imag.
        auto rope_table = CalcFreqRealImag(
            Cfg.pipeline_cfg.max_num_tokens,
            Cfg.lm_cfg.rope_cfg.rope_scaling.rope_type,
            Cfg.lm_cfg.rope_cfg.rope_theta,
            Cfg.lm_cfg.rope_cfg.GetRopeDimensionCount(LayerType::FullAttention),
            Cfg.lm_cfg.attn_cfg.GetHeadDim(LayerType::FullAttention),
            Cfg.lm_cfg.rope_cfg.rope_scaling);
        // Save a pristine host copy for sourcing tree-RoPE rows without re-reading
        // the (mutated) device buffer.
        GlobalFreqHost = rope_table;
        if (Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            // A distinct local base freq (Gemma3) means an unscaled local rope; when it
            // matches rope_theta the sliding layers share the global scaling (gpt-oss
            // YaRN).
            const std::string local_rope_type =
                Cfg.lm_cfg.rope_cfg.rope_local_base_freq != Cfg.lm_cfg.rope_cfg.rope_theta ? "default" : Cfg.lm_cfg.rope_cfg.rope_scaling.rope_type;
            rope_table = CalcFreqRealImag(
                Cfg.pipeline_cfg.max_num_tokens,
                local_rope_type,
                Cfg.lm_cfg.rope_cfg.rope_local_base_freq,
                Cfg.lm_cfg.rope_cfg.GetRopeDimensionCount(LayerType::SlidingAttention),
                Cfg.lm_cfg.attn_cfg.GetHeadDim(LayerType::SlidingAttention),
                Cfg.lm_cfg.rope_cfg.rope_scaling);
            // Save a pristine host copy for sourcing tree-RoPE rows in spec verify
            // (mirrors global_freq_host).
            LocalFreqHost = rope_table;
        }
        if (Cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope")
        {
            assert(!Cfg.lm_cfg.attn_cfg.swa_enable);
            MasterRopeTable = std::move(rope_table);
        }

        if ((Cfg.model_type == "vlm-gemma4" && Cfg.lm_cfg.hidden_size_per_layer_input > 0))
        {
            LoadPerLayerEmbeddings();
        }

        for (const auto& [name, buffer] : Buffers)
        {
            BufferBytes += buffer.GetAllocationSize();
        }
        Ready = true;
    }

    void LanguageAssets::LoadPerLayerEmbeddings()
    {
        const auto file_rel =
            "devkit/" + Cfg.language_model_name + "_per_layer_embeddings.bin";
        const auto   file_name      = Package->Files->GetPath(file_rel);
        const size_t vocab_size     = Cfg.lm_cfg.token_cfg.vocab_size;
        const size_t out_dim        = static_cast<size_t>(Cfg.lm_cfg.num_hidden_layers) * Cfg.lm_cfg.hidden_size_per_layer_input;
        const size_t elem_size      = Cfg.pipeline_cfg.quantize_embeddings ? sizeof(int8_t) : sizeof(Eigen::bfloat16);
        const size_t token_row_size = out_dim * elem_size;
        const size_t expected_size  = vocab_size * token_row_size;
        const size_t actual_size    = std::filesystem::file_size(file_name);
        if (actual_size != expected_size)
        {
            throw std::runtime_error(
                fmt::format("Invalid size for {}: expected {} bytes, got {}", file_name, expected_size, actual_size));
        }

        // Resident mode streams complete tables; offload mode has no table shards.
        std::unique_ptr<std::istream> stream;
        if (!OffloadedEmbeddings)
        {
            stream = Package->Files->OpenStream(file_rel);
        }
        for (auto* shard : PerLayerEmbeddingShards)
        {
            if (shard->GetBufLen() != shard->GetShape()[0] * token_row_size)
            {
                throw std::runtime_error(fmt::format(
                    "Per-layer embedding rows require unsupported MLA padding: {}",
                    shard->GetName()));
            }
            shard->LoadStream(*stream);
        }

        if (Cfg.pipeline_cfg.quantize_embeddings)
        {
            const auto scale_file =
                "devkit/" + Cfg.language_model_name + "_per_layer_embedding_scales.bin";
            LoadWholeFile(Buffers.at("per_layer_embedding_scales"),
                          *Package->Files->OpenStream(scale_file),
                          scale_file);
        }
    }

} // namespace simaai::llima
