#include "speech/ZonosGraphExecutor.hpp"
#include "ZonosTiming.hpp"
#include "speech/ZacWaveform.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <iterator>
#include <stdexcept>

namespace simaai::llima
{
    float zonos_softcap_logit(float value, float cap)
    {
        return 2 * cap / (1 + std::exp(-value * 2 / cap)) - cap;
    }

    namespace
    {
        using Json = nlohmann::json;
        using Vec  = ZonosTensor;
        using View = std::span<const float>;

        float bf(float value)
        {
            return zonos_unpack_bf16(zonos_pack_bf16(value));
        }

        View slice(View x, size_t start, size_t n)
        {
            if (start > x.size() || n > x.size() - start) { throw std::out_of_range("ZONOS tensor slice"); }
            return x.subspan(start, n);
        }

        std::string part(int rows, const std::string& kind, int index)
        {
            return "n" + std::to_string(rows) + "_" + kind + "_layer" + std::to_string(index);
        }

        void append_bank(Vec& bank, View next, int rows, int width)
        {
            if (next.size() != size_t(rows * width) || bank.size() % rows)
            {
                throw std::runtime_error("Invalid Full AttnRes bank shape");
            }
            size_t old = bank.size() / rows;
            Vec result(bank.size() + next.size());
            for (int i = 0; i < rows; ++i)
            {
                auto dest = result.begin() + i * (old + width);
                std::copy_n(bank.begin() + i * old, old, dest);
                std::copy_n(next.begin() + i * width, width, dest + old);
            }
            bank = std::move(result);
        }

        template <typename T_Scalar>
        struct Rope
        {
            std::vector<T_Scalar> cos, sin;
            Rope() = default;
            Rope(int rows, int pos, int dim, float theta, T_Scalar (*encode)(float)) :
                cos(rows * dim / 2), sin(cos.size())
            {
                for (int i = 0; i < rows; ++i)
                {
                    for (int j = 0; j < dim / 2; ++j)
                    {
                        float angle          = (pos + i) * std::pow(theta, -2.f * j / dim);
                        cos[i * dim / 2 + j] = encode(std::cos(angle));
                        sin[i * dim / 2 + j] = encode(std::sin(angle));
                    }
                }
            }
        };

        struct Cache
        {
            Vec k, v;
        };

        class Backbone
        {
            const Json& c_;
            const ZonosLayout& layout_;
            const ZonosExecute& exec_;
            const ZonosWeights& weights_;
            const ZonosResidentCalls& resident_;
            int width_, latent_, valid_ = 0;
            Vec prompt_, bank_, first_, second_;
            std::vector<Vec> histories_, deltas_;
            std::vector<Cache> caches_;
            int mask_width_;
            std::vector<int> group_cache_, single_cache_;
            std::vector<View> embeddings_;
            Vec embed(const ZonosRow& row)
            {
                if (row.size() != embeddings_.size()) { throw std::invalid_argument("Wrong ZONOS embedding slots"); }
                Vec x(width_);
                for (size_t j = 0; j < row.size(); ++j)
                {
                    auto t = slice(embeddings_[j], size_t(row[j]) * width_, width_);
                    for (int k = 0; k < width_; ++k) { x[k] = bf(x[k] + t[k]); }
                }
                return x;
            }

        public:

            Backbone(const Json& cfg,
                     const Json& pipeline,
                     const ZonosLayout& layout,
                     const ZonosWeights& weights,
                     const ZonosExecute& exec,
                     const ZonosResidentCalls& resident,
                     const std::vector<ZonosRow>& rows,
                     View speaker,
                     const ZonosRow& controls) :
                c_(cfg), layout_(layout), exec_(exec), weights_(weights), resident_(resident), width_(c_.at("dim")),
                latent_(c_.at("moe_routed_dim")), histories_(layout.mixers.size()), deltas_(histories_.size()),
                caches_(histories_.size()), mask_width_(pipeline.at("future_token_mask_size"))
            {
                group_cache_  = pipeline.at("zonos_group_cache_indices").get<std::vector<int>>();
                single_cache_ = pipeline.at("zonos_single_cache_indices").get<std::vector<int>>();
                for (int j = 0; j <= layout.books; ++j)
                {
                    embeddings_.push_back(weights("lm.multi_embedder.embedders." + std::to_string(j) + ".weight"));
                }
                auto w = weights("lm.speaker_projection.weight"), bias = weights("lm.speaker_projection.bias");
                if (w.size() != width_ * speaker.size() || bias.size() != size_t(width_))
                {
                    throw std::invalid_argument("Invalid speaker vector");
                }
                prompt_.resize(rows.size() * width_);
                for (int i = 0; i < width_; ++i)
                {
                    float sum = bias[i];
                    for (size_t j = 0; j < speaker.size(); ++j) { sum += w[i * speaker.size() + j] * bf(speaker[j]); }
                    prompt_[i] = bf(sum);
                }
                for (size_t i = 1; i < rows.size(); ++i)
                {
                    if (i <= controls.size())
                    {
                        auto t = slice(weights("lm.condition_embeddings." + std::to_string(i - 1) + ".weight"),
                                       size_t(controls[i - 1]) * width_, width_);
                        std::copy(t.begin(), t.end(), prompt_.begin() + i * width_);
                    }
                    else
                    {
                        auto v = embed(rows[i]);
                        std::copy(v.begin(), v.end(), prompt_.begin() + i * width_);
                    }
                }
            }
            void begin(int rows, int count, int pos, const ZonosRow& input)
            {
                valid_ = count;
                if (resident_.begin) { resident_.begin(rows, count, pos); }
                Vec x;
                if (input.empty())
                {
                    x.resize(rows * width_);
                    auto v = slice(prompt_, pos * width_, count * width_);
                    std::copy(v.begin(), v.end(), x.begin());
                }
                else { x = embed(input); }
                bank_ = std::move(exec_(part(rows, "norm", 0), { { "x", x } }).at(0));
            }
            void mixer(int i, int rows, int count, int pos)
            {
                if (layout_.mixers.at(i) == "gdn")
                {
                    int h = c_.at("gdn_heads"), d = c_.at("gdn_head_dim"), k = c_.at("gdn_kernel");
                    int channels  = 3 * h * d;
                    auto& history = histories_[i];
                    auto& delta   = deltas_[i];
                    if (!resident_.begin && history.empty())
                    {
                        history.resize((k - 1) * channels);
                        delta.resize(h * d * d);
                    }
                    ZonosInputs inputs { { "bank", bank_ }, { "history", history }, { "delta", delta } };
                    Vec mask;
                    if (rows > 1)
                    {
                        mask.resize(rows);
                        std::fill_n(mask.begin(), count, 1);
                        inputs["valid"] = mask;
                    }
                    auto out = exec_(part(rows, "linear_fused", i), inputs);
                    if (resident_.begin) { return; }
                    auto tail = slice(out.at(1), (count - 1) * channels, history.size());
                    std::copy(tail.begin(), tail.end(), history.begin());
                    delta = std::move(out.at(2));
                    append_bank(bank_, out.at(0), rows, width_);
                    return;
                }
                int d = c_.at("head_dim"), h = c_.at("n_kv_heads");
                Rope rope(rows, pos, d, c_.at("rope_theta"), bf);
                auto pre = exec_(part(rows, "pre", i), { { "bank", bank_ }, { "cos", rope.cos }, { "sin", rope.sin } });
                auto& state = caches_[i];
                if (!resident_.begin && state.k.empty())
                {
                    state.k.resize(h * layout_.capacity * d);
                    state.v.resize(state.k.size());
                }
                const auto& indices = rows == 1 ? single_cache_ : group_cache_;
                auto idx            = std::lower_bound(indices.begin(), indices.end(), pos);
                if (idx == indices.end()) { throw std::out_of_range("No compiled cache for position"); }
                int context = *idx + rows;
                Vec k(resident_.begin ? 0 : h * context * d), v(k.size());
                for (int head = 0; !resident_.begin && head < h; ++head)
                {
                    auto dst = (head * layout_.capacity + pos) * d;
                    std::copy_n(pre.at(1).begin() + head * rows * d, count * d, state.k.begin() + dst);
                    std::copy_n(pre.at(2).begin() + head * rows * d, count * d, state.v.begin() + dst);
                    std::copy_n(state.k.begin() + head * layout_.capacity * d, context * d,
                                k.begin() + head * context * d);
                    std::copy_n(state.v.begin() + head * layout_.capacity * d, context * d,
                                v.begin() + head * context * d);
                }
                Vec mask;
                ZonosInputs args { { "input", pre.at(0) }, { "cached_keys", k }, { "cached_values", v } };
                int effective = context > 2048 ? 1024 : (rows == 1 ? mask_width_ : rows);
                if ((rows == 1 && effective > 1) || (rows > 1 && effective > rows))
                {
                    mask.resize(rows * context);
                    for (int r = 0; r < rows; ++r)
                    {
                        for (int p = pos + r + 1; p < context; ++p) { mask[r * context + p] = -1e9f; }
                    }
                    args["attn_mask"] = mask;
                }
                auto attention = exec_("n" + std::to_string(rows) + "_cache_token" + std::to_string(*idx), args);
                auto post      = exec_(part(rows, "post", i), { { "out", attention.at(0) }, { "gate", pre.at(3) } });
                if (!resident_.begin) { append_bank(bank_, post.at(0), rows, width_); }
            }
            void dense(int i, int rows)
            {
                auto out = exec_(part(rows, "dense", i), { { "bank", bank_ } });
                if (!resident_.begin) { append_bank(bank_, out.at(0), rows, width_); }
            }
            ZonosRoutes route(int i, int rows, int count)
            {
                size_t per = size_t(2 * i + 2) * width_;
                if (!resident_.begin && rows == 1 && bank_.size() != per)
                {
                    auto t = slice(bank_, (valid_ - 1) * per, per);
                    bank_  = Vec(t.begin(), t.end());
                }
                auto out = exec_(part(rows, "router", i), { { "bank", bank_ } });
                if (!resident_.begin)
                {
                    first_.assign(rows * latent_, 0);
                    second_.assign(rows * latent_, 0);
                }
                auto bias = weights_("lm.layers." + std::to_string(i) + ".feed_forward.router.balancing_biases");
                return zonos_routes(out.at(0), bias, count);
            }
            void experts(int i,
                         int rows,
                         std::span<const int> selected,
                         const ZonosRoutes& routes,
                         const ZonosExperts& execute)
            {
                auto prefix = part(rows, "post", i) + "_expert";
                if (resident_.begin)
                {
                    resident_.experts(prefix, selected, routes);
                    return;
                }
                execute(prefix, selected, [&](int e, std::span<const uint16_t> out) {
                    if (out.size() != size_t(rows * latent_))
                    {
                        throw std::runtime_error("Invalid expert output shape");
                    }
                    weight_expert(e, routes, out);
                });
            }
            void weight_expert(int e, const ZonosRoutes& routes, std::span<const uint16_t> out)
            {
                for (size_t slot = 0; slot < routes.ids.size(); ++slot)
                {
                    if (routes.ids[slot] == e)
                    {
                        auto& dst  = slot % 2 ? second_ : first_;
                        auto start = slot / 2 * latent_;
                        for (int j = 0; j < latent_; ++j)
                        {
                            dst[start + j] = bf(zonos_unpack_bf16(out[start + j]) * routes.weights[slot]);
                        }
                    }
                }
            }
            void combine(int i, int rows)
            {
                auto out = exec_(part(rows, "moe_weightedsum", i), { { "first", first_ }, { "second", second_ } });
                if (!resident_.begin) { append_bank(bank_, out.at(0), rows, width_); }
            }
            Vec head()
            {
                if (resident_.capped_logits) { return resident_.capped_logits(bank_); }
                auto y    = std::move(exec_(part(1, "audio_head", 0), { { "bank", bank_ } }).at(0));
                float cap = c_.at("loss_softcap");
                for (float& v : y) { v = zonos_softcap_logit(v, cap); }
                return y;
            }
        };

        // Each stage keeps its attention history across codec chunks.
        struct CodecStage
        {
            int heads, dim, past;
            std::vector<ZonosCodecTensor> kv;
            Rope<uint16_t> rope;
            ZonosCodecTensor mask;

            explicit CodecStage(const Json& cfg) :
                heads(cfg.at("num_heads")), dim(cfg.at("d_model").get<int>() / heads),
                past(cfg.at("context_frames").get<int>() - 1), kv(2 * cfg.at("num_layers").get<int>())
            {}

            void bind(ZonosCodecInputs& inputs, const std::string& prefix, int rows, int pos)
            {
                rope = Rope(rows, pos, dim, 10000, zonos_pack_bf16);
                mask.assign(rows * (past + rows), 0);
                for (int r = 0; r < rows; ++r)
                {
                    for (int k = 0; k < past + rows; ++k)
                    {
                        int key = pos - past + k, age = pos + r - key;
                        if (key < 0 || age < 0 || age > past) { mask[r * (past + rows) + k] = zonos_pack_bf16(-1e9f); }
                    }
                }
                inputs[prefix + "mask"] = mask;
                inputs[prefix + "cos"]  = rope.cos;
                inputs[prefix + "sin"]  = rope.sin;
                for (size_t i = 0; i < kv.size(); ++i)
                {
                    if (kv[i].empty()) { kv[i].resize(heads * past * dim); }
                    inputs[prefix + (i % 2 ? "v" : "k") + std::to_string(i / 2)] = kv[i];
                }
            }

            void advance(int rows, const ZonosCodecOutputs& outputs, size_t offset)
            {
                ZonosTiming::Span update_time("codec.stage_update");
                int taken = std::min(rows, past);
                for (size_t i = 0; i < kv.size(); ++i)
                {
                    const auto& update = outputs.at(offset + i);
                    if (update.size() != size_t(heads * rows * dim))
                    {
                        throw std::runtime_error("Invalid ZAC attention cache update size");
                    }
                    for (int h = 0; h < heads; ++h)
                    {
                        auto start = kv[i].begin() + h * past * dim;
                        std::move(start + taken * dim, start + past * dim, start);
                        std::copy_n(update.begin() + (h * rows + rows - taken) * dim, taken * dim,
                                    start + (past - taken) * dim);
                    }
                }
            }
        };
        class Codec
        {
            bool fused_n4_;
            ZonosCodecExecute exec_;
            ZonosWeights weights_;
            int books_, book_dim_, position_ = 0;
            std::vector<ZonosCodecTensor> sem_, head_;
            std::vector<CodecStage> stages_;
            ZacWaveform waveform_;
            std::function<void(View)> emit_;
            ZonosWaveformMode mode_;
            int pending_position_ = 0;
            struct WaveformChunk
            {
                Vec pcm;
                int64_t compute_us;
            };
            // The last future joins before waveform_ is destroyed on cancellation or error.
            std::future<WaveformChunk> pending_;

            void deliver_pending()
            {
                if (!pending_.valid()) { return; }
                auto chunk = ZonosTiming::measure("codec.waveform_wait", [&] { return pending_.get(); });
                if (ZonosTiming::enabled())
                {
                    ZonosTiming::add_us("codec.waveform_worker.us", std::to_string(pending_position_),
                                        chunk.compute_us);
                }
                ZonosTiming::measure("codec.emit", [&] { emit_(chunk.pcm); });
            }

        public:

            Codec(const Json& c,
                  const ZonosCodecExecute& e,
                  const ZonosWeights& w,
                  std::function<void(View)> callback,
                  ZonosWaveformMode mode) :
                fused_n4_(c.value("fused_n4", false)), exec_(e), weights_(w),
                books_(1 + c.at("residual_codebooks").get<int>()), book_dim_(c.at("codebook_dim")),
                sem_(c.at("semantic_depth").get<int>(),
                     ZonosCodecTensor(c.at("semantic_history").get<int>() * c.at("semantic_width").get<int>())),
                head_(
                    c.at("head_depth").get<int>(),
                    ZonosCodecTensor(c.at("head_history").get<int>() * c.at("stages").back().at("d_model").get<int>())),
                waveform_(c.at("n_ffts")[0],
                          c.at("n_ffts")[1],
                          c.at("head_hop"),
                          w("codec.head.mixer.weight"),
                          c.at("resample_orig"),
                          c.at("resample_new"),
                          c.at("resample_width"),
                          w("codec.to_external_kernel")),
                emit_(std::move(callback)), mode_(mode)
            {
                for (const auto& stage : c.at("stages")) { stages_.emplace_back(stage); }
            }

            void deliver_if_ready()
            {
                if (pending_.valid() && pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                {
                    deliver_pending();
                }
            }

            void push(const std::vector<ZonosRow>& frames)
            {
                ZonosTiming::Step step("codec", position_);
                constexpr int n = ZacFramesPerChunk;
                const int valid = static_cast<int>(frames.size());
                if (valid < 1 || valid > n) { throw std::invalid_argument("Invalid ZAC chunk size"); }
                std::vector<ZonosCodecTensor> inputs(books_, ZonosCodecTensor(n * book_dim_));
                ZonosCodecTensor ones(n, zonos_pack_bf16(1.f));
                ZonosCodecInputs args;
                const std::string latent = fused_n4_ ? "latent_" : "";
                for (int b = 0; b < books_; ++b)
                {
                    auto book = weights_("codec.quantizers." + std::to_string(b) + ".codebook");
                    for (int r = 0; r < n; ++r)
                    {
                        // Only the last chunk may need padding. The decoder is causal.
                        const auto& frame = frames[std::min(r, valid - 1)];
                        auto row          = slice(book, size_t(frame.at(b)) * book_dim_, book_dim_);
                        std::transform(row.begin(), row.end(), inputs[b].begin() + r * book_dim_, zonos_pack_bf16);
                    }
                    args[latent + "book" + std::to_string(b)] = inputs[b];
                    if (b) { args[latent + "present" + std::to_string(b)] = ones; }
                }
                for (size_t i = 0; i < sem_.size(); ++i) { args[latent + "tail" + std::to_string(i)] = sem_[i]; }

                ZonosCodecOutputs spectrum;
                if (fused_n4_)
                {
                    for (size_t i = 0; i < stages_.size(); ++i)
                    {
                        stages_[i].bind(args, "stage" + std::to_string(i) + "_", n << i, position_ << i);
                    }
                    for (size_t i = 0; i < head_.size(); ++i) { args["head_tail_" + std::to_string(i)] = head_[i]; }

                    // Fused outputs follow the feature path: latent tails, stage KV updates, then head outputs.
                    auto out =
                        ZonosTiming::measure("codec.fused", [&] { return exec_(part(n, "zac_fused", 0), args); });
                    size_t offset = 0;
                    for (auto& tail : sem_) { tail = std::move(out.at(offset++)); }
                    for (size_t i = 0; i < stages_.size(); ++i)
                    {
                        stages_[i].advance(n << i, out, offset);
                        offset += stages_[i].kv.size();
                    }
                    spectrum.assign(std::make_move_iterator(out.begin() + offset), std::make_move_iterator(out.end()));
                }
                else
                {
                    auto out =
                        ZonosTiming::measure("codec.latent", [&] { return exec_(part(n, "zac_latent", 0), args); });
                    auto x = std::move(out.at(0));
                    for (size_t i = 0; i < sem_.size(); ++i) { sem_[i] = std::move(out.at(1 + i)); }
                    for (size_t i = 0; i < stages_.size(); ++i)
                    {
                        const auto name = part(n, "zac_stage", i);
                        ZonosTiming::Span stage_time(name);
                        ZonosCodecInputs in { { "x", x } };
                        stages_[i].bind(in, "", n << i, position_ << i);
                        out = ZonosTiming::measure("codec.stage_graph", [&] { return exec_(name, in); });
                        x   = std::move(out.at(0));
                        stages_[i].advance(n << i, out, 1);
                    }
                    ZonosCodecInputs head_inputs { { "features", x } };
                    for (size_t i = 0; i < head_.size(); ++i) { head_inputs["tail_" + std::to_string(i)] = head_[i]; }
                    spectrum =
                        ZonosTiming::measure("codec.head", [&] { return exec_(part(n, "zac_head", 0), head_inputs); });
                }
                for (size_t i = 0; i < head_.size(); ++i) { head_[i] = std::move(spectrum.at(2 + i)); }
                if (valid < n)
                {
                    // Discard padded spectral rows before overlap-add and resampling.
                    for (size_t i = 0; i < 2; ++i)
                    {
                        auto& band = spectrum.at(i);
                        band.resize(band.size() / n * valid);
                    }
                }
                if (mode_ == ZonosWaveformMode::Synchronous || position_ == 0)
                {
                    auto pcm = ZonosTiming::measure("codec.waveform",
                                                    [&] { return waveform_.push(spectrum.at(0), spectrum.at(1)); });
                    ZonosTiming::measure("codec.emit", [&] { emit_(pcm); });
                }
                else
                {
                    // One chunk at a time owns the waveform's overlap and resampler state.
                    deliver_pending();
                    pending_position_ = position_;
                    auto render       = [this, spectrum = std::move(spectrum), trace = ZonosTiming::enabled()] {
                        const auto start = trace ? ZonosTiming::Clock::now() : ZonosTiming::Clock::time_point {};
                        auto pcm         = waveform_.push(spectrum.at(0), spectrum.at(1));
                        auto elapsed = trace ? ZonosTiming::Clock::now() - start : ZonosTiming::Clock::duration::zero();
                        auto us      = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
                        return WaveformChunk { std::move(pcm), us };
                    };
                    pending_ = std::async(std::launch::async, std::move(render));
                }
                position_ += valid;
            }
            void flush()
            {
                ZonosTiming::Step step("flush", position_);
                deliver_pending();
                auto pcm = ZonosTiming::measure("codec.waveform", [&] { return waveform_.flush(); });
                ZonosTiming::measure("codec.emit", [&] { emit_(pcm); });
            }
        };
    } // namespace

    ZonosRow zonos_condition_buckets(const Json& lm, const std::map<std::string, double>& values)
    {
        auto buckets = lm.at("condition_bucket_counts").get<ZonosRow>();
        auto names   = lm.at("condition_names").get<std::vector<std::string>>();
        for (const auto& [name, value] : values)
        {
            auto it = std::find(names.begin(), names.end(), name);
            if (it == names.end() || !std::isfinite(value))
            {
                throw std::invalid_argument("Invalid ZONOS condition: " + name);
            }
            const auto edges               = lm.at("condition_edges").at(name).get<std::vector<double>>();
            buckets.at(it - names.begin()) = std::upper_bound(edges.begin(), edges.end(), value) - edges.begin();
        }
        return buckets;
    }

    ZonosGraphExecutor::ZonosGraphExecutor(Json cfg,
                                           Json pipeline,
                                           ZonosWeights weights,
                                           ZonosExecute exec,
                                           ZonosCodecExecute codec_exec,
                                           ZonosExperts experts,
                                           ZonosResidentCalls resident) :
        config_(std::move(cfg)), pipeline_(std::move(pipeline)), weights_(std::move(weights)),
        execute_(std::move(exec)), codec_execute_(std::move(codec_exec)), experts_(std::move(experts)),
        resident_(std::move(resident))
    {}

    std::vector<ZonosRow> ZonosGraphExecutor::speak(const ZonosRow& tokens,
                                                    View speaker,
                                                    const ZonosRow& controls,
                                                    int silence,
                                                    const ZonosSampling& sampling,
                                                    uint32_t seed,
                                                    int budget,
                                                    const std::function<void(View)>& audio,
                                                    const std::function<bool()>& keep,
                                                    const std::function<float()>& random,
                                                    ZonosOutput output,
                                                    ZonosWaveformMode mode)
    {
        const auto& lm  = config_.at("lm");
        const auto& gen = config_.at("generation");
        ZonosLayout c { pipeline_.at("input_token_group_size"),
                        pipeline_.at("max_num_tokens"),
                        lm.at("n_experts"),
                        lm.at("n_codebooks"),
                        lm.at("codebook_size"),
                        lm.at("audio_pad_id"),
                        lm.at("eoa_id"),
                        lm.at("text_vocab"),
                        gen.at("overlap_frames"),
                        {} };
        for (int i = 0; i < lm.at("n_layers").get<int>(); ++i)
        {
            c.mixers.push_back((i + 1) % lm.at("gdn_period").get<int>() ? "gdn" : "gqa");
        }
        if (silence > gen.at("silence_prefill_max_frames").get<int>()
            || controls.size() != lm.at("condition_bucket_counts").size()
            || speaker.size() != lm.at("speaker_embedding_dim").get<size_t>())
        {
            throw std::invalid_argument("Invalid voice, condition count or silence prefix");
        }
        auto prompt = zonos_prompt(c, tokens, controls.size(), silence, gen.at("silence_frame"));
        auto net    = ZonosTiming::measure("setup.backbone", [&] {
            return Backbone(lm, pipeline_, c, weights_, execute_, resident_, prompt, speaker, controls);
        });
        auto gain   = std::pow(10.f, -gen.at("headroom_db").get<float>() / 20);
        auto knee   = std::pow(10.f, gen.at("output_limit_dbfs").get<float>() / 20);
        auto emit   = [&](View raw) {
            Vec pcm(raw.size());
            for (size_t i = 0; i < raw.size(); ++i)
            {
                float x = raw[i] * gain;
                pcm[i]  = std::abs(x) <= knee ?
                                x :
                                std::copysign(knee + (1 - knee) * std::tanh((std::abs(x) - knee) / (1 - knee)), x);
            }
            ZonosTiming::measure("audio.callback", [&] { audio(pcm); });
        };
        auto codec = ZonosTiming::measure(
            "setup.codec", [&] { return Codec(config_.at("codec"), codec_execute_, weights_, emit, mode); });
        ZonosGraphCalls calls { [&](int r, int v, int p, const ZonosRow& row) { net.begin(r, v, p, row); },
                                [&](int i, int r, int v, int p) { net.mixer(i, r, v, p); },
                                [&](int i, int r) { net.dense(i, r); },
                                [&](int i, int r, int v) { return net.route(i, r, v); },
                                [&](int i, int r, std::span<const int> selected, const ZonosRoutes& routes) {
                                    net.experts(i, r, selected, routes, experts_);
                                },
                                [&](int i, int r) { net.combine(i, r); },
                                [&] { return net.head(); },
                                [&](const std::vector<ZonosRow>& frames) { codec.push(frames); },
                                [&] {
                                    codec.flush();
                                } };
        auto keep_running = [&] {
            if (!keep()) { return false; }
            codec.deliver_if_ready();
            return true;
        };
        return ZonosSession(c).generate(prompt, silence, sampling, seed, budget, calls, keep_running, random, output);
    }
} // namespace simaai::llima
