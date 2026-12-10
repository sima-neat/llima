#include "speech/ZonosGraphExecutor.hpp"
#include "speech/ZacWaveform.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace simaai::llima
{
    namespace
    {
        using Json = nlohmann::json;
        using Vec  = ZonosTensor;
        using View = std::span<const float>;

        float bf(float value)
        {
            auto u = std::bit_cast<uint32_t>(value);
            return std::bit_cast<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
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

        struct Rope
        {
            Vec cos, sin;
            Rope(int rows, int pos, int dim, float theta) : cos(rows * dim / 2), sin(cos.size())
            {
                for (int i = 0; i < rows; ++i)
                {
                    for (int j = 0; j < dim / 2; ++j)
                    {
                        float angle          = (pos + i) * std::pow(theta, -2.f * j / dim);
                        cos[i * dim / 2 + j] = bf(std::cos(angle));
                        sin[i * dim / 2 + j] = bf(std::sin(angle));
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
                Rope rope(rows, pos, d, c_.at("rope_theta"));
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
                            dst[start + j] =
                                bf(std::bit_cast<float>(uint32_t(out[start + j]) << 16) * routes.weights[slot]);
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
                auto y    = std::move(exec_(part(1, "audio_head", 0), { { "bank", bank_ } }).at(0));
                float cap = c_.at("loss_softcap");
                for (float& v : y) { v = 2 * cap / (1 + std::exp(-v * 2 / cap)) - cap; }
                return y;
            }
        };

        class Codec
        {
            const Json& c_;
            ZonosExecute exec_;
            ZonosWeights weights_;
            int books_, book_dim_, position_ = 0;
            std::vector<Vec> sem_, head_;
            std::vector<std::map<std::string, Vec>> caches_;
            ZacWaveform waveform_;
            std::function<void(View)> emit_;

        public:

            Codec(const Json& c, const ZonosExecute& e, const ZonosWeights& w, std::function<void(View)> callback) :
                c_(c), exec_(e), weights_(w), books_(1 + c.at("residual_codebooks").get<int>()),
                book_dim_(c.at("codebook_dim")),
                sem_(c.at("semantic_depth").get<int>(),
                     Vec(c.at("semantic_history").get<int>() * c.at("semantic_width").get<int>())),
                head_(c.at("head_depth").get<int>(),
                      Vec(c.at("head_history").get<int>() * c.at("stages").back().at("d_model").get<int>())),
                caches_(c.at("stages").size()), waveform_(c.at("n_ffts")[0],
                                                          c.at("n_ffts")[1],
                                                          c.at("head_hop"),
                                                          w("codec.head.mixer.weight"),
                                                          c.at("resample_orig"),
                                                          c.at("resample_new"),
                                                          c.at("resample_width"),
                                                          w("codec.to_external_kernel")),
                emit_(std::move(callback))
            {}
            void push(const std::vector<ZonosRow>& frames)
            {
                int n = frames.size();
                std::vector<Vec> inputs(books_, Vec(n * book_dim_));
                Vec ones(n, 1);
                ZonosInputs args;
                for (int b = 0; b < books_; ++b)
                {
                    auto book = weights_("codec.quantizers." + std::to_string(b) + ".codebook");
                    for (int r = 0; r < n; ++r)
                    {
                        auto row = slice(book, size_t(frames[r].at(b)) * book_dim_, book_dim_);
                        std::copy(row.begin(), row.end(), inputs[b].begin() + r * book_dim_);
                    }
                    args["book" + std::to_string(b)] = inputs[b];
                    if (b) { args["present" + std::to_string(b)] = ones; }
                }
                for (size_t i = 0; i < sem_.size(); ++i) { args["tail" + std::to_string(i)] = sem_[i]; }
                auto outputs = exec_(part(n, "zac_latent", 0), args);
                Vec x        = std::move(outputs.at(0));
                for (size_t i = 0; i < sem_.size(); ++i) { sem_[i] = std::move(outputs.at(1 + i)); }
                for (size_t i = 0; i < caches_.size(); ++i)
                {
                    const auto& stage = c_.at("stages").at(i);
                    int rows = n << i, pos = position_ << i, h = stage.at("num_heads");
                    int d = stage.at("d_model").get<int>() / h, window = stage.at("context_frames"), past = window - 1;
                    Rope rope(rows, pos, d, 10000);
                    Vec mask(rows * (past + rows));
                    for (int r = 0; r < rows; ++r)
                    {
                        for (int k = 0; k < past + rows; ++k)
                        {
                            int key = pos - past + k, age = pos + r - key;
                            if (key < 0 || age < 0 || age >= window) { mask[r * (past + rows) + k] = -1e9f; }
                        }
                    }
                    ZonosInputs in { { "x", x }, { "mask", mask }, { "cos", rope.cos }, { "sin", rope.sin } };
                    int layers = stage.at("num_layers");
                    for (int l = 0; l < layers; ++l)
                    {
                        for (auto kind : { "k", "v" })
                        {
                            auto name   = kind + std::to_string(l);
                            auto& cache = caches_[i][name];
                            if (cache.empty()) { cache.resize(h * past * d); }
                            in[name] = cache;
                        }
                    }
                    auto out     = exec_(part(n, "zac_stage", i), in);
                    x            = std::move(out.at(0));
                    size_t index = 1;
                    for (int l = 0; l < layers; ++l)
                    {
                        for (auto kind : { "k", "v" })
                        {
                            auto& cache        = caches_[i].at(kind + std::to_string(l));
                            const auto& update = out.at(index++);
                            int taken          = std::min(rows, past);
                            for (int a = 0; a < h; ++a)
                            {
                                auto start = cache.begin() + a * past * d;
                                std::move(start + taken * d, start + past * d, start);
                                std::copy_n(update.begin() + (a * rows + rows - taken) * d, taken * d,
                                            start + (past - taken) * d);
                            }
                        }
                    }
                }
                ZonosInputs hi { { "features", x } };
                for (size_t i = 0; i < head_.size(); ++i) { hi["tail_" + std::to_string(i)] = head_[i]; }
                auto spectrum = exec_(part(n, "zac_head", 0), hi);
                for (size_t i = 0; i < head_.size(); ++i) { head_[i] = std::move(spectrum.at(2 + i)); }
                emit_(waveform_.push(spectrum.at(0), spectrum.at(1)));
                position_ += n;
            }
            void flush() { emit_(waveform_.flush()); }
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
                                           ZonosExperts experts,
                                           ZonosResidentCalls resident) :
        config_(std::move(cfg)), pipeline_(std::move(pipeline)), weights_(std::move(weights)),
        execute_(std::move(exec)), experts_(std::move(experts)), resident_(std::move(resident))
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
                                                    const std::function<float()>& random)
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
        Backbone net(lm, pipeline_, c, weights_, execute_, resident_, prompt, speaker, controls);
        auto gain = std::pow(10.f, -gen.at("headroom_db").get<float>() / 20);
        auto knee = std::pow(10.f, gen.at("output_limit_dbfs").get<float>() / 20);
        Codec codec(config_.at("codec"), execute_, weights_, [&](View raw) {
            Vec pcm(raw.size());
            for (size_t i = 0; i < raw.size(); ++i)
            {
                float x = raw[i] * gain;
                pcm[i]  = std::abs(x) <= knee ?
                              x :
                              std::copysign(knee + (1 - knee) * std::tanh((std::abs(x) - knee) / (1 - knee)), x);
            }
            audio(pcm);
        });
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
        return ZonosSession(c).generate(prompt, silence, sampling, seed, budget, calls, keep, random);
    }
} // namespace simaai::llima
