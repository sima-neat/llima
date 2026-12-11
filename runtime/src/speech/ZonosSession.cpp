#include "speech/ZonosSession.hpp"
#include "ZonosModel.hpp"
#include "ZonosTiming.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>

namespace simaai::llima
{

    ZonosRoutes zonos_routes(std::span<const float> scores, std::span<const float> bias, int valid)
    {
        const int experts = static_cast<int>(bias.size());
        if (experts < 2 || valid <= 0 || scores.size() < size_t(valid) * experts)
        {
            throw std::invalid_argument("Invalid ZONOS router buffers");
        }
        ZonosRoutes out;
        for (int row = 0; row < valid; ++row)
        {
            const auto values = scores.subspan(row * experts, experts);
            int first = -1, second = -1;
            for (int e = 0; e < experts; ++e)
            {
                float adjusted = values[e] - bias[e];
                if (!std::isfinite(adjusted)) { throw std::runtime_error("Nonfinite router score"); }
                if (first < 0 || adjusted > values[first] - bias[first])
                {
                    second = first;
                    first  = e;
                }
                else if (second < 0 || adjusted > values[second] - bias[second]) { second = e; }
            }
            float max_value = std::max(values[first], values[second]);
            float a = std::exp(values[first] - max_value), b = std::exp(values[second] - max_value);
            out.ids.insert(out.ids.end(), { first, second });
            out.weights.insert(out.weights.end(), { a / (a + b), b / (a + b) });
        }
        return out;
    }

    std::vector<ZonosRow>
    zonos_prompt(const ZonosLayout& c, const ZonosRow& tokens, int controls, int silence, const ZonosRow& frame)
    {
        if (controls < 0 || silence < 0 || c.books <= 0 || frame.size() != size_t(c.books)
            || tokens.size() + controls + silence + 1 >= size_t(c.capacity))
        {
            throw std::invalid_argument("Invalid ZONOS prompt or context");
        }
        const size_t first_text = 1 + controls, first_silence = first_text + tokens.size();
        ZonosRow empty(c.books, c.pad);
        empty.push_back(c.text_pad);
        std::vector<ZonosRow> rows(first_silence + silence, empty);
        for (size_t i = 0; i < tokens.size(); ++i) { rows[first_text + i].back() = tokens[i]; }
        for (int i = 0; i < silence; ++i)
        {
            for (int j = 0; j <= i && j < c.books; ++j) { rows[first_silence + i][j] = frame[j]; }
        }
        return rows;
    }

    ZonosSession::ZonosSession(ZonosLayout layout) : layout_(std::move(layout))
    {
        const auto& c = layout_;
        if (c.group <= 1 || c.capacity < c.group || c.experts < 2 || c.books < 1 || c.codebook_size < 1
            || c.stop != c.codebook_size || c.pad != c.stop + 1 || c.overlap < 0 || c.mixers.empty())
        {
            throw std::invalid_argument("Invalid ZONOS session layout");
        }
    }

    class SamplingRandom
    {
        std::mt19937 engine_;
        const std::function<float()>& external_;

    public:

        SamplingRandom(uint32_t seed, const std::function<float()>& external) : engine_(seed), external_(external) {}

        bool uses_external_draws() const { return bool(external_); }
        float next()
        {
            if (external_) { return external_(); }
            // Match the unit exponential draw used by libstdc++ on the DevKit.
            const float u = std::generate_canonical<float, std::numeric_limits<float>::digits>(engine_);
            return -std::log(1.f - u);
        }
        void discard(size_t count)
        {
            // A canonical float uses one 32-bit MT word. Masked ids must retain their RNG positions.
            if (external_)
            {
                for (size_t i = 0; i < count; ++i) { external_(); }
            }
            else { engine_.discard(count); }
        }
    };

    static ZonosRow sample(const std::vector<float>& logits,
                           const ZonosLayout& c,
                           const ZonosSampling& s,
                           const std::vector<ZonosRow>& generated,
                           int active_books,
                           SamplingRandom& random)
    {
        const int vocab = c.pad + 1;
        if (logits.size() != size_t(vocab * c.books)) { throw std::runtime_error("Invalid audio logits"); }
        ZonosRow row(c.books, c.pad);
        std::vector<float> scores(vocab), ranked;
        struct Candidate
        {
            int id;
            float logit, weight;
        };
        std::vector<Candidate> candidates;
        const bool top_p = s.top_p > 0 && s.top_p < 1;
        for (int book = 0; book < active_books; ++book)
        {
            {
                ZonosTiming::Span prepare("sampler.prepare");
                std::copy_n(logits.begin() + book * vocab, vocab, scores.begin());
                if (book < s.repetition_books && s.repetition_penalty > 1)
                {
                    std::vector<bool> seen(vocab);
                    for (int i = std::max(0, int(generated.size()) - s.repetition_window); i < int(generated.size());
                         ++i)
                    {
                        int id = generated[i][book];
                        if (id >= c.codebook_size || seen[id]) { continue; }
                        seen[id] = true;
                        scores[id] *= scores[id] > 0 ? 1 / s.repetition_penalty : s.repetition_penalty;
                    }
                }
                scores[c.pad] = -std::numeric_limits<float>::infinity();
                for (float& v : scores) { v /= std::max(s.temperature, 1e-8f); }
            }
            float floor = -std::numeric_limits<float>::infinity();
            if (s.top_k > 0 && s.top_k < vocab)
            {
                ZonosTiming::Span select("sampler.top_k");
                ranked.resize(s.top_k);
                std::partial_sort_copy(scores.begin(), scores.end(), ranked.begin(), ranked.end(),
                                       std::greater<float>());
                floor = ranked.back();
            }
            {
                ZonosTiming::Span filter("sampler.filter");
                const float max_score = *std::max_element(scores.begin(), scores.end());
                candidates.clear();
                float sum = 0;
                for (int id = 0; id < vocab; ++id)
                {
                    if (scores[id] < floor) { continue; }
                    float weight = std::exp(scores[id] - max_score);
                    if (!(weight > 0)) { continue; }
                    candidates.push_back({ id, scores[id], weight });
                    sum += weight;
                }
                // Top-k retains its cutoff ties. Top-p consumes tied scores in token id order.
                if (top_p)
                {
                    std::stable_sort(candidates.begin(), candidates.end(),
                                     [](const auto& a, const auto& b) { return a.logit > b.logit; });
                    float mass  = 0;
                    size_t keep = 0;
                    while (keep < candidates.size() && mass <= s.top_p * sum) { mass += candidates[keep++].weight; }
                    candidates.resize(keep);
                }
                std::erase_if(candidates, [&](const auto& c) { return c.weight < s.min_p; });
                if (top_p)
                {
                    std::sort(candidates.begin(), candidates.end(),
                              [](const auto& a, const auto& b) { return a.id < b.id; });
                }
            }
            {
                ZonosTiming::Span race("sampler.draw");
                if (candidates.size() == 1 && !random.uses_external_draws())
                {
                    row[book] = candidates.front().id;
                    random.discard(vocab);
                    continue;
                }
                float best = 0;
                int chosen = 0, next_id = 0;
                for (const auto& candidate : candidates)
                {
                    random.discard(candidate.id - next_id);
                    float ratio = candidate.weight / std::max(random.next(), std::numeric_limits<float>::min());
                    if (ratio > best)
                    {
                        best   = ratio;
                        chosen = candidate.id;
                    }
                    next_id = candidate.id + 1;
                }
                random.discard(vocab - next_id);
                row[book] = chosen;
            }
        }
        random.discard(size_t(c.books - active_books) * vocab);
        row.push_back(c.text_pad);
        return row;
    }

    std::vector<ZonosRow> ZonosSession::generate(const std::vector<ZonosRow>& prompt,
                                                 int silence_count,
                                                 const ZonosSampling& s,
                                                 uint32_t seed,
                                                 int budget,
                                                 const ZonosGraphCalls& run,
                                                 const std::function<bool()>& keep_running,
                                                 const std::function<float()>& exponential_draw,
                                                 ZonosOutput output) const
    {
        const auto& c = layout_;
        int n         = static_cast<int>(prompt.size());
        if (n < 1 || n >= c.capacity || silence_count < 0 || silence_count > n || budget < 1)
        {
            throw std::invalid_argument("Invalid generation length");
        }
        const int limit = std::min(budget, c.capacity - n);
        if (limit < c.books) { throw std::invalid_argument("Too few ZONOS generation rows for one audio frame"); }
        for (const auto& row : prompt)
        {
            if (row.size() != size_t(c.books + 1)) { throw std::invalid_argument("Invalid prompt row"); }
        }
        auto block = [&](int rows, int valid, int pos, const ZonosRow& input, bool project) {
            ZonosTiming::Span backbone("backbone");
            ZonosTiming::measure("backbone.begin", [&] { run.begin(rows, valid, pos, input); });
            for (int i = 0; i < int(c.mixers.size()); ++i)
            {
                ZonosTiming::measure("backbone.mixer", [&] { run.mixer(i, rows, valid, pos); });
                if (i == 0)
                {
                    ZonosTiming::measure("backbone.dense", [&] { run.dense(i, rows); });
                    continue;
                }
                int width = rows, count = valid;
                if (i + 1 == int(c.mixers.size()))
                {
                    if (!project) { break; }
                    width = count = 1;
                }
                auto routes = ZonosTiming::measure("backbone.router", [&] { return run.router(i, width, count); });
                if (routes.ids.size() != size_t(2 * count) || routes.weights.size() != routes.ids.size())
                {
                    throw std::runtime_error("Invalid route count");
                }
                std::vector<bool> used(c.experts);
                for (int e : routes.ids) { used.at(e) = true; }
                std::vector<int> selected;
                for (int e = 0; e < c.experts; ++e)
                {
                    if (used[e]) { selected.push_back(e); }
                }
                ZonosTiming::measure("backbone.experts", [&] { run.experts(i, width, selected, routes); });
                ZonosTiming::measure("backbone.combine", [&] { run.combine(i, width); });
            }
        };
        for (int pos = 0; pos < n; pos += c.group)
        {
            if (!keep_running()) { return {}; }
            int valid = std::min(n - pos, c.group);
            ZonosTiming::Step step("prefill", pos);
            block(c.group, valid, pos, {}, pos + valid == n);
        }
        SamplingRandom random(seed, exponential_draw);
        std::vector<ZonosRow> generated, pending;
        int start = std::max(0, silence_count - c.overlap), bound = c.capacity + c.books;
        int last      = limit - 1;
        bool saw_eos  = false,
             prefixed = std::any_of(prompt.back().begin(), prompt.back().end() - 1, [&](int v) { return v != c.pad; });
        std::deque<ZonosRow> history(prompt.begin() + n - silence_count + start, prompt.end());
        for (int i = 0; i <= last; ++i)
        {
            if (!keep_running()) { return generated; }
            ZonosTiming::Step step("decode", i);
            if (i) { block(1, 1, n + i - 1, generated.back(), true); }
            auto logits            = ZonosTiming::measure("backbone.logits", [&] { return run.logits(); });
            const int active_books = prefixed ? c.books : std::min(i + 1, c.books);
            auto row =
                ZonosTiming::measure("sampler", [&] { return sample(logits, c, s, generated, active_books, random); });
            int pos = silence_count + i;
            for (int j = 0; j < c.books; ++j)
            {
                if (row[j] == c.stop)
                {
                    bound = std::min(bound, pos - j);
                    if (!saw_eos)
                    {
                        last    = std::min(last, i + c.books);
                        saw_eos = true;
                    }
                }
            }
            generated.push_back(row);
            history.push_back(std::move(row));
            int end = std::min(pos - c.books + 2, bound);
            if (end > silence_count)
            {
                while (start < end)
                {
                    ZonosRow frame(c.books);
                    for (int j = 0; j < c.books; ++j)
                    {
                        frame[j] = history.at(j)[j];
                        if (frame[j] < 0 || frame[j] >= c.codebook_size)
                        {
                            throw std::runtime_error("Invalid completed codec frame");
                        }
                    }
                    pending.push_back(std::move(frame));
                    history.pop_front();
                    ++start;
                    if (pending.size() == ZacFramesPerChunk)
                    {
                        run.codec(pending);
                        pending.clear();
                    }
                }
            }
            // Even the most delayed codebook in the next row describes frame pos - books + 2.
            // Once this reaches the stop frame, further rows cannot change the audio.
            if (output == ZonosOutput::AudioOnly && saw_eos && end == bound) { break; }
        }
        if (start <= silence_count) { throw std::runtime_error("ZONOS ended without producing speech"); }
        // A stop in an earlier codebook can still need rows from the delayed codebooks.
        if (budget == ZonosModel::FullContext && (!saw_eos || start < bound))
        {
            throw std::invalid_argument("Speech exceeds the model context. Use a shorter input.");
        }
        if (!pending.empty()) { run.codec(pending); }
        run.flush();
        return generated;
    }
} // namespace simaai::llima
