#include "speech/ZonosSession.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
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

    static ZonosRow sample(const std::vector<float>& logits,
                           const ZonosLayout& c,
                           const ZonosSampling& s,
                           const std::vector<ZonosRow>& generated,
                           const std::function<float()>& draw)
    {
        const int vocab = c.pad + 1;
        if (logits.size() != size_t(vocab * c.books)) { throw std::runtime_error("Invalid audio logits"); }
        ZonosRow row;
        std::vector<float> scores(vocab);
        std::vector<int> order(vocab);
        for (int book = 0; book < c.books; ++book)
        {
            std::copy_n(logits.begin() + book * vocab, vocab, scores.begin());
            if (book < s.repetition_books && s.repetition_penalty > 1)
            {
                std::vector<bool> seen(vocab);
                for (int i = std::max(0, int(generated.size()) - s.repetition_window); i < int(generated.size()); ++i)
                {
                    int id = generated[i][book];
                    if (id >= c.codebook_size || seen[id]) { continue; }
                    seen[id] = true;
                    scores[id] *= scores[id] > 0 ? 1 / s.repetition_penalty : s.repetition_penalty;
                }
            }
            scores[c.pad] = -std::numeric_limits<float>::infinity();
            for (float& v : scores) { v /= std::max(s.temperature, 1e-8f); }
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
            float max_score = scores[order.front()];
            float floor =
                s.top_k > 0 && s.top_k < vocab ? scores[order[s.top_k - 1]] : -std::numeric_limits<float>::infinity();
            float sum = 0;
            for (float& v : scores)
            {
                v = v < floor ? 0 : std::exp(v - max_score);
                sum += v;
            }
            float mass = 0;
            for (int id : order)
            {
                float prob = scores[id];
                if ((s.top_p > 0 && s.top_p < 1 && mass > s.top_p * sum) || prob < s.min_p) { scores[id] = 0; }
                mass += prob;
            }
            float best = -1;
            int chosen = order.front();
            for (int id = 0; id < vocab; ++id)
            {
                float ratio = scores[id] / std::max(draw(), std::numeric_limits<float>::min());
                if (ratio > best)
                {
                    best   = ratio;
                    chosen = id;
                }
            }
            row.push_back(chosen);
        }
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
                                                 const std::function<float()>& exponential_draw) const
    {
        const auto& c = layout_;
        int n         = static_cast<int>(prompt.size());
        if (n < 1 || n >= c.capacity || silence_count < 0 || silence_count > n || budget < 1)
        {
            throw std::invalid_argument("Invalid generation length");
        }
        for (const auto& row : prompt)
        {
            if (row.size() != size_t(c.books + 1)) { throw std::invalid_argument("Invalid prompt row"); }
        }
        auto block = [&](int rows, int valid, int pos, const ZonosRow& input, bool project) {
            run.begin(rows, valid, pos, input);
            for (int i = 0; i < int(c.mixers.size()); ++i)
            {
                run.mixer(i, rows, valid, pos);
                if (i == 0)
                {
                    run.dense(i, rows);
                    continue;
                }
                int width = rows, count = valid;
                if (i + 1 == int(c.mixers.size()))
                {
                    if (!project) { break; }
                    width = count = 1;
                }
                auto routes = run.router(i, width, count);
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
                run.experts(i, width, selected, routes);
                run.combine(i, width);
            }
        };
        for (int pos = 0; pos < n; pos += c.group)
        {
            if (!keep_running()) { return {}; }
            int valid = std::min(n - pos, c.group);
            block(c.group, valid, pos, {}, pos + valid == n);
        }
        std::mt19937 rng(seed);
        std::exponential_distribution<float> exponential(1);
        std::function<float()> draw = exponential_draw;
        if (!draw)
        {
            draw = [&] {
                return exponential(rng);
            };
        }
        std::vector<ZonosRow> generated, pending;
        int start = std::max(0, silence_count - c.overlap), bound = c.capacity + c.books;
        int last      = std::min(budget, c.capacity - n) - 1;
        bool saw_eos  = false,
             prefixed = std::any_of(prompt.back().begin(), prompt.back().end() - 1, [&](int v) { return v != c.pad; });
        std::deque<ZonosRow> history(prompt.begin() + n - silence_count + start, prompt.end());
        int chunks = 0;
        auto emit  = [&](int count) {
            run.codec({ pending.begin(), pending.begin() + count });
            pending.erase(pending.begin(), pending.begin() + count);
            ++chunks;
        };
        for (int i = 0; i <= last; ++i)
        {
            if (!keep_running()) { return generated; }
            if (i) { block(1, 1, n + i - 1, generated.back(), true); }
            auto row = sample(run.logits(), c, s, generated, draw);
            if (!prefixed && i + 1 < c.books) { std::fill(row.begin() + i + 1, row.end() - 1, c.pad); }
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
                }
            }
            int width = chunks == 0 ? 1 : chunks == 1 ? 2 : 4;
            while (int(pending.size()) >= width)
            {
                emit(width);
                width = chunks == 1 ? 2 : 4;
            }
        }
        if (pending.size() >= 2) { emit(2); }
        if (!pending.empty()) { emit(1); }
        run.flush();
        return generated;
    }
} // namespace simaai::llima
