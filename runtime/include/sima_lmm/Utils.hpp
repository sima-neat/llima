
#pragma once

#include <algorithm>
#if defined(__aarch64__)
    #include <arm_neon.h>
#endif
#include <cctype>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <optional>
#include <ranges>
#include <ratio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <spdlog/spdlog.h>


// Performance profiling code insertion with switch to turn on/off.
#ifndef SIMA_PERF_PROFILE
    #define SIMA_PERF_PROFILE 0
#endif

// Make the symbol to be visible by other users of the .so file.


namespace simaai::llima
{

    // Measures elapsed time from Start(). Stop() returns seconds unless a unit is supplied.
    class ChronoTimer
    {
    public:

        explicit ChronoTimer(bool start_now = false)
        {
            if (start_now)
            {
                start();
            }
            else
            {
                begin_ = {};
            }
        };
        void start() { begin_ = std::chrono::steady_clock::now(); };

        template <typename T_Type = std::ratio<1, 1>>
        double stop(bool restart = false)
        {
            auto   end      = std::chrono::steady_clock::now();
            double duration = std::chrono::duration<double, T_Type>(end - begin_).count();
            if (SIMA_PERF_PROFILE)
            {
                if constexpr (std::is_same_v<T_Type, std::ratio<1, 1>>)
                {
                    spdlog::info("[PERF PROFILE] Duration: {:.5f}s", duration);
                }
            }
            if (restart)
            {
                begin_ = end;
            }
            return duration;
        };

    private:

        std::chrono::steady_clock::time_point begin_;
    };


    // Useful size/dimension calculation functions.
    inline constexpr int MlaRowSize = 16;

    inline auto ceil_div(std::integral auto x, std::integral auto y)
    {
        return (x + y - 1) / y;
    }
    inline auto round_up_to(std::integral auto x, std::integral auto y)
    {
        return ceil_div(x, y) * y;
    }
    inline auto round_up_to_row(std::integral auto x)
    {
        return round_up_to(x, MlaRowSize);
    }


    // Return {maximum value, lowest index containing it}. Modalix always takes the
    // AArch64 path; the scalar fallback keeps host-side builds usable.
    inline std::pair<float, uint32_t> argmax_bf16(
        const Eigen::bfloat16* values,
        uint32_t               size)
    {
        if (size == 0)
        {
            throw std::invalid_argument("argmax_bf16 requires at least one value");
        }

        const float first = static_cast<float>(values[0]);
#if defined(__aarch64__)
        float32x4_t best_lo   = vdupq_n_f32(first);
        float32x4_t best_hi   = best_lo;
        uint32x4_t  index_lo  = vdupq_n_u32(0);
        uint32x4_t  index_hi  = index_lo;
        uint32x4_t  positions = { 0, 1, 2, 3 };
        uint32_t    i         = 0;
        for (; size - i >= 8; i += 8)
        {
            uint16x8_t bits;
            std::memcpy(&bits, values + i, sizeof(bits));
            const float32x4_t lo = vreinterpretq_f32_u32(
                vshll_n_u16(vget_low_u16(bits), 16));
            const float32x4_t hi = vreinterpretq_f32_u32(
                vshll_n_u16(vget_high_u16(bits), 16));
            const uint32x4_t replace_lo = vcgtq_f32(lo, best_lo);
            const uint32x4_t replace_hi = vcgtq_f32(hi, best_hi);
            best_lo                     = vbslq_f32(replace_lo, lo, best_lo);
            best_hi                     = vbslq_f32(replace_hi, hi, best_hi);
            index_lo                    = vbslq_u32(replace_lo, positions, index_lo);
            index_hi                    = vbslq_u32(
                replace_hi,
                vaddq_u32(positions, vdupq_n_u32(4)),
                index_hi);
            positions = vaddq_u32(positions, vdupq_n_u32(8));
        }

        float    maxima[8];
        uint32_t indices[8];
        vst1q_f32(maxima, best_lo);
        vst1q_f32(maxima + 4, best_hi);
        vst1q_u32(indices, index_lo);
        vst1q_u32(indices + 4, index_hi);
        float    best  = first;
        uint32_t index = 0;
        for (uint32_t lane = 0; lane < 8; ++lane)
        {
            if (maxima[lane] > best
                || (maxima[lane] == best && indices[lane] < index))
            {
                best  = maxima[lane];
                index = indices[lane];
            }
        }
        for (; i < size; ++i)
        {
            const float value = static_cast<float>(values[i]);
            if (value > best)
            {
                best  = value;
                index = i;
            }
        }
        return { best, index };
#else
        float    best  = first;
        uint32_t index = 0;
        for (uint32_t i = 1; i < size; ++i)
        {
            const float value = static_cast<float>(values[i]);
            if (value > best)
            {
                best  = value;
                index = i;
            }
        }
        return { best, index };
#endif
    }


    inline std::string trim(std::string in)
    {
        auto is_space = [](unsigned char c) {
            return std::isspace(c);
        };

        auto view = in
                    | std::views::drop_while(is_space)
                    | std::views::reverse
                    | std::views::drop_while(is_space)
                    | std::views::reverse;
        return { view.begin(), view.end() };
    }


    std::vector<uint8_t> decode_base64(std::string_view base64_data);


    inline size_t count_regular_files(const std::filesystem::path& dir_path)
    {
        auto it = std::filesystem::directory_iterator(dir_path);
        return std::count_if(std::filesystem::begin(it), std::filesystem::end(it), [](const auto& entry) {
            return entry.is_regular_file();
        });
    }


    inline bool get_env_flag(const std::string& name, bool default_value = false)
    {
        auto var_ptr = std::getenv(name.c_str());
        if (var_ptr == nullptr)
        {
            return default_value;
        }
        auto var = std::strcmp(var_ptr, "true") == 0 || std::strcmp(var_ptr, "1") == 0;

        if (var)
        {
            auto msg = fmt::format("{}: {}", name, var);
            spdlog::info(msg);
            std::cout << msg << '\n'
                      << std::flush;
        }
        return var;
    }


    inline std::string get_env_string(const std::string& name, std::string default_value = "")
    {
        auto var_ptr = std::getenv(name.c_str());
        if (var_ptr == nullptr)
        {
            return default_value;
        }
        std::string var(var_ptr);
        if (!var.empty())
        {
            auto msg = fmt::format("{}: {}", name, var);
            spdlog::info(msg);
            std::cout << msg << '\n'
                      << std::flush;
        }
        return var;
    }


    // Clone of the "llima" logger named after a component, or the default logger without one.
    inline std::shared_ptr<spdlog::logger> make_component_logger(std::string name)
    {
        auto llima_logger = spdlog::get("llima");
        return llima_logger ? llima_logger->clone(std::move(name)) : spdlog::default_logger();
    }


    extern std::optional<std::filesystem::path> s_sample_image_file_name;
    extern std::optional<std::filesystem::path> s_sample_audio_file_name;

    void set_sample_image_file_name(const std::filesystem::path& file_name);
    void set_sample_audio_file_name(const std::filesystem::path& file_name);


    // Top values and their original column indices, grouped by input row.
    template <typename T_Type>
    struct TopKResult
    {
        std::vector<std::vector<T_Type>>  values;
        std::vector<std::vector<int32_t>> indices;
    };

    // Portable batched top-K. Heap-based single-row body + OMP across rows. Returns
    // (indices, values) per row, sorted descending. k must be in [1, 32].
    template <typename T_Type>
    TopKResult<T_Type> top_k(const T_Type* input, size_t rows, size_t cols, int k)
    {
        if (k < 1 || k > 32)
        {
            throw std::runtime_error(
                "topk: k out of supported range [1, 32]");
        }
        TopKResult<T_Type> result;
        result.values.resize(rows);
        result.indices.resize(rows);

#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rows; ++i)
        {
            const T_Type* row = input + i * cols;

            T_Type  heap_vals[32];
            int32_t heap_idx[32];

            for (int j = 0; j < k; ++j)
            {
                heap_vals[j] = row[j];
                heap_idx[j]  = j;
            }

            auto sift_down = [&](int root) {
                while (2 * root + 1 < k)
                {
                    int child = 2 * root + 1;
                    if (child + 1 < k && heap_vals[child] > heap_vals[child + 1])
                    {
                        child++;
                    }
                    if (!(heap_vals[root] > heap_vals[child]))
                    {
                        return;
                    }
                    T_Type tv        = heap_vals[root];
                    heap_vals[root]  = heap_vals[child];
                    heap_vals[child] = tv;
                    int32_t ti       = heap_idx[root];
                    heap_idx[root]   = heap_idx[child];
                    heap_idx[child]  = ti;
                    root             = child;
                }
            };
            for (int j = k / 2 - 1; j >= 0; --j)
            {
                sift_down(j);
            }

            for (size_t j = static_cast<size_t>(k); j < cols; ++j)
            {
                if (row[j] > heap_vals[0])
                {
                    heap_vals[0] = row[j];
                    heap_idx[0]  = static_cast<int32_t>(j);
                    sift_down(0);
                }
            }

            result.values[i].resize(k);
            result.indices[i].resize(k);
            for (int a = 0; a < k; ++a)
            {
                int max_i = a;
                for (int b = a + 1; b < k; ++b)
                {
                    if (heap_vals[b] > heap_vals[max_i])
                    {
                        max_i = b;
                    }
                }
                result.values[i][a]  = heap_vals[max_i];
                result.indices[i][a] = heap_idx[max_i];
                heap_vals[max_i]     = heap_vals[a];
                heap_idx[max_i]      = heap_idx[a];
            }
        }
        return result;
    }

    // Log-softmax over `n` values (converted to float). Returns a fresh vector of length n.
    // Numerically stable via the standard max-subtraction trick.
    template <typename T_Type>
    inline std::vector<float> log_softmax(const T_Type* values, size_t n)
    {
        float max_v = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i)
        {
            max_v = std::max(max_v, static_cast<float>(values[i]));
        }
        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i)
        {
            sum += std::exp(static_cast<float>(values[i]) - max_v);
        }
        const float        log_sum = std::log(sum) + max_v;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i)
        {
            out[i] = static_cast<float>(values[i]) - log_sum;
        }
        return out;
    }

    // Pre-warm OMP + heap paths by running topk on tiny dummy data. Safe to call multiple
    // times — only the first call pays the libgomp init cost.
    inline void warmup_omp()
    {
        float dummy[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        (void) top_k<float>(dummy, 1, 8, 1);
    }


} // namespace simaai::llima
