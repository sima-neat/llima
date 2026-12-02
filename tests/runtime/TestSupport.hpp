#pragma once

// Assertion helpers shared by the runtime tests. Standard library only, so the standalone host
// tests can use them too; RuntimeTestUtils.hpp holds the helpers that need the runtime.

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace simaai::llima::test
{

    // Hard check: throws std::runtime_error(message) when ok is false.
    inline void require(bool ok, std::string_view message)
    {
        if (!ok)
        {
            throw std::runtime_error(std::string(message));
        }
    }

    // Whether fn throws T_Error. Any other exception propagates.
    template <class T_Error = std::exception, class T_Fn>
    bool throws(T_Fn&& fn)
    {
        try
        {
            std::forward<T_Fn>(fn)();
        }
        catch (const T_Error&)
        {
            return true;
        }
        return false;
    }

    template <class T_Error = std::exception, class T_Fn>
    void require_throws(T_Fn&& fn, std::string_view message)
    {
        require(throws<T_Error>(std::forward<T_Fn>(fn)), message);
    }

    namespace detail
    {
        inline int s_expect_failures = 0;
    } // namespace detail

    // Soft check: reports the failure and lets the test continue. FinishExpectations() turns the
    // failures into the exit code.
    inline void expect(bool ok, std::string_view message)
    {
        if (!ok)
        {
            std::cerr << "FAIL: " << message << '\n';
            ++detail::s_expect_failures;
        }
    }

    template <class T_Error = std::exception, class T_Fn>
    void expect_throws(T_Fn&& fn, std::string_view message)
    {
        expect(throws<T_Error>(std::forward<T_Fn>(fn)), message);
    }

    // Prints the suite's result and returns the process exit code.
    inline int finish_expectations(std::string_view suite)
    {
        if (detail::s_expect_failures == 0)
        {
            std::cout << suite << " passed\n";
            return 0;
        }
        std::cerr << suite << ": " << detail::s_expect_failures << " check(s) failed\n";
        return 1;
    }

} // namespace simaai::llima::test
