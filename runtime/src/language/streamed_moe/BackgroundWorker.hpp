#pragma once

// One persistent thread running one task at a time (the decode read-ahead prediction), so a layer
// does not pay for starting a thread.

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace simaai::llima
{

    class BackgroundWorker
    {
    public:

        BackgroundWorker() : thread_([this] { loop(); }) {}
        ~BackgroundWorker()
        {
            {
                std::lock_guard lock(mutex_);
                stop_ = true;
            }
            cv_.notify_all();
            thread_.join();
        }
        BackgroundWorker(const BackgroundWorker&)            = delete;
        BackgroundWorker& operator=(const BackgroundWorker&) = delete;

        // Runs task on the worker; the previous task must have been joined.
        void submit(std::function<void()> task)
        {
            {
                std::lock_guard lock(mutex_);
                if (busy_) { throw std::logic_error("BackgroundWorker: previous task not joined"); }
                task_ = std::move(task);
                busy_ = true;
            }
            cv_.notify_all();
        }
        // Waits for the submitted task, if any, and rethrows its exception.
        void join()
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return !busy_; });
            if (error_) { std::rethrow_exception(std::exchange(error_, nullptr)); }
        }

    private:

        void loop()
        {
            std::unique_lock lock(mutex_);
            for (;;)
            {
                cv_.wait(lock, [&] { return stop_ || (busy_ && task_); });
                if (stop_) { return; }
                auto task = std::move(task_);
                task_     = nullptr;
                lock.unlock();
                std::exception_ptr error;
                try
                {
                    task();
                }
                catch (...)
                {
                    error = std::current_exception();
                }
                lock.lock();
                error_ = error;
                busy_  = false;
                cv_.notify_all();
            }
        }

        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::function<void()> task_;
        std::exception_ptr error_;
        bool busy_ = false;
        bool stop_ = false;
        std::thread thread_;
    };

} // namespace simaai::llima
