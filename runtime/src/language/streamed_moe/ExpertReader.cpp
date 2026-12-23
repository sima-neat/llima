#include "language/streamed_moe/ExpertReader.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace simaai::llima
{

    ExpertReader::ExpertReader(FetchFunction fetch,
                               uint32_t threads,
                               uint32_t records_per_request,
                               DoneFunction on_done,
                               uint32_t max_parts) :
        fetch_(std::move(fetch)), on_done_(std::move(on_done)),
        records_per_request_(std::max<uint32_t>(records_per_request, 1)), max_parts_(std::max<uint32_t>(max_parts, 1))
    {
        for (uint32_t t = 0; t < std::max<uint32_t>(threads, 1); ++t)
        {
            threads_.emplace_back([this] { run_worker(); });
        }
    }

    ExpertReader::~ExpertReader()
    {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        work_ready_.notify_all();
        for (auto& thread : threads_) { thread.join(); }
    }

    void ExpertReader::start(std::span<const Request> requests)
    {
        if (requests.empty()) { return; }
        std::lock_guard lock(mutex_);
        if (remaining_ != 0) { throw std::logic_error("ExpertReader: previous batch still running"); }
        batch_ = requests;
        // Split records only when there are fewer records than threads to keep busy.
        const size_t threads = threads_.size();
        parts_ =
            requests.size() >= threads ?
                1 :
                static_cast<uint32_t>(std::min<size_t>(max_parts_, (threads + requests.size() - 1) / requests.size()));
        num_items_ = parts_ == 1 ? (requests.size() + records_per_request_ - 1) / records_per_request_ :
                                   requests.size() * parts_;
        next_      = 0;
        remaining_ = requests.size();
        parts_left_.assign(requests.size(), parts_);
        failed_.assign(requests.size(), 0);
        landed_.assign(requests.size(), false);
        error_.clear();
        ++generation_;
        work_ready_.notify_all();
    }

    void ExpertReader::wait()
    {
        std::unique_lock lock(mutex_);
        work_done_.wait(lock, [&] { return remaining_ == 0; });
        if (!error_.empty()) { throw std::runtime_error(error_); }
    }

    void ExpertReader::wait_quietly()
    {
        std::unique_lock lock(mutex_);
        work_done_.wait(lock, [&] { return remaining_ == 0; });
    }

    void ExpertReader::wait_for(size_t index)
    {
        std::unique_lock lock(mutex_);
        if (index >= landed_.size()) { throw std::out_of_range("ExpertReader::wait_for: no such request"); }
        work_done_.wait(lock, [&] { return landed_[index]; });
        if (failed_[index]) { throw std::runtime_error(error_); }
    }

    void ExpertReader::run_worker()
    {
        uint64_t seen = 0;
        std::unique_lock lock(mutex_);
        for (;;)
        {
            work_ready_.wait(lock, [&] { return stop_ || (generation_ != seen && next_ < num_items_); });
            if (stop_) { return; }
            const size_t item = next_++;
            if (next_ >= num_items_) { seen = generation_; }
            const uint32_t parts = parts_;
            const size_t begin   = parts == 1 ? item * records_per_request_ : item / parts;
            const size_t end     = parts == 1 ? std::min(batch_.size(), begin + records_per_request_) : begin + 1;
            const uint32_t part  = parts == 1 ? 0 : static_cast<uint32_t>(item % parts);
            const auto requests  = batch_.subspan(begin, end - begin);
            const bool urgent    = urgent_;
            lock.unlock();
            std::string error;
            try
            {
                fetch_(requests, part, parts, urgent);
            }
            catch (const std::exception& e)
            {
                error = e.what();
            }
            lock.lock();
            // A run of whole records completes together; a part completes its record with the last part.
            bool complete = false;
            bool failed   = !error.empty();
            for (size_t i = begin; i < end; ++i)
            {
                if (!error.empty()) { failed_[i] = 1; }
                complete = --parts_left_[i] == 0;
                failed   = failed || failed_[i] != 0;
            }
            if (!error.empty() && error_.empty()) { error_ = error; }
            if (complete && on_done_)
            {
                lock.unlock();
                std::string done_error;
                for (const auto& request : requests)
                {
                    try
                    {
                        on_done_(request, !failed);
                    }
                    catch (const std::exception& e)
                    {
                        done_error = e.what();
                    }
                }
                lock.lock();
                if (!done_error.empty())
                {
                    for (size_t i = begin; i < end; ++i) { failed_[i] = 1; }
                    if (error_.empty()) { error_ = done_error; }
                }
            }
            if (complete)
            {
                for (size_t i = begin; i < end; ++i) { landed_[i] = true; }
                remaining_ -= end - begin;
            }
            if (complete || !error.empty()) { work_done_.notify_all(); }
        }
    }

} // namespace simaai::llima
