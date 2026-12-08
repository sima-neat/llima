#ifndef _SIMA_LLIMA_IMAGE_EMBEDDING_CACHE_
#define _SIMA_LLIMA_IMAGE_EMBEDDING_CACHE_

#include <cstdint>
#include <filesystem>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

namespace simaai {
namespace llima {

// Vision embeddings of image files, kept so that a later chat showing the same file skips its
// preprocessing and vision encoder (Alpamayo2-Edge: camera frames recur across plans, and the
// frames older than a plan's t0 can be encoded as they arrive). An entry holds, for each vision
// output (embeddings, their scales, deepstack features), the bytes the vision model wrote into
// the language model's input buffers. The least recently used entries are evicted first.
class ImageEmbeddingCache {
    public:
        struct Entry {
            size_t resolution_idx = 0;
            std::map<uint8_t, std::vector<uint8_t>> outputs;
            // After image token merging, the grid cells of the kept tokens (ImageTokenLayout).
            std::vector<uint16_t> cells = {};
        };

        // Identifies an image file by its path, size and modification time, so that a rewritten
        // file is encoded again. nullopt if the file does not exist.
        static std::optional<std::string> key_of(const std::filesystem::path& file) {
            std::error_code error;
            const auto path = std::filesystem::canonical(file, error);
            if (error)
                return std::nullopt;
            const auto size = std::filesystem::file_size(path, error);
            if (error)
                return std::nullopt;
            const auto time = std::filesystem::last_write_time(path, error);
            if (error)
                return std::nullopt;
            return fmt::format(
                "{}|{}|{}", path.string(), size, time.time_since_epoch().count()
            );
        }

        explicit ImageEmbeddingCache(size_t capacity = 0) : _capacity(capacity) {}

        size_t capacity() const { return _capacity; }
        size_t size() const { return _entries.size(); }

        // 0 disables the cache and drops every entry.
        void set_capacity(size_t capacity) {
            _capacity = capacity;
            _evict();
        }

        // The entry for key, which becomes the most recently used; nullptr if not cached.
        const Entry* find(const std::string& key) {
            const auto it = _index.find(key);
            if (it == _index.end())
                return nullptr;
            _entries.splice(_entries.begin(), _entries, it->second);
            return &it->second->second;
        }

        void insert(std::string key, Entry entry) {
            if (_capacity == 0)
                return;
            if (const auto it = _index.find(key); it != _index.end()) {
                _entries.erase(it->second);
                _index.erase(it);
            }
            _entries.emplace_front(std::move(key), std::move(entry));
            _index.emplace(_entries.front().first, _entries.begin());
            _evict();
        }

        void clear() {
            _entries.clear();
            _index.clear();
        }

    private:
        void _evict() {
            while (_entries.size() > _capacity) {
                _index.erase(_entries.back().first);
                _entries.pop_back();
            }
        }

        size_t _capacity;
        std::list<std::pair<std::string, Entry>> _entries;  // Most recently used first.
        std::unordered_map<std::string, std::list<std::pair<std::string, Entry>>::iterator> _index;
};

}
}

#endif
