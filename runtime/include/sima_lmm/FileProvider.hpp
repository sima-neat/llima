#pragma once

#include <filesystem>
#include <istream>
#include <memory>
#include <string_view>


namespace simaai::llima
{

    // Model assets use root-relative names, e.g. "devkit/vlm_config.json".
    // get_path() supplies a local file for path-based readers; open_stream()
    // supplies a byte stream. release() permits removal of a fetched temporary file.
    class FileProvider
    {
    public:

        virtual ~FileProvider() = default;

        virtual std::filesystem::path         GetPath(std::string_view name)    = 0;
        virtual std::unique_ptr<std::istream> OpenStream(std::string_view name) = 0;
        virtual void                          Release(std::string_view name) { (void) name; }

        // Probe optional assets. Deferred providers must distinguish missing
        // files from transfer errors; required reads must fail when unavailable.
        virtual bool Exists(std::string_view name)
        {
            return std::filesystem::exists(GetPath(name));
        }

        // Name a path without fetching it. Deferred providers must override this.
        // reserve("elf_files") must match the constructor's model_path/elf_files.
        virtual std::filesystem::path Reserve(std::string_view name)
        {
            return GetPath(name);
        }

        // Load-time hooks using paths returned by reserve()/get_path().
        // Disk providers retain files; deferred providers fetch and evict them.
        virtual void Fetch(const std::filesystem::path& path) { (void) path; }
        virtual void Evict(const std::filesystem::path& path) { (void) path; }

        // Deferred assets require serial fetch -> MLA load -> evict.
        [[nodiscard]] virtual bool PullsFiles() const { return false; }
    };

    // Local or NFS-backed assets; release(), fetch(), and evict() are no-ops.
    class DiskFileProvider : public FileProvider
    {
    public:

        explicit DiskFileProvider(std::filesystem::path root);

        std::filesystem::path         GetPath(std::string_view name) override;
        std::unique_ptr<std::istream> OpenStream(std::string_view name) override;

    private:

        std::filesystem::path m_Root;
    };

} // namespace simaai::llima
