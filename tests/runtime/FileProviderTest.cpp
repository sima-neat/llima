// Unit test for the LLiMa file seam: FileProvider + DiskFileProvider.
//
// DiskFileProvider is the default provider. It must behave exactly like
// today's direct disk reads: names are relative to the model root and
// include the sub-folder ("devkit/x.json", "elf_files/y.elf"); get_path
// joins onto the root, open_stream opens a byte stream, and release is a
// no-op (nothing is deleted on the disk path).

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <istream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "FileProvider.hpp"
#include "WhisperModel.hpp"

namespace
{

    using simaai::llima::DiskFileProvider;
    using simaai::llima::FileProvider;

    int s_Failures = 0;

    void Expect(bool condition, const std::string& message)
    {
        if (condition)
        {
            return;
        }
        std::cerr << "FAIL: " << message << '\n';
        ++s_Failures;
    }

    std::string ReadAll(std::istream& in)
    {
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }

    void WriteFile(const std::filesystem::path& path, const std::string& bytes)
    {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    std::filesystem::path MakeTempDir()
    {
        std::string tmpl =
            (std::filesystem::temp_directory_path() / "llima_fp_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        if (made == nullptr)
        {
            throw std::runtime_error("mkdtemp failed");
        }
        return std::filesystem::path(made);
    }

    // A model layout on disk, exactly as LLiMa expects it today.
    struct TempModel
    {
        std::filesystem::path Root;
        TempModel() :
            Root(MakeTempDir())
        {
            WriteFile(Root / "devkit" / "vlm_config.json", R"({"model_type":"llama"})");
            // A .bin embedding with an embedded NUL byte to prove byte fidelity.
            WriteFile(Root / "devkit" / "embeddings.bin",
                      std::string("\x01\x00\x02\x03", 4));
            WriteFile(Root / "elf_files" / "model.elf", "FAKE-ELF-BYTES");
        }
        ~TempModel()
        {
            std::error_code ec;
            std::filesystem::remove_all(Root, ec);
        }
    };

    void TestGetPathJoinsRootAndRelativeName()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        const auto       elf = provider.GetPath("elf_files/model.elf");
        Expect(elf == model.Root / "elf_files" / "model.elf",
               "get_path must join the model root with the folder-qualified name");
        Expect(std::filesystem::is_regular_file(elf),
               "get_path must point at the real file that exists on disk");
    }

    void TestOpenStreamReturnsFileContents()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        auto             stream = provider.OpenStream("devkit/vlm_config.json");
        Expect(stream != nullptr, "open_stream must return a stream");
        Expect(ReadAll(*stream) == R"({"model_type":"llama"})",
               "open_stream must yield the exact file contents");
    }

    void TestOpenStreamPreservesBinaryBytes()
    {
        TempModel         model;
        DiskFileProvider  provider(model.Root);
        auto              stream = provider.OpenStream("devkit/embeddings.bin");
        const std::string expected("\x01\x00\x02\x03", 4);
        Expect(ReadAll(*stream) == expected,
               "open_stream must preserve raw bytes (including NUL) for .bin files");
    }

    void TestReleaseIsANoOpOnDisk()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        const auto       elf = provider.GetPath("elf_files/model.elf");
        provider.Release("elf_files/model.elf");
        Expect(std::filesystem::is_regular_file(elf),
               "release must not delete files on the disk provider");
    }

    void TestUsableThroughBaseInterface()
    {
        TempModel        model;
        DiskFileProvider concrete(model.Root);
        FileProvider&    provider = concrete;
        auto             stream   = provider.OpenStream("devkit/vlm_config.json");
        Expect(ReadAll(*stream) == R"({"model_type":"llama"})",
               "DiskFileProvider must work when called through FileProvider&");
    }

    void TestReserveReturnsPathWithoutRequiringFile()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        // reserve names a file that does NOT exist yet; it must still return the
        // path (define-time reservation must not require the bytes to be present).
        const auto p = provider.Reserve("elf_files/not_pulled_yet.elf");
        Expect(p == model.Root / "elf_files" / "not_pulled_yet.elf",
               "reserve must join root and name, like get_path, without fetching");
        Expect(!std::filesystem::exists(p),
               "reserve must not create or require the file on disk");
    }

    void TestReserveMatchesGetPathOnDisk()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        Expect(provider.Reserve("elf_files/model.elf") == provider.GetPath("elf_files/model.elf"),
               "on the disk provider reserve and get_path must be identical");
    }

    void TestFetchAndEvictAreNoOpsOnDisk()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        const auto       elf = provider.GetPath("elf_files/model.elf");
        provider.Fetch(elf); // must not throw, must not change the file
        Expect(std::filesystem::is_regular_file(elf),
               "fetch must be a no-op on disk (file already local)");
        provider.Evict(elf); // must NOT delete on the disk provider
        Expect(std::filesystem::is_regular_file(elf),
               "evict must not delete files on the disk provider");
    }

    void TestOpenStreamMissingFileThrows()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        bool             threw = false;
        try
        {
            provider.OpenStream("devkit/tokenizer.json");
        } // not in TempModel
        catch (const std::exception&)
        {
            threw = true;
        }
        Expect(threw, "open_stream of a missing file must throw, not return an empty stream");
    }

    void TestDiskDoesNotPullFiles()
    {
        TempModel        model;
        DiskFileProvider provider(model.Root);
        Expect(!provider.PullsFiles(),
               "disk provider must report pulls_files() == false (parallel load allowed)");
    }

    void TestProviderRootAliasIsRejected()
    {
        TempModel  model;
        const auto alias = model.Root / "alias";
        std::filesystem::create_directory_symlink(model.Root, alias);
        bool rejected = false;
        try
        {
            simaai::llima::WhisperModel probe(alias, std::make_shared<DiskFileProvider>(model.Root));
        }
        catch (const std::invalid_argument& e)
        {
            rejected = std::string(e.what()).find("FileProvider ELF location") != std::string::npos;
        }
        Expect(rejected, "provider root aliases must be rejected before model loading");
    }

    void TestWhisperPreprocessorDirectoryAndProvider()
    {
        TempModel         model;
        const auto        custom = model.Root / "custom preprocessing directory";
        const std::string config = R"({"mel_filters":[[0.0]]})";
        WriteFile(custom / "preprocessor_config.json", config);
        WriteFile(model.Root / "devkit/preprocessor_config.json", config);
        // The legacy overload reads the supplied directory, not parent/devkit.
        simaai::llima::WhisperPreprocessor from_directory(custom);
        simaai::llima::WhisperPreprocessor trailing_separator(custom.string() + "/");
        simaai::llima::WhisperPreprocessor from_provider(
            std::make_shared<DiskFileProvider>(model.Root));
    }

} // namespace

int main()
{
    try
    {
        TestGetPathJoinsRootAndRelativeName();
        TestOpenStreamReturnsFileContents();
        TestOpenStreamPreservesBinaryBytes();
        TestReleaseIsANoOpOnDisk();
        TestUsableThroughBaseInterface();
        TestReserveReturnsPathWithoutRequiringFile();
        TestReserveMatchesGetPathOnDisk();
        TestFetchAndEvictAreNoOpsOnDisk();
        TestOpenStreamMissingFileThrows();
        TestDiskDoesNotPullFiles();
        TestProviderRootAliasIsRejected();
        TestWhisperPreprocessorDirectoryAndProvider();
    }
    catch (const std::exception& e)
    {
        std::cerr << "FAIL: unexpected exception: " << e.what() << '\n';
        return 1;
    }

    if (s_Failures == 0)
    {
        std::cout << "file_provider_test: all checks passed\n";
        return 0;
    }
    std::cerr << "file_provider_test: " << s_Failures << " check(s) failed\n";
    return 1;
}
