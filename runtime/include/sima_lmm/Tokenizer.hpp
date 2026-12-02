#pragma once

#include <cstdint>
#include <filesystem>
#include <istream>
#include <limits>
#include <memory>
#include <string>
#include <vector>


namespace simaai::llima
{


    // Common text/token conversion interface for Hugging Face and GGUF backends.
    // Factories return an owning pointer to the selected implementation.
    class Tokenizer
    {
    public:

        virtual ~Tokenizer() = default;

        [[nodiscard]] virtual std::vector<uint32_t> Encode(
            const std::string& text,
            bool               add_special_tokens) const = 0;
        [[nodiscard]] virtual std::string Decode(
            const std::vector<uint32_t>& ids,
            bool                         skip_special_tokens) const                                         = 0;
        [[nodiscard]] virtual std::string IdToToken(uint32_t id) const              = 0;
        [[nodiscard]] virtual uint32_t    TokenToId(const std::string& token) const = 0;
        [[nodiscard]] virtual std::string GetChatTemplate() const { return ""; }
        [[nodiscard]] virtual std::string GetBosToken() const { return ""; }
        [[nodiscard]] virtual uint32_t    GetBosTokenId() const
        {
            return std::numeric_limits<uint32_t>::max();
        }
        [[nodiscard]] virtual std::string GetEosToken() const { return ""; }
        [[nodiscard]] virtual uint32_t    GetEosTokenId() const
        {
            return std::numeric_limits<uint32_t>::max();
        }

        static std::unique_ptr<Tokenizer> FromHfJson(
            const std::filesystem::path& tokenizer_json_file_name);

        // Same as from_hf_json, but reads the tokenizer.json blob from a byte
        // stream (the file seam's open_stream) instead of a path on disk.
        static std::unique_ptr<Tokenizer> FromHfJson(std::istream& tokenizer_json_stream);

        static std::unique_ptr<Tokenizer> FromGguf(const std::filesystem::path& gguf_file_name);
    };


} // namespace simaai::llima
