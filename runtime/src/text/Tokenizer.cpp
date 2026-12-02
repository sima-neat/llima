#include "Tokenizer.hpp"

#include <fstream>
#include <iterator>
#include <stdexcept>

#include <fmt/format.h>
#include <llama.h>
#include <tokenizers_c.h>


namespace simaai::llima
{

    namespace
    {

        // Hugging Face tokenizer backed by tokenizers-cpp; owns its native tokenizer handle.
        // Supports explicit special-token handling; based on
        // https://github.com/mlc-ai/tokenizers-cpp/blob/main/src/huggingface_tokenizer.cc
        class HfTokenizer : public Tokenizer
        {
        public:

            explicit HfTokenizer(const std::filesystem::path& tokenizer_json_file_name)
            {
                auto          size = std::filesystem::file_size(tokenizer_json_file_name);
                std::string   blob(size, '\0');
                std::ifstream file(tokenizer_json_file_name, std::ios::binary);
                file.read(blob.data(), size);
                handle_ = tokenizers_new_from_str(blob.data(), blob.length());
            }
            explicit HfTokenizer(std::istream& tokenizer_json_stream)
            {
                std::string blob(
                    (std::istreambuf_iterator<char>(tokenizer_json_stream)),
                    std::istreambuf_iterator<char>());
                handle_ = tokenizers_new_from_str(blob.data(), blob.length());
            }
            HfTokenizer(const HfTokenizer& other) = delete;
            HfTokenizer(HfTokenizer&& other)      = delete;
            ~HfTokenizer() override
            {
                if (handle_ != nullptr)
                {
                    tokenizers_free(handle_);
                }
            }

            [[nodiscard]] std::vector<uint32_t> encode(
                const std::string& text,
                bool               add_special_tokens) const override
            {
                TokenizerEncodeResult result;
                tokenizers_encode(
                    handle_,
                    text.data(),
                    text.length(),
                    static_cast<int>(add_special_tokens),
                    &result);
                std::vector<uint32_t> ret(result.token_ids, result.token_ids + result.len);
                tokenizers_free_encode_results(&result, 1);
                return ret;
            }

            [[nodiscard]] std::string decode(
                const std::vector<uint32_t>& ids,
                bool                         skip_special_tokens) const override
            {
                tokenizers_decode(
                    handle_,
                    ids.data(),
                    ids.size(),
                    static_cast<int>(skip_special_tokens));
                const char* data;
                size_t      len;
                tokenizers_get_decode_str(handle_, &data, &len);
                return std::string(data, len);
            }

            [[nodiscard]] std::string id_to_token(uint32_t id) const override
            {
                const char* data;
                size_t      len;
                tokenizers_id_to_token(handle_, id, &data, &len);
                return std::string(data, len);
            }

            [[nodiscard]] uint32_t token_to_id(const std::string& token) const override
            {
                int32_t id;
                tokenizers_token_to_id(handle_, token.data(), token.length(), &id);
                if (id < 0)
                {
                    throw std::runtime_error(fmt::format("Unable to find the id for token={}", token));
                }
                return static_cast<uint32_t>(id);
            }

        private:

            TokenizerHandle handle_ { nullptr };
        };


        // Uses a vocabulary-only llama.cpp model for GGUF tokenization and owns that model.
        class GgufTokenizer : public Tokenizer
        {
        public:

            explicit GgufTokenizer(const std::filesystem::path& gguf_file_name)
            {
                llama_backend_init();
                auto params       = llama_model_default_params();
                params.vocab_only = true;
                model_            = llama_model_load_from_file(gguf_file_name.c_str(), params);
                vocab_            = llama_model_get_vocab(model_);
            }
            GgufTokenizer(const GgufTokenizer& other) = delete;
            GgufTokenizer(GgufTokenizer&& other)      = delete;
            ~GgufTokenizer() override
            {
                llama_model_free(model_);
                llama_backend_free();
            }

            [[nodiscard]] std::vector<uint32_t> encode(
                const std::string& text,
                bool               add_special_tokens) const override
            {
                // Find the number of tokens.
                const auto num_tokens = -llama_tokenize(
                    vocab_,
                    text.c_str(),
                    text.size(),
                    nullptr,
                    0,
                    add_special_tokens,
                    true);
                std::vector<uint32_t> tokens(num_tokens);
                const auto            rc = llama_tokenize(
                    vocab_,
                    text.c_str(),
                    text.size(),
                    reinterpret_cast<llama_token*>(tokens.data()),
                    tokens.size(),
                    add_special_tokens,
                    true);
                if (rc < 0)
                {
                    throw std::runtime_error("Failed to tokenize: " + text);
                }
                return tokens;
            }

            [[nodiscard]] std::string decode(
                const std::vector<uint32_t>& ids,
                bool                         skip_special_tokens) const override
            {
                std::string text;
                for (const auto id : ids)
                {
                    char buf[128];
                    int  n = llama_token_to_piece(vocab_, id, buf, sizeof(buf), 0, !skip_special_tokens);
                    if (n < 0)
                    {
                        throw std::runtime_error(
                            "Failed to convert token to piece: " + std::to_string(id));
                    }
                    text += std::string(buf, n);
                }
                return text;
            }

            [[nodiscard]] std::string id_to_token(uint32_t id) const override
            {
                char buf[128];
                int  n = llama_token_to_piece(vocab_, id, buf, sizeof(buf), 0, true);
                if (n < 0)
                {
                    throw std::runtime_error("Failed to convert token to piece: " + std::to_string(id));
                }
                return std::string(buf, n);
            }

            [[nodiscard]] uint32_t token_to_id(const std::string& token) const override
            {
                int n = llama_tokenize(vocab_, token.c_str(), token.size(), nullptr, 0, false, true);
                if (n != -1)
                {
                    throw std::runtime_error("Failed to convert " + token + " to an id");
                }
                int32_t id;
                llama_tokenize(vocab_, token.c_str(), token.size(), &id, 1, false, true);
                if (id < 0)
                {
                    throw std::runtime_error(fmt::format("Unable to find the id for token={}", token));
                }
                return static_cast<uint32_t>(id);
            }

            [[nodiscard]] std::string get_chat_template() const override
            {
                auto chat_template_str_ptr = llama_model_chat_template(model_, nullptr);
                if (!chat_template_str_ptr)
                {
                    throw std::runtime_error("Cannot find the chat template from gguf file.");
                }
                return std::string(chat_template_str_ptr);
            }

            [[nodiscard]] std::string get_bos_token() const override
            {
                return id_to_token(get_bos_token_id());
            }

            [[nodiscard]] uint32_t get_bos_token_id() const override
            {
                return static_cast<uint32_t>(llama_vocab_bos(vocab_));
            }

            [[nodiscard]] std::string get_eos_token() const override
            {
                return id_to_token(get_eos_token_id());
            }

            [[nodiscard]] uint32_t get_eos_token_id() const override
            {
                return static_cast<uint32_t>(llama_vocab_eos(vocab_));
            }

        private:

            llama_model*       model_;
            const llama_vocab* vocab_;
        };

    } // namespace

    std::unique_ptr<Tokenizer> Tokenizer::from_hf_json(
        const std::filesystem::path& tokenizer_json_file_name)
    {
        return std::make_unique<HfTokenizer>(tokenizer_json_file_name);
    }

    std::unique_ptr<Tokenizer> Tokenizer::from_hf_json(std::istream& tokenizer_json_stream)
    {
        return std::make_unique<HfTokenizer>(tokenizer_json_stream);
    }

    std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const std::filesystem::path& gguf_file_name)
    {
        return std::make_unique<GgufTokenizer>(gguf_file_name);
    }

} // namespace simaai::llima
