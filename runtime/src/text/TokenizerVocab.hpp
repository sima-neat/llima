#pragma once
// The vocabulary size of the runtime's own tokenizers, kept off the installed Tokenizer class so that
// tokenizers implemented outside the runtime are not asked for it.
#include <cstddef>

#include "Tokenizer.hpp"

namespace simaai::llima
{

    // Number of token IDs, added tokens included, of a tokenizer from Tokenizer::from_hf_json or
    // Tokenizer::from_gguf. Throws std::invalid_argument for any other tokenizer.
    size_t get_vocab_size(const Tokenizer& tokenizer);

} // namespace simaai::llima
