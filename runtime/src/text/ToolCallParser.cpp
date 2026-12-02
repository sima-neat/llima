#include "ToolCallParser.hpp"

#include "Tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <initializer_list>
#include <regex>
#include <stdexcept>


namespace simaai::llima
{
    namespace
    {

        std::string_view trim_left_view(std::string_view text)
        {
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0)
            {
                text.remove_prefix(1);
            }
            return text;
        }

        std::string_view trim_view(std::string_view text)
        {
            text = trim_left_view(text);
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0)
            {
                text.remove_suffix(1);
            }
            return text;
        }

        bool is_prefix_of(std::string_view prefix, std::string_view text)
        {
            return prefix.size() <= text.size() && text.substr(0, prefix.size()) == prefix;
        }

        enum class JsonPrefixMatch
        {
            Complete,
            Incomplete,
            Mismatch
        };

        JsonPrefixMatch match_json_prefix(
            std::string_view                        text,
            std::initializer_list<std::string_view> tokens)
        {
            for (const auto token : tokens)
            {
                text = trim_left_view(text);
                if (text.size() < token.size())
                {
                    return is_prefix_of(text, token) ? JsonPrefixMatch::Incomplete : JsonPrefixMatch::Mismatch;
                }
                if (!is_prefix_of(token, text))
                {
                    return JsonPrefixMatch::Mismatch;
                }
                text.remove_prefix(token.size());
            }
            return JsonPrefixMatch::Complete;
        }

        constexpr std::string_view GptossMessage        = "<|message|>";
        constexpr std::string_view GptossCall           = "<|call|>";
        constexpr std::string_view LfmOpen              = "<|tool_call_start|>";
        constexpr std::string_view LfmClose             = "<|tool_call_end|>";
        constexpr std::string_view GemmaOpen            = "<|tool_call>";
        constexpr std::string_view GemmaClose           = "<tool_call|>";
        constexpr std::string_view GemmaCall            = "call:";
        constexpr std::string_view GemmaQuote           = R"(<|"|>)";
        constexpr std::string_view MistralPrefix        = "[TOOL_CALLS]";
        constexpr std::string_view QwenOpen             = "<tool_call>";
        constexpr std::string_view QwenClose            = "</tool_call>";
        constexpr std::string_view Qwen35FunctionOpen   = "<function=";
        constexpr std::string_view Qwen35FunctionClose  = "</function>";
        constexpr std::string_view Qwen35ParameterOpen  = "<parameter=";
        constexpr std::string_view Qwen35ParameterClose = "</parameter>";

        nlohmann::json build_tool_call_entry(
            const nlohmann::ordered_json&   parsed,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            if (!parsed.is_object() || !parsed.contains("name") || !parsed["name"].is_string())
            {
                return nullptr;
            }

            const auto name = parsed["name"].get<std::string>();
            if (name.empty())
            {
                return nullptr;
            }
            if (allowed_tool_names != nullptr && std::find(allowed_tool_names->begin(), allowed_tool_names->end(), name) == allowed_tool_names->end())
            {
                return nullptr;
            }

            const nlohmann::ordered_json* raw_args = nullptr;
            if (parsed.contains("arguments"))
            {
                raw_args = &parsed["arguments"];
            }
            else if (parsed.contains("parameters"))
            {
                raw_args = &parsed["parameters"];
            }
            if (raw_args == nullptr)
            {
                return nullptr;
            }

            nlohmann::ordered_json args;
            if (raw_args->is_object())
            {
                args = *raw_args;
            }
            else if (raw_args->is_string())
            {
                args = nlohmann::ordered_json::parse(raw_args->get<std::string>());
                if (!args.is_object())
                {
                    return nullptr;
                }
            }
            else
            {
                return nullptr;
            }

            std::string id = parsed.contains("id") && parsed["id"].is_string() ? parsed["id"].get<std::string>() : std::to_string(std::time(nullptr)).substr(2) + std::to_string(id_counter++ % 10);

            return {
                { "id", id },
                { "type", "function" },
                { "function", { { "name", name }, { "arguments", args.dump() } } }
            };
        }

        size_t find_matching_brace(
            std::string_view text,
            size_t           start,
            std::string_view quote_marker = {})
        {
            if (start >= text.size() || text[start] != '{')
            {
                return std::string_view::npos;
            }

            int  depth            = 0;
            bool in_string        = false;
            bool in_marker_string = false;
            bool escaped          = false;
            for (size_t idx = start; idx < text.size(); ++idx)
            {
                if (!in_string && !quote_marker.empty() && text.substr(idx).starts_with(quote_marker))
                {
                    in_marker_string = !in_marker_string;
                    idx += quote_marker.size() - 1;
                    continue;
                }
                if (in_marker_string)
                {
                    continue;
                }

                const char current = text[idx];
                if (in_string)
                {
                    if (escaped)
                    {
                        escaped = false;
                    }
                    else if (current == '\\')
                    {
                        escaped = true;
                    }
                    else if (current == '"')
                    {
                        in_string = false;
                    }
                    continue;
                }

                if (current == '"')
                {
                    in_string = true;
                }
                else if (current == '{')
                {
                    ++depth;
                }
                else if (current == '}')
                {
                    --depth;
                    if (depth == 0)
                    {
                        return idx;
                    }
                    if (depth < 0)
                    {
                        return std::string_view::npos;
                    }
                }
            }
            return std::string_view::npos;
        }

        std::string convert_gemma4_bare_to_json(const std::string& text)
        {
            static const std::regex QuoteMarker(R"(<\|"\|>)");
            static const std::regex UnquotedKey(
                R"(([{,]\s*)([^{}\[\],:"]*?[^{}\[\],:\s"])\s*:)");
            static const std::regex UnquotedVal(R"(:\s*([^{}\[\]",\s][^{}\[\]",]*))");
            std::string             protected_text;
            bool                    in_marker_string = false;
            for (size_t pos = 0; pos < text.size();)
            {
                if (text.substr(pos).starts_with(GemmaQuote))
                {
                    in_marker_string = !in_marker_string;
                    protected_text.append(GemmaQuote.data(), GemmaQuote.size());
                    pos += GemmaQuote.size();
                }
                else
                {
                    protected_text += in_marker_string && text[pos] == ':' ? "\\u003a" :
                                                                             std::string(1, text[pos]);
                    ++pos;
                }
            }
            std::string normalized_quotes = std::regex_replace(protected_text, QuoteMarker, "\"");
            std::string with_quoted_keys  = std::regex_replace(
                normalized_quotes,
                UnquotedKey,
                "$1\"$2\":");

            std::string result;
            size_t      previous = 0;
            for (std::sregex_iterator it(with_quoted_keys.begin(), with_quoted_keys.end(), UnquotedVal), end;
                 it != end;
                 ++it)
            {
                const auto& match     = *it;
                const auto  match_pos = static_cast<size_t>(match.position());
                const auto  value_pos = static_cast<size_t>(match.position(1) - match.position());
                const auto  raw_value = match.str(1);
                const auto  value     = trim_view(raw_value);

                result.append(with_quoted_keys, previous, match_pos - previous);
                result.append(match.str(), 0, value_pos);
                const auto parsed = nlohmann::json::parse(std::string(value), nullptr, false);
                result += parsed.is_discarded() ? nlohmann::json(std::string(value)).dump() : std::string(value);
                result += raw_value.substr(value.size());
                previous = match_pos + static_cast<size_t>(match.length());
            }
            result.append(with_quoted_keys, previous, std::string::npos);
            return result;
        }

        nlohmann::json parse_json_array_tool_calls(
            const nlohmann::ordered_json&   parsed,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            if (!parsed.is_array() || parsed.empty())
            {
                return nullptr;
            }

            nlohmann::json result = nlohmann::json::array();
            for (const auto& item : parsed)
            {
                auto entry = build_tool_call_entry(item, id_counter, allowed_tool_names);
                if (entry.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(entry));
            }
            return result;
        }

        nlohmann::json parse_json_tool_call_envelope(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            const auto parsed = nlohmann::ordered_json::parse(std::string(text));
            if (!parsed.is_object() || !parsed.contains("tool_calls") || !parsed["tool_calls"].is_array())
            {
                return nullptr;
            }

            // Fail closed on prose or unrelated model output wrapped around a call.
            // Gemma's JSON fallback emits only `tool_calls` and an empty/null `content`.
            for (const auto& item : parsed.items())
            {
                if (item.key() != "tool_calls" && item.key() != "content")
                {
                    return nullptr;
                }
            }
            if (parsed.contains("content") && !parsed["content"].is_null() && (!parsed["content"].is_string() || !parsed["content"].get<std::string>().empty()))
            {
                return nullptr;
            }

            return parse_json_array_tool_calls(
                parsed["tool_calls"],
                id_counter,
                allowed_tool_names);
        }

        nlohmann::json parse_plain_json_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names,
            bool                            allow_function_wrapper)
        {
            nlohmann::json result     = nlohmann::json::array();
            size_t         pos        = 0;
            bool           parsed_any = false;
            while (pos < text.size())
            {
                while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                {
                    ++pos;
                }
                if (pos == text.size())
                {
                    break;
                }
                if (text[pos] == ';' || text[pos] == ',')
                {
                    if (!parsed_any)
                    {
                        return nullptr;
                    }
                    ++pos;
                    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                    {
                        ++pos;
                    }
                    if (pos == text.size())
                    {
                        return nullptr;
                    }
                }
                if (text[pos] != '{')
                {
                    return nullptr;
                }
                auto close = find_matching_brace(text, pos);
                if (close == std::string_view::npos)
                {
                    return nullptr;
                }
                auto parsed = nlohmann::ordered_json::parse(
                    std::string(text.substr(pos, close - pos + 1)));
                if (allow_function_wrapper && parsed.is_object() && parsed.size() == 1 && parsed.contains("function") && parsed["function"].is_object())
                {
                    parsed = parsed["function"];
                }
                auto entry = build_tool_call_entry(parsed, id_counter, allowed_tool_names);
                if (entry.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(entry));
                parsed_any = true;
                pos        = close + 1;
            }
            return result.empty() ? nullptr : result;
        }

        std::vector<std::string_view> split_top_level(std::string_view text, char separator)
        {
            std::vector<std::string_view> parts;
            size_t                        part_start   = 0;
            int                           paren_depth  = 0;
            int                           square_depth = 0;
            int                           curly_depth  = 0;
            char                          quote        = '\0';
            bool                          escaped      = false;
            for (size_t idx = 0; idx < text.size(); ++idx)
            {
                const char current = text[idx];
                if (quote != '\0')
                {
                    if (escaped)
                    {
                        escaped = false;
                    }
                    else if (current == '\\')
                    {
                        escaped = true;
                    }
                    else if (current == quote)
                    {
                        quote = '\0';
                    }
                    continue;
                }
                if (current == '\'' || current == '"')
                {
                    quote = current;
                }
                else if (current == '(')
                {
                    ++paren_depth;
                }
                else if (current == ')')
                {
                    --paren_depth;
                }
                else if (current == '[')
                {
                    ++square_depth;
                }
                else if (current == ']')
                {
                    --square_depth;
                }
                else if (current == '{')
                {
                    ++curly_depth;
                }
                else if (current == '}')
                {
                    --curly_depth;
                }
                else if (current == separator && paren_depth == 0 && square_depth == 0 && curly_depth == 0)
                {
                    parts.push_back(text.substr(part_start, idx - part_start));
                    part_start = idx + 1;
                }
                if (paren_depth < 0 || square_depth < 0 || curly_depth < 0)
                {
                    return {};
                }
            }
            if (quote != '\0' || paren_depth != 0 || square_depth != 0 || curly_depth != 0)
            {
                return {};
            }
            parts.push_back(text.substr(part_start));
            return parts;
        }

        std::optional<nlohmann::ordered_json> parse_python_value(std::string_view value)
        {
            value = trim_view(value);
            if (value.size() >= 2 && ((value.front() == '\'' && value.back() == '\'') || (value.front() == '"' && value.back() == '"')))
            {
                const char  quote = value.front();
                std::string result;
                for (size_t idx = 1; idx + 1 < value.size(); ++idx)
                {
                    if (value[idx] == '\\' && idx + 2 < value.size())
                    {
                        const char escaped = value[++idx];
                        switch (escaped)
                        {
                            case '\\':
                            case '\'':
                            case '"': result += escaped; break;
                            case 'n': result += '\n'; break;
                            case 'r': result += '\r'; break;
                            case 't': result += '\t'; break;
                            case 'b': result += '\b'; break;
                            case 'f': result += '\f'; break;
                            case 'u':
                                if (idx + 4 < value.size() && std::all_of(value.begin() + idx + 1, value.begin() + idx + 5, [](char c) { return std::isxdigit(
                                                                                                                                                    static_cast<unsigned char>(c))
                                                                                                                                                != 0; }))
                                {
                                    const auto decoded = nlohmann::ordered_json::parse(
                                        "\"\\u" + std::string(value.substr(idx + 1, 4)) + "\"",
                                        nullptr,
                                        false);
                                    if (decoded.is_string())
                                    {
                                        result += decoded.get<std::string>();
                                        idx += 4;
                                        break;
                                    }
                                }
                                [[fallthrough]];
                            default:
                                result += '\\';
                                result += escaped;
                                break;
                        }
                        continue;
                    }
                    if (value[idx] == quote)
                    {
                        return std::nullopt;
                    }
                    result += value[idx];
                }
                return result;
            }
            if (value == "True")
            {
                return true;
            }
            if (value == "False")
            {
                return false;
            }
            if (value == "None")
            {
                return nlohmann::ordered_json(nullptr);
            }
            try
            {
                return nlohmann::ordered_json::parse(std::string(value));
            }
            catch (const nlohmann::json::exception&)
            {
                return std::nullopt;
            }
        }

        nlohmann::json parse_lfm_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            text = trim_view(text);
            if (text.starts_with('[') && text.ends_with(']'))
            {
                text.remove_prefix(1);
                text.remove_suffix(1);
            }
            const auto calls = split_top_level(text, ',');
            if (calls.empty())
            {
                return nullptr;
            }

            nlohmann::json result = nlohmann::json::array();
            for (auto call : calls)
            {
                call            = trim_view(call);
                const auto open = call.find('(');
                if (open == std::string_view::npos || call.empty() || call.back() != ')')
                {
                    return nullptr;
                }
                const auto name = trim_view(call.substr(0, open));
                if (name.empty())
                {
                    return nullptr;
                }

                nlohmann::ordered_json arguments = nlohmann::ordered_json::object();
                const auto             raw_args  = call.substr(open + 1, call.size() - open - 2);
                if (!trim_view(raw_args).empty())
                {
                    const auto entries = split_top_level(raw_args, ',');
                    if (entries.empty())
                    {
                        return nullptr;
                    }
                    for (auto entry : entries)
                    {
                        const auto equal = entry.find('=');
                        if (equal == std::string_view::npos)
                        {
                            return nullptr;
                        }
                        const auto key   = trim_view(entry.substr(0, equal));
                        const auto value = parse_python_value(entry.substr(equal + 1));
                        if (key.empty() || !value.has_value())
                        {
                            return nullptr;
                        }
                        arguments[std::string(key)] = *value;
                    }
                }
                auto parsed = build_tool_call_entry(
                    { { "name", std::string(name) }, { "arguments", arguments } },
                    id_counter,
                    allowed_tool_names);
                if (parsed.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(parsed));
            }
            return result.empty() ? nullptr : result;
        }

        nlohmann::json parse_gemma_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            text = trim_view(text);
            if (text.starts_with(GemmaOpen))
            {
                if (!text.ends_with(GemmaClose))
                {
                    return nullptr;
                }
                text.remove_prefix(GemmaOpen.size());
                text.remove_suffix(GemmaClose.size());
                text = trim_view(text);
            }
            if (text.starts_with('{'))
            {
                return parse_json_tool_call_envelope(text, id_counter, allowed_tool_names);
            }
            if (!text.starts_with(GemmaCall))
            {
                return nullptr;
            }

            nlohmann::json result = nlohmann::json::array();
            size_t         pos    = 0;
            while (pos < text.size())
            {
                while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                {
                    ++pos;
                }
                if (pos == text.size())
                {
                    break;
                }
                if (!text.substr(pos).starts_with(GemmaCall))
                {
                    return nullptr;
                }

                pos += GemmaCall.size();
                const auto brace = text.find('{', pos);
                if (brace == std::string_view::npos)
                {
                    return nullptr;
                }
                const auto name  = trim_view(text.substr(pos, brace - pos));
                const auto close = find_matching_brace(text, brace, GemmaQuote);
                if (close == std::string_view::npos)
                {
                    return nullptr;
                }
                const auto arguments = convert_gemma4_bare_to_json(
                    std::string(text.substr(brace, close - brace + 1)));
                auto entry = build_tool_call_entry(
                    { { "name", std::string(name) }, { "arguments", arguments } },
                    id_counter,
                    allowed_tool_names);
                if (entry.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(entry));
                pos = close + 1;

                while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                {
                    ++pos;
                }
                if (text.substr(pos).starts_with(GemmaClose))
                {
                    pos += GemmaClose.size();
                    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                    {
                        ++pos;
                    }
                    if (!text.substr(pos).starts_with(GemmaOpen))
                    {
                        return nullptr;
                    }
                    pos += GemmaOpen.size();
                }
            }
            return result.empty() ? nullptr : result;
        }

        nlohmann::json parse_mistral_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            if (!text.starts_with(MistralPrefix))
            {
                return nullptr;
            }
            text = trim_left_view(text.substr(MistralPrefix.size()));
            if (text.empty())
            {
                return nullptr;
            }
            return parse_json_array_tool_calls(
                nlohmann::ordered_json::parse(std::string(text)),
                id_counter,
                allowed_tool_names);
        }

        nlohmann::json parse_qwen_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            if (!text.starts_with(QwenOpen))
            {
                return nullptr;
            }

            nlohmann::json result = nlohmann::json::array();
            size_t         pos    = 0;
            while (pos < text.size())
            {
                while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                {
                    ++pos;
                }
                if (pos == text.size())
                {
                    break;
                }
                if (!text.substr(pos).starts_with(QwenOpen))
                {
                    return nullptr;
                }

                const auto content_start = pos + QwenOpen.size();
                const auto tag_end       = text.find(QwenClose, content_start);
                if (tag_end == std::string_view::npos)
                {
                    return nullptr;
                }
                auto entry = build_tool_call_entry(
                    nlohmann::ordered_json::parse(
                        std::string(text.substr(content_start, tag_end - content_start))),
                    id_counter,
                    allowed_tool_names);
                if (entry.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(entry));
                pos = tag_end + QwenClose.size();
            }
            return result.empty() ? nullptr : result;
        }

        nlohmann::json parse_qwen35_tool_calls(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            const auto first_call = text.find(QwenOpen);
            if (first_call == std::string_view::npos)
            {
                return nullptr;
            }
            text = trim_view(text.substr(first_call));

            nlohmann::json result = nlohmann::json::array();
            size_t         pos    = 0;
            while (pos < text.size())
            {
                if (!text.substr(pos).starts_with(QwenOpen))
                {
                    return nullptr;
                }
                const auto body_start = pos + QwenOpen.size();
                const auto body_end   = text.find(QwenClose, body_start);
                if (body_end == std::string_view::npos)
                {
                    return nullptr;
                }
                auto body = trim_view(text.substr(body_start, body_end - body_start));

                if (!body.starts_with(Qwen35FunctionOpen))
                {
                    return nullptr;
                }
                const auto function_name_end = body.find('>', Qwen35FunctionOpen.size());
                if (function_name_end == std::string_view::npos)
                {
                    return nullptr;
                }
                const auto function_name = trim_view(body.substr(
                    Qwen35FunctionOpen.size(),
                    function_name_end - Qwen35FunctionOpen.size()));
                if (function_name.empty())
                {
                    return nullptr;
                }

                const auto function_end = body.rfind(Qwen35FunctionClose);
                if (function_end == std::string_view::npos || !trim_view(body.substr(function_end + Qwen35FunctionClose.size())).empty())
                {
                    return nullptr;
                }

                nlohmann::ordered_json arguments  = nlohmann::ordered_json::object();
                auto                   parameters = body.substr(
                    function_name_end + 1,
                    function_end - function_name_end - 1);
                while (!(parameters = trim_left_view(parameters)).empty())
                {
                    if (!parameters.starts_with(Qwen35ParameterOpen))
                    {
                        return nullptr;
                    }
                    const auto parameter_name_end = parameters.find(
                        '>',
                        Qwen35ParameterOpen.size());
                    if (parameter_name_end == std::string_view::npos)
                    {
                        return nullptr;
                    }
                    const auto parameter_name = trim_view(parameters.substr(
                        Qwen35ParameterOpen.size(),
                        parameter_name_end - Qwen35ParameterOpen.size()));
                    if (parameter_name.empty() || arguments.contains(parameter_name))
                    {
                        return nullptr;
                    }

                    const auto parameter_end = parameters.find(
                        Qwen35ParameterClose,
                        parameter_name_end + 1);
                    if (parameter_end == std::string_view::npos)
                    {
                        return nullptr;
                    }
                    const auto value                       = trim_view(parameters.substr(
                        parameter_name_end + 1,
                        parameter_end - parameter_name_end - 1));
                    const auto parsed_value                = parse_python_value(value);
                    arguments[std::string(parameter_name)] = parsed_value.value_or(
                        nlohmann::ordered_json(std::string(value)));
                    parameters.remove_prefix(parameter_end + Qwen35ParameterClose.size());
                }

                nlohmann::ordered_json parsed_call;
                parsed_call["name"]      = std::string(function_name);
                parsed_call["arguments"] = std::move(arguments);
                auto entry               = build_tool_call_entry(parsed_call, id_counter, allowed_tool_names);
                if (entry.is_null())
                {
                    return nullptr;
                }
                result.push_back(std::move(entry));

                pos = body_end + QwenClose.size();
                while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0)
                {
                    ++pos;
                }
            }
            return result.empty() ? nullptr : result;
        }

        // Harmony carries the recipient in the header and only arguments in the body.
        nlohmann::json parse_gptoss_tool_call(
            std::string_view                text,
            int&                            id_counter,
            const std::vector<std::string>* allowed_tool_names)
        {
            const auto message_pos = text.find(GptossMessage);
            if (message_pos == std::string_view::npos)
            {
                return parse_plain_json_tool_calls(text, id_counter, allowed_tool_names, false);
            }
            const auto header        = text.substr(0, message_pos);
            const auto recipient_pos = header.find("to=");
            if (recipient_pos == std::string_view::npos)
            {
                return nullptr;
            }
            auto name = header.substr(recipient_pos + 3);
            name      = name.substr(0, name.find_first_of(" \t\r\n<"));
            if (name.starts_with("functions."))
            {
                name.remove_prefix(std::string_view("functions.").size());
            }
            auto arguments = trim_view(text.substr(message_pos + GptossMessage.size()));
            if (arguments.ends_with(GptossCall))
            {
                arguments.remove_suffix(GptossCall.size());
            }
            const auto parsed = nlohmann::ordered_json::parse(std::string(arguments));
            const auto entry  = build_tool_call_entry(
                { { "name", std::string(name) }, { "arguments", parsed } },
                id_counter,
                allowed_tool_names);
            return entry.is_null() ? nlohmann::json(nullptr) : nlohmann::json::array({ entry });
        }

        nlohmann::json try_parse_tool_calls_impl(
            ToolCallFormat                  format,
            std::string_view                text,
            const std::vector<std::string>* allowed_tool_names)
        {
            text = trim_view(text);
            if (text.empty())
            {
                return nullptr;
            }

            int id_counter = 0;
            try
            {
                switch (format)
                {
                    case ToolCallFormat::Lfm:
                        if (!text.starts_with(LfmOpen) || !text.ends_with(LfmClose))
                        {
                            return nullptr;
                        }
                        return parse_lfm_tool_calls(
                            text.substr(LfmOpen.size(), text.size() - LfmOpen.size() - LfmClose.size()),
                            id_counter,
                            allowed_tool_names);
                    case ToolCallFormat::Gemma:
                        return parse_gemma_tool_calls(text, id_counter, allowed_tool_names);
                    case ToolCallFormat::Mistral:
                        return parse_mistral_tool_calls(text, id_counter, allowed_tool_names);
                    case ToolCallFormat::Qwen:
                        return parse_qwen_tool_calls(text, id_counter, allowed_tool_names);
                    case ToolCallFormat::Qwen35:
                        return parse_qwen35_tool_calls(text, id_counter, allowed_tool_names);
                    case ToolCallFormat::Llama:
                        return parse_plain_json_tool_calls(text, id_counter, allowed_tool_names, true);
                    case ToolCallFormat::GptOss:
                        if (!text.starts_with('['))
                        {
                            return parse_gptoss_tool_call(text, id_counter, allowed_tool_names);
                        }
                        [[fallthrough]];
                    case ToolCallFormat::GenericJson:
                        if (text.starts_with('['))
                        {
                            return parse_json_array_tool_calls(
                                nlohmann::ordered_json::parse(std::string(text)),
                                id_counter,
                                allowed_tool_names);
                        }
                        return parse_plain_json_tool_calls(text, id_counter, allowed_tool_names, false);
                }
            }
            catch (const nlohmann::json::exception&)
            {
                return nullptr;
            }
            return nullptr;
        }

    } // namespace

    nlohmann::json try_parse_tool_calls(
        ToolCallFormat                  format,
        std::string_view                text,
        const std::vector<std::string>& allowed_tool_names)
    {
        return try_parse_tool_calls_impl(format, text, &allowed_tool_names);
    }

    ToolCallFormat get_tool_call_format_for_model(std::string_view model_type)
    {
        if (model_type == "llm-lfm2" || model_type == "vlm-lfm2_vl")
        {
            return ToolCallFormat::Lfm;
        }
        if (model_type == "vlm-gemma4")
        {
            return ToolCallFormat::Gemma;
        }
        if (model_type == "llm-mistral")
        {
            return ToolCallFormat::Mistral;
        }
        if (model_type == "llm-qwen2" || model_type == "llm-qwen3" || model_type == "vlm-qwen2_5_vl" || model_type == "vlm-qwen3_vl")
        {
            return ToolCallFormat::Qwen;
        }
        if (model_type == "vlm-qwen3_5")
        {
            return ToolCallFormat::Qwen35;
        }
        if (model_type == "llm-gpt_oss")
        {
            return ToolCallFormat::GptOss;
        }
        if (model_type == "llm-llama")
        {
            return ToolCallFormat::Llama;
        }
        return ToolCallFormat::GenericJson;
    }

    std::vector<std::string> get_tool_call_special_tokens(ToolCallFormat format)
    {
        switch (format)
        {
            case ToolCallFormat::Lfm:
                return { std::string(LfmOpen), std::string(LfmClose) };
            case ToolCallFormat::Gemma:
                return { std::string(GemmaOpen), std::string(GemmaClose), R"(<|"|>)" };
            case ToolCallFormat::Mistral:
                return { std::string(MistralPrefix) };
            case ToolCallFormat::GptOss:
                return { "<|start|>", "<|channel|>", "<|message|>" };
            default:
                return {};
        }
    }

    PreservedTokens resolve_tool_call_special_tokens(
        ToolCallFormat   format,
        const Tokenizer& tokenizer)
    {
        PreservedTokens resolved;
        for (const auto& token : get_tool_call_special_tokens(format))
        {
            try
            {
                resolved.emplace_back(tokenizer.token_to_id(token), token);
            }
            catch (const std::exception&)
            {
                throw std::runtime_error(
                    "Tool calling protocol token '" + token + "' is missing from the loaded tokenizer");
            }
        }
        return resolved;
    }

    std::string decode_tool_call_output(
        const Tokenizer&             tokenizer,
        const std::vector<uint32_t>& token_ids,
        const PreservedTokens&       preserved_tokens)
    {
        std::string           result;
        std::vector<uint32_t> normal_tokens;
        const auto            flush_normal = [&]() {
            if (!normal_tokens.empty())
            {
                result += tokenizer.decode(normal_tokens, true);
                normal_tokens.clear();
            }
        };

        for (const auto token_id : token_ids)
        {
            const auto marker = std::find_if(
                preserved_tokens.begin(),
                preserved_tokens.end(),
                [token_id](const auto& entry) { return entry.first == token_id; });
            if (marker == preserved_tokens.end())
            {
                normal_tokens.push_back(token_id);
                continue;
            }
            flush_normal();
            result += marker->second;
        }
        flush_normal();
        return result;
    }

    ToolCallStreamParser::ToolCallStreamParser(ToolCallFormat format) :
        format_(format)
    {
    }

    ToolCallStreamParser::ToolCallStreamParser(
        ToolCallFormat           format,
        std::vector<std::string> allowed_tool_names) :
        format_(format), allowed_tool_names_(std::move(allowed_tool_names))
    {
    }

    std::vector<ToolCallStreamParser::Event> ToolCallStreamParser::add(
        std::string_view text,
        bool             done,
        bool             from_draft)
    {
        if (mode_ == Mode::Content)
        {
            if (text.empty())
            {
                return {};
            }
            return { Content { std::string(text), from_draft } };
        }
        if (mode_ == Mode::Done)
        {
            return {};
        }

        buffer_.append(text);
        buffer_content(text, from_draft);

        if (mode_ == Mode::Undecided)
        {
            auto decision = decide(done);
            if (decision == Mode::Undecided)
            {
                return {};
            }
            if (decision == Mode::Content)
            {
                mode_ = Mode::Content;
                buffer_.clear();
                return take_buffered_content();
            }
            mode_ = decision;
        }

        if (!done)
        {
            return {};
        }

        const auto parsed = try_parse_tool_calls_impl(
            format_,
            buffer_,
            allowed_tool_names_.has_value() ? &*allowed_tool_names_ : nullptr);
        if (!parsed.is_null())
        {
            mode_ = Mode::Done;
            buffer_.clear();
            content_buffer_.clear();
            return { ToolCalls { parsed } };
        }

        mode_ = Mode::Content;
        buffer_.clear();
        return take_buffered_content();
    }

    void ToolCallStreamParser::buffer_content(std::string_view text, bool from_draft)
    {
        if (text.empty())
        {
            return;
        }
        if (!content_buffer_.empty() && content_buffer_.back().from_draft == from_draft)
        {
            content_buffer_.back().text.append(text);
            return;
        }
        content_buffer_.push_back(Content { std::string(text), from_draft });
    }

    std::vector<ToolCallStreamParser::Event> ToolCallStreamParser::take_buffered_content()
    {
        std::vector<Event> events;
        events.reserve(content_buffer_.size());
        for (auto& content : content_buffer_)
        {
            events.emplace_back(std::move(content));
        }
        content_buffer_.clear();
        return events;
    }

    ToolCallStreamParser::Mode ToolCallStreamParser::decide(bool done) const
    {
        const auto stripped = trim_left_view(buffer_);
        if (stripped.empty())
        {
            return done ? Mode::Content : Mode::Undecided;
        }

        const auto marker_mode = [&](std::string_view marker) {
            if (is_prefix_of(stripped, marker))
            {
                return stripped.size() == marker.size() ? Mode::ToolCall : done ? Mode::Content :
                                                                                  Mode::Undecided;
            }
            return is_prefix_of(marker, stripped) ? Mode::ToolCall : Mode::Content;
        };

        switch (format_)
        {
            case ToolCallFormat::Lfm:
                return marker_mode(LfmOpen);
            case ToolCallFormat::Gemma:
            {
                if (stripped.front() == '{')
                {
                    const auto tool_calls_first = match_json_prefix(
                        stripped,
                        { "{", R"("tool_calls")", ":" });
                    const auto empty_content_first = match_json_prefix(
                        stripped,
                        { "{", R"("content")", ":", R"("")", ",", R"("tool_calls")", ":" });
                    const auto null_content_first = match_json_prefix(
                        stripped,
                        { "{", R"("content")", ":", "null", ",", R"("tool_calls")", ":" });

                    if (tool_calls_first == JsonPrefixMatch::Complete || empty_content_first == JsonPrefixMatch::Complete || null_content_first == JsonPrefixMatch::Complete)
                    {
                        return Mode::ToolCall;
                    }
                    if (!done && (tool_calls_first == JsonPrefixMatch::Incomplete || empty_content_first == JsonPrefixMatch::Incomplete || null_content_first == JsonPrefixMatch::Incomplete))
                    {
                        return Mode::Undecided;
                    }
                    return Mode::Content;
                }
                const auto wrapper_mode = marker_mode(GemmaOpen);
                return wrapper_mode == Mode::Content ? marker_mode(GemmaCall) : wrapper_mode;
            }
            case ToolCallFormat::Mistral:
                return marker_mode(MistralPrefix);
            case ToolCallFormat::Qwen:
                return marker_mode(QwenOpen);
            case ToolCallFormat::Qwen35:
                // Qwen3.5 may emit prose before XML calls, so decide only at completion.
                return done ? Mode::ToolCall : Mode::Undecided;
            case ToolCallFormat::Llama:
                return stripped.front() == '{' ? Mode::ToolCall : Mode::Content;
            case ToolCallFormat::GptOss:
                for (const auto prefix : { std::string_view("<|"), std::string_view("to="), std::string_view("assistant") })
                {
                    if (prefix.starts_with(stripped))
                    {
                        return done ? Mode::Content : Mode::Undecided;
                    }
                    if (stripped.starts_with(prefix))
                    {
                        return Mode::ToolCall;
                    }
                }
                [[fallthrough]];
            case ToolCallFormat::GenericJson:
                return stripped.front() == '{' || stripped.front() == '[' ? Mode::ToolCall : Mode::Content;
        }
        return Mode::Content;
    }

} // namespace simaai::llima
