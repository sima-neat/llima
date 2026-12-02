#pragma once

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <readline/history.h>
#include <readline/readline.h>


namespace simaai::llima
{

    // One node in the CLI completion grammar, with child commands or a path argument.
    struct CompletionNode
    {
        std::string                 token;
        std::vector<CompletionNode> children;
        bool                        expects_path = false;
    };

    // Installs CLI completion callbacks and loads/saves readline history for its lifetime.
    class ReadlineSupport
    {
    public:

        static constexpr size_t DefaultMaxEntries = 1000;
        static constexpr char*  HistoryFilename   = ".llima_history";

        explicit ReadlineSupport(size_t max_entries = DefaultMaxEntries) :
            max_entries_(max_entries)
        {
            s_instance = this;
            path_      = get_history_path();

            grammar_ = {
                { "add", { { "image", {}, true } } },
                { "clear", { { "image", {} }, { "system", {} }, { "history", {} } } },
                { "set", { { "system", {} }, { "language", {} }, { "lora", {}, true }, { "audio", {}, true } } },
                { "unset", { { "lora", {} } } },
                { "print", { { "history", {} } } },
                { "help", {} },
                { "quit", {} },
            };

            if (std::filesystem::is_regular_file(path_))
            {
                read_history(path_.c_str());
            }

            rl_attempted_completion_function = on_completion;
            rl_attempted_completion_over     = 1;
        }

        ~ReadlineSupport()
        {
            write_history(path_.c_str());
            history_truncate_file(path_.c_str(), max_entries_);
            s_instance = nullptr;
        }

        ReadlineSupport(const ReadlineSupport&)            = delete;
        ReadlineSupport& operator=(const ReadlineSupport&) = delete;

        static std::optional<std::string> read_line(const std::string& prompt)
        {
            char* raw = readline(prompt.c_str());
            if (!raw)
            {
                return std::nullopt;
            }
            std::string result(raw);
            free(raw);
            return result;
        }

        void add_to_history(const std::string& line)
        {
            if (line.empty())
            {
                return;
            }

            HIST_ENTRY* prev = history_get(history_length);
            if (prev && prev->line && line == prev->line)
            {
                return;
            }

            add_history(line.c_str());
            append_history(1, path_.c_str());
        }

    private:

        size_t                      max_entries_;
        std::filesystem::path       path_;
        std::vector<CompletionNode> grammar_;

        // Singleton pointer so the static readline callback can reach us.
        static inline ReadlineSupport* s_instance = nullptr;

        static std::filesystem::path get_history_path()
        {
            const char* home = std::getenv("HOME");
            if (!home || !*home)
            {
                home = "."; // Chose the current-dir
            }
            return std::filesystem::path(home) / HistoryFilename;
        }

        static char** on_completion(const char* text, int start, int end)
        {
            (void) end;
            if (!s_instance)
            {
                return nullptr;
            }
            return s_instance->generate_completions(text, start);
        }

        // Generates auto completion with the gnu-readline backed technique
        char** generate_completions(const char* text, int start) const
        {
            std::string buffer(rl_line_buffer, start);

            std::vector<std::string> tokens;
            {
                size_t pos = 0;
                while (pos < buffer.size())
                {
                    pos = buffer.find_first_not_of(' ', pos);
                    if (pos == std::string::npos)
                    {
                        break;
                    }
                    auto end = buffer.find(' ', pos);
                    if (end == std::string::npos)
                    {
                        end = buffer.size();
                    }
                    tokens.push_back(buffer.substr(pos, end - pos));
                    pos = end;
                }
            }

            const std::vector<CompletionNode>* candidates           = &grammar_;
            bool                               should_complete_path = false;

            for (size_t i = 0; i < tokens.size() && candidates; ++i)
            {
                const CompletionNode* matched = nullptr;
                for (const auto& node : *candidates)
                {
                    if (node.token == tokens[i])
                    {
                        matched = &node;
                        break;
                    }
                }
                if (!matched)
                {
                    candidates = nullptr;
                    break;
                }
                should_complete_path = matched->expects_path;
                candidates           = &matched->children;
            }

            if (should_complete_path || (candidates && candidates->empty() && should_complete_path))
            {
                rl_attempted_completion_over = 0; // let readline do filename completion
                return nullptr;
            }

            // Build matches from grammar candidates
            if (!candidates || candidates->empty())
            {
                return nullptr;
            }

            std::string              prefix(text);
            std::vector<std::string> matches;
            for (auto& node : *candidates)
            {
                if (node.token.compare(0, prefix.size(), prefix) == 0)
                {
                    matches.push_back(node.token);
                }
            }

            if (matches.empty())
            {
                return nullptr;
            }

            char** result = static_cast<char**>(malloc(sizeof(char*) * (matches.size() + 2)));
            if (!result)
            {
                return nullptr;
            }

            std::string lcp = matches[0];
            for (size_t i = 1; i < matches.size(); ++i)
            {
                size_t j = 0;
                while (j < lcp.size() && j < matches[i].size() && lcp[j] == matches[i][j])
                {
                    ++j;
                }
                lcp.resize(j);
            }

            result[0] = strdup(lcp.c_str());
            for (size_t i = 0; i < matches.size(); ++i)
            {
                result[i + 1] = strdup(matches[i].c_str());
            }
            result[matches.size() + 1] = nullptr;

            rl_attempted_completion_over = 1;
            return result;
        }
    };

} // namespace simaai::llima
