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
        std::string                 Token;
        std::vector<CompletionNode> Children;
        bool                        ExpectsPath = false;
    };

    // Installs CLI completion callbacks and loads/saves readline history for its lifetime.
    class ReadlineSupport
    {
    public:

        static constexpr size_t DefaultMaxEntries = 1000;
        static constexpr char*  HistoryFilename   = ".llima_history";

        explicit ReadlineSupport(size_t max_entries = DefaultMaxEntries) :
            m_MaxEntries(max_entries)
        {
            s_Instance = this;
            m_Path     = GetHistoryPath();

            m_Grammar = {
                { "add", { { "image", {}, true } } },
                { "clear", { { "image", {} }, { "system", {} }, { "history", {} } } },
                { "set", { { "system", {} }, { "language", {} }, { "lora", {}, true }, { "audio", {}, true } } },
                { "unset", { { "lora", {} } } },
                { "print", { { "history", {} } } },
                { "help", {} },
                { "quit", {} },
            };

            if (std::filesystem::is_regular_file(m_Path))
            {
                read_history(m_Path.c_str());
            }

            rl_attempted_completion_function = OnCompletion;
            rl_attempted_completion_over     = 1;
        }

        ~ReadlineSupport()
        {
            write_history(m_Path.c_str());
            history_truncate_file(m_Path.c_str(), m_MaxEntries);
            s_Instance = nullptr;
        }

        ReadlineSupport(const ReadlineSupport&)            = delete;
        ReadlineSupport& operator=(const ReadlineSupport&) = delete;

        static std::optional<std::string> ReadLine(const std::string& prompt)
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

        void AddToHistory(const std::string& line)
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
            append_history(1, m_Path.c_str());
        }

    private:

        size_t                      m_MaxEntries;
        std::filesystem::path       m_Path;
        std::vector<CompletionNode> m_Grammar;

        // Singleton pointer so the static readline callback can reach us.
        static inline ReadlineSupport* s_Instance = nullptr;

        static std::filesystem::path GetHistoryPath()
        {
            const char* home = std::getenv("HOME");
            if (!home || !*home)
            {
                home = "."; // Chose the current-dir
            }
            return std::filesystem::path(home) / HistoryFilename;
        }

        static char** OnCompletion(const char* text, int start, int end)
        {
            (void) end;
            if (!s_Instance)
            {
                return nullptr;
            }
            return s_Instance->GenerateCompletions(text, start);
        }

        // Generates auto completion with the gnu-readline backed technique
        char** GenerateCompletions(const char* text, int start) const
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

            const std::vector<CompletionNode>* candidates           = &m_Grammar;
            bool                               should_complete_path = false;

            for (size_t i = 0; i < tokens.size() && candidates; ++i)
            {
                const CompletionNode* matched = nullptr;
                for (const auto& node : *candidates)
                {
                    if (node.Token == tokens[i])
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
                should_complete_path = matched->ExpectsPath;
                candidates           = &matched->Children;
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
                if (node.Token.compare(0, prefix.size(), prefix) == 0)
                {
                    matches.push_back(node.Token);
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
