#pragma once

#include <optional>

#include <nlohmann/json.hpp>

namespace nlohmann
{

    // Maps optional values to JSON values, using null for an empty optional.
    template <typename T_Type>
    struct adl_serializer<std::optional<T_Type>>
    {
        static void to_json(json& j, const std::optional<T_Type>& value)
        {
            if (value.has_value())
            {
                j = *value;
            }
            else
            {
                j = nullptr;
            }
        }

        static void from_json(const json& j, std::optional<T_Type>& value)
        {
            if (j.is_null())
            {
                value = std::nullopt;
            }
            else
            {
                value = j.get<T_Type>();
            }
        }
    };

} // namespace nlohmann
