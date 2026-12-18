#include "language/CacheSlots.hpp"
#include "TestSupport.hpp"

#include <iostream>
#include <stdexcept>

using namespace simaai::llima;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

int main()
{
    try
    {
        require_throws<std::invalid_argument>([] { CacheSlots slots(0); }, "Zero cache slots were accepted");
        CacheSlots slots(2);
        require(slots.count() == 0, "Capacity reservation assigned an identity");
        require_throws<std::invalid_argument>([&] { slots.acquire(""); }, "An empty cache ID was accepted");
        const auto a = slots.acquire("jarvic:router");
        const auto b = slots.acquire("jarvic:planning");
        require(a.assigned_new_id && b.assigned_new_id && a.index != b.index, "Roles share a physical slot");
        for (int i = 0; i < 100; ++i)
        {
            require(slots.acquire("jarvic:router").index == a.index
                        && !slots.acquire("jarvic:planning").assigned_new_id,
                    "Role identity changed on reuse");
        }
        require_throws<CacheCapacityError>([&] { slots.acquire("jarvic:overflow"); },
                                           "A named context bypassed the slot capacity");
        require_throws<CacheCapacityError>([&] { slots.acquire(std::nullopt); },
                                           "The unnamed context bypassed the slot capacity");
        require(slots.count() == 2 && slots.acquire("jarvic:router").index == a.index,
                "Capacity failure evicted an existing context");
        require(slots.remove("jarvic:router") == a.index && !slots.remove("missing"),
                "Explicit removal changed the wrong context");
        const auto legacy = slots.acquire(std::nullopt);
        require(legacy.assigned_new_id && legacy.index == a.index && slots.count() == 2,
                "The unnamed context did not consume the freed slot");
        require(!slots.acquire(std::nullopt).assigned_new_id, "Legacy context is not reusable");
        slots.clear();
        require(slots.count() == 0, "Clear retained associations");
        const auto named_legacy = slots.acquire("legacy");
        require(named_legacy.assigned_new_id && slots.acquire(std::nullopt).index != named_legacy.index,
                "A named ID collided with the unnamed context");
        std::cout << "CACHE_SLOTS result=PASS\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
