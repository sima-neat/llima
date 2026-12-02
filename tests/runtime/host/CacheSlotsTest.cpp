#include "language/CacheSlots.hpp"
#include "TestSupport.hpp"

#include <iostream>
#include <stdexcept>

using namespace simaai::llima;
using simaai::llima::test::Require;
using simaai::llima::test::RequireThrows;

int main()
{
    try
    {
        RequireThrows<std::invalid_argument>([] { CacheSlots slots(0); }, "Zero cache slots were accepted");
        CacheSlots slots(2);
        Require(slots.Count() == 0, "Capacity reservation assigned an identity");
        RequireThrows<std::invalid_argument>([&] { slots.Acquire(""); }, "An empty cache ID was accepted");
        const auto a = slots.Acquire("jarvic:router");
        const auto b = slots.Acquire("jarvic:planning");
        Require(a.AssignedNewId && b.AssignedNewId && a.Index != b.Index, "Roles share a physical slot");
        for (int i = 0; i < 100; ++i)
        {
            Require(slots.Acquire("jarvic:router").Index == a.Index && !slots.Acquire("jarvic:planning").AssignedNewId, "Role identity changed on reuse");
        }
        RequireThrows<CacheCapacityError>([&] { slots.Acquire("jarvic:overflow"); }, "A named context bypassed the slot capacity");
        RequireThrows<CacheCapacityError>([&] { slots.Acquire(std::nullopt); }, "The unnamed context bypassed the slot capacity");
        Require(slots.Count() == 2 && slots.Acquire("jarvic:router").Index == a.Index,
                "Capacity failure evicted an existing context");
        Require(slots.Remove("jarvic:router") == a.Index && !slots.Remove("missing"),
                "Explicit removal changed the wrong context");
        const auto legacy = slots.Acquire(std::nullopt);
        Require(legacy.AssignedNewId && legacy.Index == a.Index && slots.Count() == 2,
                "The unnamed context did not consume the freed slot");
        Require(!slots.Acquire(std::nullopt).AssignedNewId, "Legacy context is not reusable");
        slots.Clear();
        Require(slots.Count() == 0, "Clear retained associations");
        const auto named_legacy = slots.Acquire("legacy");
        Require(named_legacy.AssignedNewId && slots.Acquire(std::nullopt).Index != named_legacy.Index,
                "A named ID collided with the unnamed context");
        std::cout << "CACHE_SLOTS result=PASS\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
