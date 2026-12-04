#include <cstddef>
#include <iterator>
#include <set>
#include <utility>

extern "C" int tdcii_running_median(
    const double* values, std::size_t count, std::size_t width, double* result
) noexcept {
    if (width == 0 || width > count) {
        return -1;
    }
    try {
        using Index = std::ptrdiff_t;
        const auto length = static_cast<Index>(count);
        const auto size = static_cast<Index>(width);
        const auto left = size / 2;

        auto reflect = [length](Index index) {
            if (0 <= index && index < length) {
                return index;
            }
            const auto period = 2 * length;
            index %= period;
            if (index < 0) {
                index += period;
            }
            return index < length ? index : period - 1 - index;
        };

        // The logical position distinguishes equal values in the reflected window.
        auto point = [&](Index index) {
            return std::pair<double, Index>{values[reflect(index)], index};
        };
        std::multiset<std::pair<double, Index>> window;
        for (Index index = -left; index < size - left; ++index) {
            window.insert(point(index));
        }
        auto middle = std::next(window.begin(), left);
        auto spare = window.extract(window.insert({0., -left - 1}));
        result[0] = middle->first;

        for (Index index = 1; index < length; ++index) {
            const auto entering = point(index + size - left - 1);
            const auto leaving = window.find(point(index - left - 1));
            spare.value() = entering;
            window.insert(std::move(spare));

            const bool enters_before = entering < *middle;
            if (leaving == middle || enters_before != (*leaving < *middle)) {
                middle = enters_before ? std::prev(middle) : std::next(middle);
            }
            spare = window.extract(leaving);
            result[index] = middle->first;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
