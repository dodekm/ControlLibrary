#include <control_library/page_cusum.hpp>
int main() {
    using namespace control_library;
    PageCusumDetector d({0., .25, .25, 1., 1.});
    const auto a = d.step(.75);
    const auto b = d.step(.75);
    const auto c = d.step(-10.);
    if (!a.consumed || a.upward.value != .5)
        return 1;
    if (b.alarm != PageCusumAlarm::upward ||
        !b.first_alarm_observation ||
        *b.first_alarm_observation != 1)
        return 2;
    if (c.consumed || c.observations != 2)
        return 3;
    d.reset();
    return d.snapshot().observations != 0;
}
