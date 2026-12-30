// Dependency-free smoke test. Checks do not use assert() so they survive NDEBUG.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "frenet_planner.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double tolerance = 1e-6) {
    return std::abs(a - b) <= tolerance;
}

}  // namespace

int main() {
    using namespace frenet;

    // Round trip on a gently curving reference.
    Polyline arc;
    for (int i = 0; i <= 100; ++i) {
        const double angle = i * 0.01;
        arc.push_back({100.0 * std::sin(angle), 100.0 * (1.0 - std::cos(angle))});
    }
    const State2D state{30.0, 6.0, 0.4, 8.0};
    const State2D back = frenet_to_cartesian(cartesian_to_frenet(state, arc), arc);
    check(near(back.x, state.x, 1e-2) && near(back.y, state.y, 1e-2), "round-trip position");
    check(near(back.yaw, state.yaw, 1e-2) && near(back.v, state.v, 1e-6), "round-trip velocity");

    const Polyline line{{0.0, 0.0}, {100.0, 0.0}};
    check(near(cartesian_to_frenet({10.0, 2.0, 0.0, 5.0}, line).d, 2.0), "left is positive d");

    bool threw = false;
    try {
        frenet_to_cartesian({}, {{0.0, 0.0}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "one-point reference is rejected");

    const FrenetPoint start{0.0, 0.0, 8.0, 0.0, 0.0, 0.0};
    const PlannerConfig config;

    // Free road: keep the lane and the speed.
    const PlanResult free_road = plan_slack_aware_sa(start, {}, config);
    check(free_road.feasible, "free road is feasible");
    check(near(free_road.cost, 0.0), "free road keeps the nominal plan");
    check(free_road.best_trajectory.size() == 61, "one point per dt, including t = 0");

    // A parked obstacle in the lane must be avoided.
    const std::vector<ObstacleBox> parked{{30.0, 0.0, 2.0, 0.5, 1.0}};
    const auto t0 = std::chrono::steady_clock::now();
    const PlanResult avoid = plan_slack_aware_sa(start, parked, config);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - t0;
    check(avoid.feasible && near(avoid.slack_violation, 0.0), "obstacle is avoided");

    // Same inputs, same result.
    const PlanResult again = plan_slack_aware_sa(start, parked, config);
    check(again.cost == avoid.cost, "deterministic cost");
    check(again.best_trajectory.back().d == avoid.best_trajectory.back().d,
          "deterministic trajectory");

    // Swerving around a nearer car needs a short lateral maneuver.
    check(plan_slack_aware_sa({0.0, 0.0, 10.0}, {{25.0, 0.0, 2.0, 0.5, 1.0}}, config).feasible,
          "near obstacle is avoided");

    // A blocked road requires stopping before the horizon ends.
    const std::vector<ObstacleBox> wall{{25.0, 0.0, 1.0, 6.0, 1.0}};
    const PlanResult stop = plan_slack_aware_sa({0.0, 0.0, 10.0}, wall, config);
    check(stop.feasible, "stops before a wall");
    check(stop.best_trajectory.back().s < 23.0 && near(stop.best_trajectory.back().ds, 0.0),
          "is at rest short of the wall");

    // A very thin obstacle must not slip between two samples.
    const PlanResult thin =
        plan_slack_aware_sa({0.0, 0.0, 25.0}, {{61.3, 0.0, 0.0, 6.0, 0.01}}, config);
    check(!thin.feasible || thin.best_trajectory.back().s < 61.3, "no tunneling");

    // The reported accelerations respect the braking limit.
    for (const auto& p : stop.best_trajectory) {
        check(p.dds >= -6.0 - 1e-6, "braking limit");
    }
    check(near(free_road.best_trajectory.back().ds, 8.0), "final speed is reported");

    // With no way to stop, the fallback must still brake.
    const PlanResult crash =
        plan_slack_aware_sa({0.0, 0.0, 10.0}, {{9.0, 0.0, 1.0, 6.0, 1.0}}, config);
    bool braked = true;
    for (const auto& p : crash.best_trajectory) {
        braked = braked && p.ds <= 10.0 + 1e-6;
    }
    check(!crash.feasible && braked, "unavoidable collision does not speed up");

    // A wall that is gone before the ego arrives, or appears after the horizon,
    // does not affect the nominal plan (8 m/s reaches s = 25 at about t = 3 s).
    for (const auto& window : {std::array<double, 2>{0.0, 1.0}, std::array<double, 2>{7.0, 9.0}}) {
        const PlanResult clear = plan_slack_aware_sa(
            start, {{25.0, 0.0, 1.0, 6.0, 1.0, window[0], window[1]}}, config);
        check(clear.feasible && near(clear.cost, 0.0), "inactive window is ignored");
    }
    // The same wall present while the ego would cross it forces a reaction.
    const PlanResult timed =
        plan_slack_aware_sa(start, {{25.0, 0.0, 1.0, 6.0, 1.0, 2.0, 4.0}}, config);
    check(timed.cost > 0.0, "overlapping window changes the plan");
    // Overlap cannot be avoided when the ego starts inside an active box.
    const PlanResult now =
        plan_slack_aware_sa(start, {{0.0, 0.0, 1.0, 6.0, 0.5, 0.0, 0.0}}, config);
    check(!now.feasible && now.slack_violation > 0.0, "active window reports slack");
    // A window shorter than dt, between two samples, is still seen.
    const PlanResult blink =
        plan_slack_aware_sa(start, {{24.4, 0.0, 0.1, 100.0, 0.1, 3.04, 3.06}}, config);
    check(blink.cost > 0.0, "short window is not skipped");

    threw = false;
    try {
        plan_slack_aware_sa(start, {{25.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0}}, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "reversed time window is rejected");

    // Starting inside an obstacle cannot be feasible.
    const PlanResult stuck =
        plan_slack_aware_sa(start, {{0.0, 0.0, 1.0, 1.0, 0.5}}, config);
    check(!stuck.feasible && stuck.slack_violation > 0.0, "overlap reports slack");

    std::printf("obstacle plan: %.2f ms, %d failure(s)\n", elapsed.count(), failures);
    return failures == 0 ? 0 : 1;
}
