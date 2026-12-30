// Frenet-frame motion planner with slack-aware simulated annealing.
//
// Conventions: meters, seconds, radians. d is positive to the left of the
// reference polyline. Invalid arguments raise std::invalid_argument.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace frenet {

struct State2D {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double v = 0.0;  // speed, >= 0
};

struct FrenetPoint {
    double s = 0.0;      // arc length along the reference
    double d = 0.0;      // signed lateral offset
    double ds = 0.0;     // longitudinal velocity ds/dt
    double dds = 0.0;    // longitudinal acceleration
    double kappa = 0.0;  // reference curvature at s
    double dd = 0.0;     // lateral velocity dd/dt, needed to preserve heading
};

// A box in the (s, d) plane, inflated by `radius`, that blocks only during
// [t_start, t_end] (closed, in seconds on the planner timeline, where t = 0 is
// the start state). The defaults block for the whole horizon. A moving agent is
// a sequence of boxes with consecutive windows.
// The ego is treated as a point, so `radius` (or the half extents) must cover
// the ego footprint in addition to the conformal tube radius.
struct ObstacleBox {
    double s = 0.0;
    double d = 0.0;
    double half_s = 0.0;
    double half_d = 0.0;
    double radius = 0.0;
    double t_start = 0.0;
    double t_end = std::numeric_limits<double>::infinity();
};

struct PlannerConfig {
    double horizon = 6.0;
    double dt = 0.1;
    int n_candidates = 64;         // initial deterministic candidate set
    double slack_weight = 1000.0;  // penalty on obstacle slack
    int max_iter = 500;            // simulated annealing iterations
    std::uint64_t seed = 42;
};

struct PlanResult {
    // Sampled every dt from t = 0. `kappa` is left at 0 because the planner has
    // no reference line; frenet_to_cartesian takes curvature from the reference.
    std::vector<FrenetPoint> best_trajectory;
    double cost = 0.0;
    double slack_violation = 0.0;  // deepest penetration of an active obstacle, meters
    bool feasible = false;         // no penetration and within kinematic limits
};

using Polyline = std::vector<std::array<double, 2>>;

// Projects onto the closest point of the polyline; the end segments extend
// beyond the ends. Sets dds = 0 since State2D carries no acceleration.
// Accuracy depends on a densely sampled reference: near sharp vertices the
// projection is not invertible.
FrenetPoint cartesian_to_frenet(const State2D& state, const Polyline& reference);

State2D frenet_to_cartesian(const FrenetPoint& point, const Polyline& reference);

// Optimizes the terminal lateral offset, the longitudinal offset from
// constant-speed motion and the lateral maneuver duration, using quintic
// polynomials for s(t) and d(t). Braking may reach standstill before the horizon.
// Returns the same result for the same inputs and binary. Check `feasible`
// before using the trajectory: the least bad one is returned otherwise.
// Kinematic limits are checked in Frenet coordinates, so reference curvature is
// not accounted for.
PlanResult plan_slack_aware_sa(const FrenetPoint& start,
                               const std::vector<ObstacleBox>& obstacles,
                               const PlannerConfig& config);

}  // namespace frenet
