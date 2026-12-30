#include "frenet_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace frenet {
namespace {

// Vehicle and road limits.
constexpr double kMaxLateralOffset = 3.5;  // m
constexpr double kMaxAccel = 3.0;          // m/s^2
constexpr double kMaxDecel = 6.0;          // m/s^2
constexpr double kMaxLateralAccel = 4.0;   // m/s^2
constexpr double kMaxLateralSlope = 0.6;   // |dd| / ds: a car cannot slide sideways
constexpr double kSlipTolerance = 0.05;    // m/s
constexpr double kMinLateralTime = 1.0;    // s
constexpr double kMinBrakeTime = 1.0;      // s

// Cost weights.
constexpr double kWeightJerk = 0.1;
constexpr double kWeightLateral = 1.0;
constexpr double kWeightLongitudinal = 0.05;
constexpr double kWeightLimits = 1000.0;

// Annealing schedule.
constexpr double kStartTemperature = 10.0;
constexpr double kEndTemperature = 1e-3;
constexpr double kCoolingSteepness = 10.0;

constexpr int kSearchIterations = 40;       // for the closest approach to an obstacle
constexpr double kSearchPrecision = 1e-10;  // m
constexpr double kTolerance = 1e-9;
constexpr double kMaxSteps = 10000.0;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

bool all_finite(std::initializer_list<double> values) {
    return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
}

double wrap_angle(double angle) {
    return std::remainder(angle, 2.0 * std::numbers::pi);
}

// ---------------------------------------------------------------------------
// Reference polyline
// ---------------------------------------------------------------------------

struct Reference {
    const Polyline& points;
    std::vector<double> length;     // per segment
    std::vector<double> start_s;    // per segment
    std::vector<double> heading;    // per segment
    std::vector<double> curvature;  // per vertex

    explicit Reference(const Polyline& polyline) : points(polyline) {
        require(points.size() >= 2, "reference needs at least 2 points");
        for (const auto& p : points) {
            require(all_finite({p[0], p[1]}), "reference points must be finite");
        }
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < points.size(); ++i) {
            const double dx = points[i + 1][0] - points[i][0];
            const double dy = points[i + 1][1] - points[i][1];
            const double len = std::hypot(dx, dy);
            require(len > kTolerance, "reference has repeated consecutive points");
            length.push_back(len);
            start_s.push_back(s);
            heading.push_back(std::atan2(dy, dx));
            s += len;
        }
        curvature.assign(points.size(), 0.0);
        for (std::size_t i = 1; i + 1 < points.size(); ++i) {
            curvature[i] =
                wrap_angle(heading[i] - heading[i - 1]) / (0.5 * (length[i] + length[i - 1]));
        }
        if (points.size() > 2) {
            curvature.front() = curvature[1];
            curvature.back() = curvature[points.size() - 2];
        }
    }

    std::size_t segment_at(double s) const {
        const auto it = std::upper_bound(start_s.begin(), start_s.end(), s);
        return it == start_s.begin() ? 0 : static_cast<std::size_t>(it - start_s.begin()) - 1;
    }

    double curvature_at(std::size_t segment, double s) const {
        const double t = std::clamp((s - start_s[segment]) / length[segment], 0.0, 1.0);
        return (1.0 - t) * curvature[segment] + t * curvature[segment + 1];
    }
};

// ---------------------------------------------------------------------------
// Trajectory generation and scoring
// ---------------------------------------------------------------------------

struct Quintic {
    double a0, a1, a2, a3, a4, a5;

    // Boundary conditions: (position, velocity, acceleration) at 0 and at T.
    Quintic(double p0, double v0, double acc0, double p1, double v1, double acc1, double T)
        : a0(p0), a1(v0), a2(0.5 * acc0) {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double h = p1 - (a0 + a1 * T + a2 * T2);
        const double dv = v1 - (a1 + 2.0 * a2 * T);
        const double da = acc1 - 2.0 * a2;
        a3 = (20.0 * h - 8.0 * dv * T + da * T2) / (2.0 * T3);
        a4 = (-30.0 * h + 14.0 * dv * T - 2.0 * da * T2) / (2.0 * T3 * T);
        a5 = (12.0 * h - 6.0 * dv * T + da * T2) / (2.0 * T3 * T2);
    }

    double position(double t) const {
        return a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    }
    double velocity(double t) const {
        return a1 + t * (2.0 * a2 + t * (3.0 * a3 + t * (4.0 * a4 + t * 5.0 * a5)));
    }
    double acceleration(double t) const {
        return 2.0 * a2 + t * (6.0 * a3 + t * (12.0 * a4 + t * 20.0 * a5));
    }
    double jerk(double t) const { return 6.0 * a3 + t * (24.0 * a4 + t * 60.0 * a5); }
};

// A quintic up to `end`, then constant velocity zero: the maneuver is finished.
struct Motion {
    Quintic curve;
    double end;

    double position(double t) const { return curve.position(std::min(t, end)); }
    double velocity(double t) const { return t <= end ? curve.velocity(t) : 0.0; }
    double acceleration(double t) const { return t <= end ? curve.acceleration(t) : 0.0; }
    double jerk(double t) const { return t <= end ? curve.jerk(t) : 0.0; }
};

// Signed distance from (s, d) to the box, negative inside. It is convex.
double signed_distance(double s, double d, const ObstacleBox& box) {
    const double gap_s = std::abs(s - box.s) - box.half_s;
    const double gap_d = std::abs(d - box.d) - box.half_d;
    const double out_s = std::max(gap_s, 0.0);
    const double out_d = std::max(gap_d, 0.0);
    return std::sqrt(out_s * out_s + out_d * out_d) + std::min(std::max(gap_s, gap_d), 0.0);
}

// Depth by which the ego, moving from (s0, d0) at t0 to (s1, d1) at t1, enters the
// inflated obstacle while it is active; 0 if it does not. Checking the whole
// segment means fast motion cannot skip a thin obstacle or a short time window.
// Depths no greater than `floor` may be reported as 0.
double penetration(double t0, double s0, double d0, double t1, double s1, double d1,
                   const ObstacleBox& box, double floor) {
    if (t1 < box.t_start || t0 > box.t_end) {
        return 0.0;
    }
    const double reach_s = box.half_s + box.radius;
    const double reach_d = box.half_d + box.radius;
    if (std::min(s0, s1) > box.s + reach_s || std::max(s0, s1) < box.s - reach_s ||
        std::min(d0, d1) > box.d + reach_d || std::max(d0, d1) < box.d - reach_d) {
        return 0.0;  // cheap rejection of distant obstacles
    }
    const auto distance_at = [&](double a) {
        return signed_distance(s0 + a * (s1 - s0), d0 + a * (d1 - d0), box);
    };
    // Ternary search for the minimum of a convex function over the part of the
    // segment, parameterized on [0, 1], that falls inside the time window.
    const double duration = t1 - t0;
    double lo = duration > 0.0 ? std::clamp((box.t_start - t0) / duration, 0.0, 1.0) : 0.0;
    double hi = duration > 0.0 ? std::clamp((box.t_end - t0) / duration, 0.0, 1.0) : 1.0;
    // Distance changes no faster than position, which bounds the depth cheaply.
    const double length = std::abs(s1 - s0) + std::abs(d1 - d0);
    if (box.radius - distance_at(0.5 * (lo + hi)) + 0.5 * (hi - lo) * length <= floor) {
        return 0.0;
    }
    for (int i = 0; i < kSearchIterations && (hi - lo) * length > kSearchPrecision; ++i) {
        const double third = (hi - lo) / 3.0;
        if (distance_at(lo + third) < distance_at(hi - third)) {
            hi -= third;
        } else {
            lo += third;
        }
    }
    return std::max(box.radius - distance_at(0.5 * (lo + hi)), 0.0);
}

struct Candidate {
    double lateral = 0.0;       // terminal d
    double longitudinal = 0.0;  // terminal s relative to constant-speed motion
    double lateral_time = 0.0;  // duration of the lateral maneuver
};

struct Score {
    double cost = std::numeric_limits<double>::infinity();
    double slack = std::numeric_limits<double>::infinity();
    bool feasible = false;

    // A feasible plan always beats an infeasible one.
    bool better_than(const Score& other) const {
        return feasible != other.feasible ? feasible : cost < other.cost;
    }
};

class Problem {
public:
    Problem(const FrenetPoint& start, const std::vector<ObstacleBox>& obstacles,
            const PlannerConfig& config)
        : start_(start),
          obstacles_(obstacles),
          config_(config),
          steps_(static_cast<int>(std::ceil(config.horizon / config.dt - kTolerance))) {}

    Candidate lower() const {
        // Hardest stop: the quintic from (v, 0) to rest peaks at 1.5 v / duration.
        const double brake_time =
            std::min(std::max(1.5 * start_.ds / kMaxDecel, kMinBrakeTime), config_.horizon);
        return {-kMaxLateralOffset, start_.ds * (0.5 * brake_time - config_.horizon),
                std::min(kMinLateralTime, config_.horizon)};
    }
    Candidate upper() const {
        return {kMaxLateralOffset, std::max(5.0, 0.25 * start_.ds * config_.horizon),
                config_.horizon};
    }

    // Constant speed over the whole horizon, ending at lateral offset d.
    Candidate keep_speed(double d) const { return {d, 0.0, config_.horizon}; }

    Score evaluate(const Candidate& c, std::vector<FrenetPoint>* trajectory = nullptr) const {
        const Motion lon = longitudinal_motion(c.longitudinal);
        const Motion lat{
            Quintic(start_.d, start_.dd, 0.0, c.lateral, 0.0, 0.0, c.lateral_time),
            c.lateral_time};

        double jerk_sum = 0.0;
        double slack_integral = 0.0;
        double max_slack = 0.0;
        double limit_excess = 0.0;
        double prev_s = start_.s;
        double prev_d = start_.d;
        double prev_t = 0.0;

        for (int k = 0; k <= steps_; ++k) {
            const double t = std::min(k * config_.dt, config_.horizon);
            const double s = lon.position(t);
            const double d = lat.position(t);
            const double ds = lon.velocity(t);
            const double dds = lon.acceleration(t);

            const double dd = lat.velocity(t);

            // Weighted by speed squared, so that an unavoidable overlap favors
            // slowing down over rushing through.
            const double slack = worst_penetration(prev_t, prev_s, prev_d, t, s, d);
            max_slack = std::max(max_slack, slack);
            slack_integral += slack * (1.0 + ds * ds + dd * dd) * (t - prev_t);

            // An initial offset beyond the limit is tolerated while returning.
            const double d_limit = std::max(kMaxLateralOffset, std::abs(start_.d));
            limit_excess += std::max(std::abs(d) - d_limit, 0.0) +
                            std::max(dds - kMaxAccel, 0.0) + std::max(-dds - kMaxDecel, 0.0) +
                            std::max(std::abs(lat.acceleration(t)) - kMaxLateralAccel, 0.0) +
                            std::max(-ds, 0.0) +
                            (k == 0 ? 0.0
                                    : std::max(std::abs(dd) -
                                                   kMaxLateralSlope * std::max(ds, 0.0) -
                                                   kSlipTolerance,
                                               0.0));

            const double lon_jerk = lon.jerk(t);
            const double lat_jerk = lat.jerk(t);
            jerk_sum += lon_jerk * lon_jerk + lat_jerk * lat_jerk;

            if (trajectory != nullptr) {
                trajectory->push_back({s, d, ds, dds, 0.0, dd});
            }
            prev_s = s;
            prev_d = d;
            prev_t = t;
        }

        Score score;
        score.slack = max_slack;
        score.feasible = max_slack <= kTolerance && limit_excess <= 1e-6;
        score.cost = kWeightJerk * jerk_sum / (steps_ + 1) +
                     kWeightLateral * c.lateral * c.lateral +
                     kWeightLongitudinal * c.longitudinal * c.longitudinal +
                     kWeightLimits * limit_excess +
                     config_.slack_weight * (max_slack + slack_integral);
        return score;
    }

private:
    // Offsets that end below standstill at the horizon stop earlier and wait.
    Motion longitudinal_motion(double offset) const {
        const double T = config_.horizon;
        const double distance = start_.ds * T + offset;
        double end = T;
        if (start_.ds > 0.0 && offset < -0.5 * start_.ds * T) {
            end = 2.0 * distance / start_.ds;
        }
        const double end_ds = std::max(0.0, start_.ds + 2.0 * offset / T);
        return {Quintic(start_.s, start_.ds, start_.dds, start_.s + distance, end_ds, 0.0, end),
                end};
    }

    double worst_penetration(double t0, double s0, double d0, double t1, double s1,
                             double d1) const {
        double worst = 0.0;
        for (const auto& box : obstacles_) {
            worst = std::max(worst, penetration(t0, s0, d0, t1, s1, d1, box, worst));
        }
        return worst;
    }

    const FrenetPoint& start_;
    const std::vector<ObstacleBox>& obstacles_;
    const PlannerConfig& config_;
    int steps_;
};

// Low-discrepancy sequence in [0, 1).
double halton(int index, int base) {
    double result = 0.0;
    double fraction = 1.0;
    while (index > 0) {
        fraction /= base;
        result += fraction * (index % base);
        index /= base;
    }
    return result;
}

// std::uniform_real_distribution differs between standard libraries.
double uniform01(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

void validate(const FrenetPoint& start, const std::vector<ObstacleBox>& obstacles,
              const PlannerConfig& config) {
    require(all_finite({start.s, start.d, start.ds, start.dds, start.dd}),
            "start state must be finite");
    require(start.ds >= 0.0, "start.ds must be non-negative");
    require(all_finite({config.horizon, config.dt, config.slack_weight}), "config must be finite");
    require(config.horizon > 0.0 && config.dt > 0.0 && config.dt <= config.horizon,
            "require 0 < dt <= horizon");
    require(config.horizon / config.dt <= kMaxSteps, "horizon / dt is too large");
    require(config.n_candidates >= 1, "n_candidates must be at least 1");
    require(config.max_iter >= 0, "max_iter must be non-negative");
    require(config.slack_weight >= 0.0, "slack_weight must be non-negative");
    for (const auto& box : obstacles) {
        require(all_finite({box.s, box.d, box.half_s, box.half_d, box.radius}),
                "obstacles must be finite");
        require(box.half_s >= 0.0 && box.half_d >= 0.0 && box.radius >= 0.0,
                "obstacle extents must be non-negative");
        // t_end may be infinite; the comparison also rejects NaN.
        require(std::isfinite(box.t_start) && box.t_end >= box.t_start,
                "obstacle time window requires finite t_start <= t_end");
    }
}

}  // namespace

FrenetPoint cartesian_to_frenet(const State2D& state, const Polyline& reference) {
    require(all_finite({state.x, state.y, state.yaw, state.v}), "state must be finite");
    require(state.v >= 0.0, "state.v must be non-negative");
    const Reference ref(reference);

    double best_distance = std::numeric_limits<double>::infinity();
    FrenetPoint point;
    std::size_t best_segment = 0;
    const std::size_t segments = ref.length.size();
    for (std::size_t i = 0; i < segments; ++i) {
        const double tx = std::cos(ref.heading[i]);
        const double ty = std::sin(ref.heading[i]);
        const double rx = state.x - reference[i][0];
        const double ry = state.y - reference[i][1];
        double along = rx * tx + ry * ty;
        if (i > 0) {
            along = std::max(along, 0.0);
        }
        if (i + 1 < segments) {
            along = std::min(along, ref.length[i]);
        }
        const double distance = std::hypot(rx - along * tx, ry - along * ty);
        if (distance < best_distance) {
            best_distance = distance;
            best_segment = i;
            point.s = ref.start_s[i] + along;
            point.d = (tx * ry - ty * rx >= 0.0) ? distance : -distance;
        }
    }

    point.kappa = ref.curvature_at(best_segment, point.s);
    const double scale = 1.0 - point.kappa * point.d;
    require(scale > 1e-3, "state is at or beyond the reference's center of curvature");
    const double relative_yaw = wrap_angle(state.yaw - ref.heading[best_segment]);
    point.ds = state.v * std::cos(relative_yaw) / scale;
    point.dd = state.v * std::sin(relative_yaw);
    return point;
}

State2D frenet_to_cartesian(const FrenetPoint& point, const Polyline& reference) {
    require(all_finite({point.s, point.d, point.ds, point.dd}), "point must be finite");
    const Reference ref(reference);

    const std::size_t i = ref.segment_at(point.s);
    const double heading = ref.heading[i];
    const double along = point.s - ref.start_s[i];
    const double scale = 1.0 - ref.curvature_at(i, point.s) * point.d;
    require(scale > 1e-3, "point is at or beyond the reference's center of curvature");

    const double tangential = point.ds * scale;
    State2D state;
    state.x = reference[i][0] + along * std::cos(heading) - point.d * std::sin(heading);
    state.y = reference[i][1] + along * std::sin(heading) + point.d * std::cos(heading);
    state.v = std::hypot(tangential, point.dd);
    state.yaw = state.v > kTolerance ? wrap_angle(heading + std::atan2(point.dd, tangential))
                                     : heading;
    return state;
}

PlanResult plan_slack_aware_sa(const FrenetPoint& start,
                               const std::vector<ObstacleBox>& obstacles,
                               const PlannerConfig& config) {
    validate(start, obstacles, config);
    const Problem problem(start, obstacles, config);
    const Candidate low = problem.lower();
    const Candidate high = problem.upper();

    // Stage 1: the nominal plan, holding the current offset, then a Halton set.
    Candidate current = problem.keep_speed(0.0);
    Score current_score = problem.evaluate(current);
    Candidate best = current;
    Score best_score = current_score;
    const auto between = [](double lo, double hi, double a) { return lo + a * (hi - lo); };
    for (int i = 1; i < config.n_candidates; ++i) {
        const Candidate c =
            i == 1 ? problem.keep_speed(std::clamp(start.d, low.lateral, high.lateral))
                   : Candidate{between(low.lateral, high.lateral, halton(i, 2)),
                               between(low.longitudinal, high.longitudinal, halton(i, 3)),
                               between(low.lateral_time, high.lateral_time, halton(i, 5))};
        const Score score = problem.evaluate(c);
        if (score.better_than(best_score)) {
            best = c;
            best_score = score;
        }
    }
    current = best;
    current_score = best_score;

    // Stage 2: simulated annealing with sigmoid (S-curve) cooling.
    std::mt19937_64 rng(config.seed);
    for (int i = 0; i < config.max_iter; ++i) {
        const double progress = config.max_iter > 1 ? i / (config.max_iter - 1.0) : 1.0;
        const double temperature =
            kEndTemperature + (kStartTemperature - kEndTemperature) /
                                  (1.0 + std::exp(kCoolingSteepness * (progress - 0.5)));
        const double step = 0.02 + 0.25 * temperature / kStartTemperature;
        const auto perturb = [&](double value, double lo, double hi) {
            return std::clamp(value + (2.0 * uniform01(rng) - 1.0) * step * (hi - lo), lo, hi);
        };

        Candidate next;
        next.lateral = perturb(current.lateral, low.lateral, high.lateral);
        next.longitudinal = perturb(current.longitudinal, low.longitudinal, high.longitudinal);
        next.lateral_time = perturb(current.lateral_time, low.lateral_time, high.lateral_time);
        const Score score = problem.evaluate(next);

        const double delta = score.cost - current_score.cost;
        if (delta <= 0.0 || uniform01(rng) < std::exp(-delta / temperature)) {
            current = next;
            current_score = score;
        }
        if (score.better_than(best_score)) {
            best = next;
            best_score = score;
        }
    }

    PlanResult result;
    problem.evaluate(best, &result.best_trajectory);
    result.cost = best_score.cost;
    result.slack_violation = best_score.slack;
    result.feasible = best_score.feasible;
    return result;
}

}  // namespace frenet
