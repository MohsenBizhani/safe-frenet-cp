#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <new>

#include "frenet_planner.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using frenet::FrenetPoint;
using frenet::ObstacleBox;
using frenet::PlannerConfig;
using frenet::PlanResult;
using frenet::State2D;

namespace {

// Reference polyline as an (N, 2) NumPy array; other dtypes and layouts are converted.
using ReferenceArray =
    nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

frenet::Polyline to_polyline(const ReferenceArray& array) {
    frenet::Polyline polyline(array.shape(0));
    for (std::size_t i = 0; i < polyline.size(); ++i) {
        polyline[i] = {array.data()[2 * i], array.data()[2 * i + 1]};
    }
    return polyline;
}

}  // namespace

NB_MODULE(_frenet_planner, m) {
    m.doc() = "Frenet-frame motion planner with slack-aware simulated annealing";

    const State2D state;
    nb::class_<State2D>(m, "State2D")
        .def(
            "__init__",
            [](State2D* self, double x, double y, double yaw, double v) {
                new (self) State2D{x, y, yaw, v};
            },
            "x"_a = state.x, "y"_a = state.y, "yaw"_a = state.yaw, "v"_a = state.v)
        .def_rw("x", &State2D::x)
        .def_rw("y", &State2D::y)
        .def_rw("yaw", &State2D::yaw)
        .def_rw("v", &State2D::v);

    const FrenetPoint point;
    nb::class_<FrenetPoint>(m, "FrenetPoint")
        .def(
            "__init__",
            [](FrenetPoint* self, double s, double d, double ds, double dds, double kappa,
               double dd) { new (self) FrenetPoint{s, d, ds, dds, kappa, dd}; },
            "s"_a = point.s, "d"_a = point.d, "ds"_a = point.ds, "dds"_a = point.dds,
            "kappa"_a = point.kappa, "dd"_a = point.dd)
        .def_rw("s", &FrenetPoint::s)
        .def_rw("d", &FrenetPoint::d)
        .def_rw("ds", &FrenetPoint::ds)
        .def_rw("dds", &FrenetPoint::dds)
        .def_rw("kappa", &FrenetPoint::kappa)
        .def_rw("dd", &FrenetPoint::dd);

    const ObstacleBox box;
    nb::class_<ObstacleBox>(m, "ObstacleBox")
        .def(
            "__init__",
            [](ObstacleBox* self, double s, double d, double half_s, double half_d,
               double radius, double t_start, double t_end) {
                new (self) ObstacleBox{s, d, half_s, half_d, radius, t_start, t_end};
            },
            "s"_a = box.s, "d"_a = box.d, "half_s"_a = box.half_s, "half_d"_a = box.half_d,
            "radius"_a = box.radius, "t_start"_a = box.t_start, "t_end"_a = box.t_end)
        .def_rw("s", &ObstacleBox::s)
        .def_rw("d", &ObstacleBox::d)
        .def_rw("half_s", &ObstacleBox::half_s)
        .def_rw("half_d", &ObstacleBox::half_d)
        .def_rw("radius", &ObstacleBox::radius)
        .def_rw("t_start", &ObstacleBox::t_start)
        .def_rw("t_end", &ObstacleBox::t_end);

    const PlannerConfig config;
    nb::class_<PlannerConfig>(m, "PlannerConfig")
        .def(
            "__init__",
            [](PlannerConfig* self, double horizon, double dt, int n_candidates,
               double slack_weight, int max_iter, std::uint64_t seed) {
                new (self) PlannerConfig{horizon, dt, n_candidates, slack_weight, max_iter, seed};
            },
            "horizon"_a = config.horizon, "dt"_a = config.dt,
            "n_candidates"_a = config.n_candidates, "slack_weight"_a = config.slack_weight,
            "max_iter"_a = config.max_iter, "seed"_a = config.seed)
        .def_rw("horizon", &PlannerConfig::horizon)
        .def_rw("dt", &PlannerConfig::dt)
        .def_rw("n_candidates", &PlannerConfig::n_candidates)
        .def_rw("slack_weight", &PlannerConfig::slack_weight)
        .def_rw("max_iter", &PlannerConfig::max_iter)
        .def_rw("seed", &PlannerConfig::seed);

    nb::class_<PlanResult>(m, "PlanResult")
        .def(nb::init<>())
        .def_rw("best_trajectory", &PlanResult::best_trajectory)
        .def_rw("cost", &PlanResult::cost)
        .def_rw("slack_violation", &PlanResult::slack_violation)
        .def_rw("feasible", &PlanResult::feasible);

    m.def(
        "cartesian_to_frenet",
        [](const State2D& s, const ReferenceArray& reference) {
            return frenet::cartesian_to_frenet(s, to_polyline(reference));
        },
        "state"_a, "reference"_a);
    m.def(
        "frenet_to_cartesian",
        [](const FrenetPoint& p, const ReferenceArray& reference) {
            return frenet::frenet_to_cartesian(p, to_polyline(reference));
        },
        "point"_a, "reference"_a);
    m.def("plan_slack_aware_sa", &frenet::plan_slack_aware_sa, "start"_a, "obstacles"_a,
          "config"_a = config, nb::call_guard<nb::gil_scoped_release>());
}
