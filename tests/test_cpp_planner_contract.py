"""Source-level contract for the C++ planner. No compiler or built module needed.

This catches missing files, symbols, fields and defaults. It does not check that
the code compiles or behaves; see cpp/planner/tests/smoke_test.cpp for that.
"""

import re
from pathlib import Path

import pytest

PLANNER = Path(__file__).resolve().parents[1] / "cpp" / "planner"
FILES = [
    "CMakeLists.txt",
    "include/frenet_planner.hpp",
    "src/frenet_planner.cpp",
    "src/bindings.cpp",
    "tests/smoke_test.cpp",
]
FIELDS = {
    "State2D": ["x", "y", "yaw", "v"],
    "FrenetPoint": ["s", "d", "ds", "dds", "kappa", "dd"],
    "ObstacleBox": ["s", "d", "half_s", "half_d", "radius", "t_start", "t_end"],
    "PlannerConfig": ["horizon", "dt", "n_candidates", "slack_weight", "max_iter", "seed"],
    "PlanResult": ["best_trajectory", "cost", "slack_violation", "feasible"],
}
FUNCTIONS = ["cartesian_to_frenet", "frenet_to_cartesian", "plan_slack_aware_sa"]
CONFIG_DEFAULTS = {
    "horizon": 6.0,
    "dt": 0.1,
    "n_candidates": 64,
    "slack_weight": 1000.0,
    "max_iter": 500,
    "seed": 42,
}


def _source(name: str) -> str:
    """File contents without // and # comments, so commented-out code never counts."""
    text = (PLANNER / name).read_text(encoding="utf-8")
    comment = r"#[^\n]*" if name.endswith(".txt") else r"//[^\n]*"
    return re.sub(comment, "", text)


def _struct_body(name: str) -> str:
    match = re.search(
        rf"struct {name} \{{(.*?)\n\}};", _source("include/frenet_planner.hpp"), re.DOTALL
    )
    assert match, f"struct {name} not found"
    return match.group(1)


def _members(name: str) -> dict[str, str | None]:
    """Member name to default initializer, in declaration order."""
    pattern = r"^\s*[\w:<>]+\s+(\w+)(?:\s*=\s*([^;]+))?;"
    return {m[0]: m[1] or None for m in re.findall(pattern, _struct_body(name), re.MULTILINE)}


@pytest.mark.parametrize("name", FILES)
def test_expected_files_exist(name):
    assert (PLANNER / name).is_file()


@pytest.mark.parametrize("struct", FIELDS)
def test_struct_fields_match_header_and_bindings(struct):
    assert list(_members(struct)) == FIELDS[struct]
    bindings = _source("src/bindings.cpp")
    assert f'nb::class_<{struct}>(m, "{struct}")' in bindings
    for field in FIELDS[struct]:
        assert f'def_rw("{field}", &{struct}::{field})' in bindings


@pytest.mark.parametrize("function", FUNCTIONS)
def test_functions_are_declared_defined_and_exported(function):
    declaration = rf"\b{function}\("
    assert re.search(declaration, _source("include/frenet_planner.hpp"))
    assert re.search(declaration, _source("src/frenet_planner.cpp"))
    assert re.search(rf'm\.def\(\s*"{function}"', _source("src/bindings.cpp"))


def test_config_defaults():
    defaults = {key: float(value) for key, value in _members("PlannerConfig").items()}
    assert defaults == CONFIG_DEFAULTS


def test_obstacle_time_window_defaults_to_full_horizon():
    members = _members("ObstacleBox")
    assert float(members["t_start"]) == 0.0
    assert members["t_end"] == "std::numeric_limits<double>::infinity()"
    bindings = _source("src/bindings.cpp")
    for field in FIELDS["ObstacleBox"]:
        assert f'"{field}"_a = box.{field}' in bindings


def test_bindings_take_config_defaults_from_cpp():
    bindings = _source("src/bindings.cpp")
    assert "const PlannerConfig config;" in bindings
    for field in CONFIG_DEFAULTS:
        assert f'"{field}"_a = config.{field}' in bindings


def test_cmake_contract():
    cmake = _source("CMakeLists.txt")
    assert "cmake_minimum_required(VERSION 3.20)" in cmake
    assert "set(CMAKE_CXX_STANDARD 20)" in cmake
    assert "nanobind_add_module(_frenet_planner" in cmake
    assert "NB_MODULE(_frenet_planner, m)" in _source("src/bindings.cpp")
    for flag in ("-O3", "/O2", "-Wall", "/W4"):
        assert flag in cmake
    assert not re.search(r"[A-Za-z]:[\\/]|/usr/|/home/|/opt/", cmake), "machine-specific path"
