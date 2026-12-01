"""5A.A9: cost of a new aspect on main, cold and warm, by both routes (Ha 200, 48 x 48 cells).

(i)  the PoC's jit(value_and_grad(channel_flow_response)) on a fresh ChannelProblem;
(ii) a concrete solve through one compiled program, shared by every problem of one shape from the
     second problem on (steady.shared_or_embedded). On LMhdX 1.x this was
     linear_flow_response(make_hartmann_case(...)); HARTMAX 2.0 removed that route, so the same
     ChannelProblem the 1.x case built is solved with hartmax.solve (steady.solve_compiled).
Each call is followed by a repeat for the warm time. Steps are the CG restarts of an eager solve.
"""

import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import hartmax  # noqa: E402
from hartmax.core3d import ChannelProblem  # noqa: E402
from hartmax.grid import NEUMANN, PERIODIC, BoundaryCondition, Grid, uniform_faces, wall_resolving_faces  # noqa: E402
from hartmax.steady import channel_flow_rate, channel_flow_response, solve_steady_state  # noqa: E402

from ductopt.physics import _build_problem, cache_stats  # noqa: E402

HA, CELLS, LAYER = 200.0, 48, 6
BETAS = (0.30, 0.25, 0.20, 0.17, 0.15, 0.13, 0.11)


def case_problem(beta):
    """The ChannelProblem LMhdX 1.x built for make_hartmann_case(width=2, height=2 beta) at field (0, HA, 0)."""
    y = wall_resolving_faces(CELLS, -1.0, 1.0, layer_thickness=1.0 / HA, cells_in_layer=6, max_ratio=None)
    z = wall_resolving_faces(
        CELLS, -beta, beta, layer_thickness=1.0 / np.sqrt(HA), cells_in_layer=6, max_ratio=None
    )
    insulating = BoundaryCondition(NEUMANN)
    return ChannelProblem(
        grid=Grid(uniform_faces(1, 0.0, 1.0), y, z),
        conditions=(BoundaryCondition(PERIODIC), insulating, insulating),
        conductivity=1.0,
        magnetic_field=(0.0, HA, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=min(1.0, beta) ** 2,
    )


def flow_rate(problem):
    return channel_flow_rate(problem, hartmax.solve(problem).velocity[0].data[0])


def timed(fn):
    t = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, time.perf_counter() - t


print(f"Ha {HA:.0f}, {CELLS}x{CELLS} cells, {jax.__version__}, host cpu")
print("route (i): jit(value_and_grad(channel_flow_response)), one problem per beta")
for beta in BETAS:
    t = time.perf_counter()
    problem = _build_problem(beta, HA, CELLS, LAYER)
    build = time.perf_counter() - t
    fn = jax.jit(
        jax.value_and_grad(
            lambda s: channel_flow_response(problem, magnetic_field_scale=s).flow_per_unit_drive
        )
    )
    c0 = cache_stats()["compiles"]
    (q, _), cold = timed(lambda: fn(1.0))
    _, warm = timed(lambda: fn(1.0))
    steps = int(solve_steady_state(problem, forcing=(1.0, 0.0, 0.0), field_scale=1.0).steps)
    print(
        f"  beta {beta:.2f}: build {build:.2f} s, cold {cold:6.2f} s, warm {warm * 1e3:6.1f} ms, "
        f"compiles {cache_stats()['compiles'] - c0}, steps {steps}, q {float(q):.6e}"
    )

print("route (ii): hartmax.solve(ChannelProblem) at a concrete field scale")
for i, beta in enumerate(BETAS):
    case = case_problem(beta)
    c0 = cache_stats()["compiles"]
    r, cold = timed(lambda: flow_rate(case))
    _, warm = timed(lambda: flow_rate(case))
    print(
        f"  #{i + 1} beta {beta:.2f}: first call {cold:6.2f} s, warm {warm * 1e3:6.1f} ms, "
        f"compiles {cache_stats()['compiles'] - c0}, q {float(r):.6e}"
    )
