"""Stage 3 v3: v1's fixed-flux stationarity (G3) remeasured, with the polished point refined by Newton steps.

``python results/stage3-v3/run.py`` runs the study and writes results.json beside this file. The method, the
gates and the readings are this folder's README, committed before the run. v1's record
(results/stage3-thermal/results.json, release stage3-v1) is read and never written.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
os.environ["DUCTOPT_RESULTS"] = str(HERE)  # before ductopt.checkpoint is imported
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # before LMhdX is imported, as in v1

import numpy as np  # noqa: E402

import duct_thermal_design as v1  # noqa: E402
from ductopt.optimize import polish_w  # noqa: E402

V1_RESULTS = REPO_ROOT / "results" / "stage3-thermal" / "results.json"
FRAMING = "flux"
NEWTON_STEPS_MAX = 2

# The README's gates, fixed before the run. G3's is Stage 2's c_stationarity_rel, as in v1, unchanged.
GATES = {
    "C0_v1_reproduced_rel": 1.0e-12,
    "G3_stationarity_rel": 1.0e-6,
}
READINGS = ("w_star", "value_star", "dW_dw_rel_h", "dW_dw_rel_2h", "dW_dw_rel_small", "dW_dw_rel_richardson")


def readings(value, w: float, h: float) -> dict:
    """v1's four readings of ``dW/dw / W`` at ``w`` (``polish_w``'s formulas), and ``W''/W`` from the h points."""
    centre, plus, minus = value(w), value(w + h), value(w - h)
    d_h = (plus - minus) / (2.0 * h) / centre
    d_2h = (value(w + 2.0 * h) - value(w - 2.0 * h)) / (4.0 * h) / centre
    d_small = (value(w + 0.1 * h) - value(w - 0.1 * h)) / (0.2 * h) / centre
    return {
        "w": w,
        "beta": float(np.exp(w)),
        "W": centre,
        "dW_dw_rel_h": d_h,
        "dW_dw_rel_2h": d_2h,
        "dW_dw_rel_small": d_small,
        "dW_dw_rel_richardson": (4.0 * d_h - d_2h) / 3.0,
        "d2W_dw2_rel_h": (plus - 2.0 * centre + minus) / h**2 / centre,
    }


def meets(point: dict) -> bool:
    limit = GATES["G3_stationarity_rel"]
    return abs(point["dW_dw_rel_richardson"]) <= limit and abs(point["dW_dw_rel_small"]) <= limit


def main() -> None:
    record = json.loads(V1_RESULTS.read_text())
    optimum = record["optimum"][FRAMING]
    recorded = optimum["polish"]
    box, centre = v1._box(FRAMING), float(np.exp(optimum["w"]))
    cache: dict[float, float] = {}

    def value(w: float) -> float:  # v1's _polish: W*(w) on the scaled-mesh family centred at v1's optimum
        if w not in cache:
            found = v1.profile(box, w, v1.CELLS, v1.LAYER, centre)
            cache[w] = np.inf if found is None else found["design"]["W"]
        return cache[w]

    t0 = time.perf_counter()
    repeated = polish_w(value, optimum["w"])  # C0: v1's polish, repeated
    c0 = max(abs(repeated[k] / recorded[k] - 1.0) for k in READINGS)
    print(f"C0: v1's polish reproduced to {c0:.1e}", flush=True)
    points = [readings(value, repeated["w_star"], repeated["h"])]
    for _ in range(NEWTON_STEPS_MAX):
        last = points[-1]
        points.append(
            readings(value, last["w"] - last["dW_dw_rel_richardson"] / last["d2W_dw2_rel_h"], repeated["h"])
        )
        print(f"step {len(points) - 1}: w {points[-1]['w']:.12f}  Richardson {points[-1]['dW_dw_rel_richardson']:+.2e}"
              f"  h/10 {points[-1]['dW_dw_rel_small']:+.2e}", flush=True)  # fmt: skip
        if meets(points[-1]):
            break
    final, start = points[-1], points[0]
    gates = {
        "C0_v1_reproduced": {
            "value": c0,
            "limit": GATES["C0_v1_reproduced_rel"],
            "pass": c0 <= GATES["C0_v1_reproduced_rel"],
        },  # fmt: skip
        "G3_stationarity_refined": {
            "richardson": final["dW_dw_rel_richardson"],
            "h_over_10": final["dW_dw_rel_small"],
            "limit": GATES["G3_stationarity_rel"],
            "newton_steps": len(points) - 1,
            "pass": meets(final),
        },  # fmt: skip
    }
    shift = {
        "w": final["w"] - start["w"],
        "beta_rel": final["beta"] / start["beta"] - 1.0,
        "W_rel": final["W"] / start["W"] - 1.0,
    }
    import lmhdx

    lmhdx_repo = Path(lmhdx.__file__).resolve().parents[2]
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
        cwd=lmhdx_repo, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    meta = {
        "study": "stage3-v3",
        "duct_opt_sha": v1._git_sha(REPO_ROOT),
        "lmhdx_sha": v1._git_sha(lmhdx_repo),
        "lmhdx_src_clean": not status,
        "lmhdx_installed_version": importlib.metadata.version("lmhdx"),
        "v1_record": "results/stage3-thermal/results.json (release stage3-v1)",
        "v1_duct_opt_sha": record["meta"]["duct_opt_sha"],
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "solvax": importlib.metadata.version("solvax"),
        "profiles_evaluated": len(cache),
        "time_s": time.perf_counter() - t0,
    }
    inputs = {"framing": FRAMING, "v1_optimum_w": optimum["w"], "family_centre_beta": centre,
              "newton_steps_max": NEWTON_STEPS_MAX}  # fmt: skip
    results = {"meta": meta, "inputs": inputs, "gates_fixed": GATES, "v1_polish": recorded,
               "polish_repeated": repeated, "points": points, "shift": shift, "gates": gates}  # fmt: skip
    (HERE / "results.json").write_text(
        json.dumps(v1.strict(results), indent=2, default=float, allow_nan=False) + "\n"
    )
    print(json.dumps({"gates": gates, "shift": shift}, indent=2, default=float))


if __name__ == "__main__":
    main()
