# Stage 3 v3: the fixed-flux stationarity, remeasured

**Status: declared, not yet run.** The method, the gates and the readings below were committed
before the run. The results will be added below them, and nothing above the results will change.

Stage 3 ([results/stage3-thermal](../stage3-thermal/README.md), release `stage3-v1`) left one gate
failed: G3's stationarity for the fixed first-wall flux. The polished optimum read −1.8e-6
(Richardson) and −1.9e-6 (h/10) against Stage 2's 1e-6. v1's post-hoc diagnostic traced this to the
polish, not the optimum: the quartic through five points at ±0.1 places its minimum slightly off the
minimum of `W*(w)`, and recentring the quartic left the reading at −2.2e-6.
[Stage 3 v2](../stage3-v2/README.md) left the item open. This study measures it again, with the
polished point refined. v1's record stays as it is, a fail.

## Specification

Everything is v1's: Case P under the fixed first-wall flux (96.82 kW/m²), Stage 2's 48/6
cross-section mesh, and the scaled-mesh family centred at v1's fixed-flux optimum (`w` = ln b/a =
−1.25909). `W*(w)` is v1's `_polish` value: one mesh built for that optimum's aspect, its z faces
scaled to each nearby aspect, and the cheapest feasible flow at each. The area cap is active there,
so `W*(w)` is smooth in `w`.

The stack is v2's: LMhdX 1.11.0 (`4e1b6b3`), Python 3.10.21, JAX 0.6.2, NumPy 2.2.6, SOLVAX
0.19.0, on a CPU. On it, W at v1's polished point reproduces v1's value bit for bit
(0.46043121261019526), in a smoke test before this declaration.

## Method

`python results/stage3-v3/run.py` does the following.

1. **C0, v1's polish repeated.** `polish_w` runs on the same family from v1's optimum. Its
   polished point, W there and the four readings must equal v1's record to 1e-12.
2. **The readings at a point `w`.** These are v1's four readings of `(dW/dw)/W`: central differences
   at h = 0.01, at 2h and at h/10, and the Richardson value `(4 D_h − D_2h)/3`. The curvature `W''/W`
   is read from the same h points.
3. **Newton steps.** From v1's polished point, `w ← w − D_Richardson / (W''/W)`, with the readings
   taken again at the new point. At most two steps are taken, stopping when the gate is met.

## Gates

| Gate | Condition |
|:--|:--|
| C0, v1 reproduced | the polished point, its W and its four readings within 1e-12 of v1's record |
| G3, stationarity at the refined point | the Richardson and h/10 readings within 1e-6 (Stage 2's `c_stationarity_rel`, as in v1, unchanged) |

As in v1 and Stage 2, the h and 2h readings carry the h² truncation and are reported, not gated.

## The readings

- *Hypothesis (the polish's placement is the whole failure):* one Newton step meets G3. The point
  moves by about 3e-6 in `w`, the slope over the curvature (`W''/W` ≈ 0.7). b/a then changes by
  about 3e-6 of itself and W by less than 1e-10.
- *Alternative (a floor in the readings):* after two steps a reading still exceeds 1e-6. The
  readings' noise is then at that level for this framing. The item stays open, recorded as the
  measure's floor.
- C0 failing voids the study: the remeasurement would then not be of v1's family.

**What it changes.** If G3 is met, LMhdX's plan step 5.5 drops its "Remains" item. The record of
v1, and of its optimum b/a 0.2812 (polish) and 0.2839 (optimizer), is not rewritten. A shift of
3e-6 is far inside G4's 0.3 % mesh change. No release or tag is made for this study for now; its
record is this folder at its commit.
