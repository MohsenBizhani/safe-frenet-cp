# HiVT-Lite-Map planner study on val_final: excerpt

Source: `runs/m4_map_focal/report.md` on the user's machine, as the user pasted it. The full
file, including its arm table, is not archived here.

## Primary comparison: PASS

- PN-T-sugeno@0.1 vs ISO-P-sugeno@0.1: feasible 0.8864 vs 0.7959 (Δ +9.04 pp, exact
  McNemar log10 p = -341.4)
- true overlap 0.0193 vs 0.0300; one-sided 95% upper bound of the difference -0.91 pp
- coverage 0.8956 [0.8901, 0.9009]

## Hypotheses H4–H6

- H4: must met, goal not met
- H5: must and goal met
- H6: must met, goal not met (ratio 0.938)

## From ISO-P to PN-T, one change per step

| comparison | Δ feasible | McNemar log10 p | Δ true overlap | upper 95% bound |
|---|---|---|---|---|
| ISO-T-sugeno@0.1 vs ISO-P-sugeno@0.1 | +2.71 pp | -102.0 | | |
| SR-T-sugeno@0.1 vs ISO-T-sugeno@0.1 | +3.02 pp | -42.2 | | |
| PN-T-sugeno@0.1 vs SR-T-sugeno@0.1 | +3.32 pp | -124.9 | -0.41 pp | -0.30 pp |

## Paired on scenarios where both plans are feasible

| comparison | common n | overlaps a / b | only a / only b | exact McNemar p |
|---|---|---|---|---|
| PN-T-sugeno@0.1 vs ISO-P-sugeno@0.1 | 9988 | 5 / 1 | 4 / 0 | 0.125 |
| PN-T-sugeno@0.1 vs no_cp | 11123 | 5 / 93 | 0 / 88 | 6.46e-27 |
| PN-T-sugeno@0.1 vs PN-T-none@0.1 | 11054 | 5 / 9 | 1 / 5 | 0.219 |

## PN-T-none@0.1

feasible 0.8910, coverage 0.8982 [0.8928, 0.9035], box area 134.9 m², half_d in window 11
4.81 m
