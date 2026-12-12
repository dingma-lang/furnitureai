# Phase 12E • Matched recall on the historical exposed panel

All five historical figures reproduce from cached detections on the same 19 photographs and 61 scoped positives. Two things changed across the reports. The target moved from 42 to 45 true positives, and Phase 12D reported an envelope that allows higher recall.

- [11B recovery](../phase11b-v1/RECOVERY.md) presented both methods. The [11C comparison](../phase11c-v1/RESULTS.md) highlighted **exact** recall of 42/61. Original OWLv2 yielded 68.85% precision and 11B yielded 80.77%. The 11B envelope at that target is 81.13% at 43/61.
- [12D](../phase12d-v1/RESULTS.md) took 11B's operating recall of 45/61 as the envelope target. Original OWLv2 required a much lower score cutoff for three more true positives. Its scored FP count jumped from 19 to 120, explaining the change from 68.85% to 27.27%. All three models' envelope optima at this target happen to achieve exactly 45 true positives.

## Common definition

Use the maximum observed precision at **exactly** the target true-positive count, keeping score ties together. Also record the maximum precision at or above the target for compatibility. The display labels 68.85% and 73.77% denote the fractions 42/61 and 45/61. Rounded decimals do not equal these exact fractions. The comparison uses integer counts throughout for exact recall.

| Target TP | Arm | Exact precision | Exact FP | Inclusive score cutoff | Envelope precision | Envelope TP/FP | Envelope cutoff |
|---:|---|---:|---:|---:|---:|---|---:|
| 42 | Original | 68.85% | 19 | 0.167355567 | 68.85% | 42/19 | 0.167355567 |
| 42 | 11B | 80.77% | 10 | 0.283954442 | 81.13% | 43/10 | 0.250401556 |
| 42 | 12D | 84.00% | 8 | 0.305081027 | 84.00% | 42/8 | 0.305081027 |
| 45 | Original | 27.27% | 120 | 0.040878151 | 27.27% | 45/120 | 0.040878151 |
| 45 | 11B | 73.77% | 16 | 0.177635685 | 73.77% | 45/16 | 0.177635685 |
| 45 | 12D | 76.27% | 14 | 0.192686507 | 76.27% | 45/14 | 0.192686507 |

Cutoffs in the table are rounded for display. [recall.json](recall.json) stores the full values used to independently re-count scored events at each cutoff. These are descriptive curve statistics. Deployment settings remain unchanged.

The original evaluator chooses class per query, applies any frozen quality adjustment, retains scores ≥0.001 and runs same-class NMS at 0.50 with a 300-output image cap. Matching uses IoU ≥0.50 and one-to-one assignment within class and image. It preserves native ignored and unknown scopes. The PR curve pools scored events over the panel, sorts scores descending, and advances only at the end of a score tie. Both comparisons use observed steps without linear interpolation. A missing exact count is unavailable even if the envelope can reach higher recall. The separate AP metrics use the historical per-class 101-point calculation.

## Fixed operating point

| Arm | Cutoff | TP/FP/FN | Precision | Recall | AP50 | AP75 |
|---|---:|---|---:|---:|---:|---:|
| Original | 0.15 | 42/25/19 | 62.69% | 68.85% | 74.99% | 55.28% |
| 11B | 0.15 | 45/25/16 | 64.29% | 73.77% | 79.31% | 60.67% |
| 12D | 0.15 | 45/25/16 | 64.29% | 73.77% | 79.46% | 60.78% |

The operating point is unchanged even when the model's PR curve differs. The [replay](reconcile_e.py) verifies the saved original panel arrays, 11B snapshots and 12D quality cache against historical seals. It reads only the exposed quality entries and does not run the detector or score other cohorts.
