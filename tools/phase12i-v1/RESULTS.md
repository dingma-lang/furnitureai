# Phase 12I — Conservative dual-detector fusion

**Keep Phase 11B.** Fusion preserved all 45 exposed-panel matches and all 25 scored false positives. AP75 rose by 0.71 percentage points. Just one Chair crossed 0.75 IoU, by 0.0003. A partially visible Chair crossed in the opposite direction on the diagnostic cohort. These results give little reason to pay for a second detector on every photo.

[Fixed policy](plan.json) · [Pilot and gate](pilot.json) · [Cohort results and group deltas](results.json) · [Decision trace](attribution.json) · [PR steps](precision-recall.csv) · [12H controls](../phase12h-v1/RESULTS.md)

## Exposed development panel

These 19 photos support historical scoring on 61 admitted Chair, Sofa and Bed instances. All rows use the same annotation coverage, ignore rules and scoring code. The historical cutoff is 0.15. The separate native DINO point uses strict 0.25 box and text qualification. Other categories and unresolved predictions stay outside precision. These are development results with prior exposure.

| Detector | TP/FP/FN | Precision | Recall | AP50 | AP75 | Matches at .75 | Unscored |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original OWLv2 | 42/25/19 | 62.69% | 68.85% | 74.99% | 55.28% | 31 | 217 |
| Phase 11B | 45/25/16 | 64.29% | 73.77% | 79.31% | 60.67% | 36 | 224 |
| Phase 12D | 45/25/16 | 64.29% | 73.77% | 79.46% | 60.78% | 36 | 226 |
| DINO mapped | 42/30/19 | 58.33% | 68.85% | 77.79% | 66.89% | 39 | 266 |
| DINO native after NMS | 38/4/23 | 90.48% | 62.30% | — | — | 36 | 107 |
| **Phase 12I** | **45/25/16** | **64.29%** | **73.77%** | **79.31%** | **61.38%** | **37** | **233** |

The Phase 12H replay reproduced the saved report and PR bytes. Before NMS, the native point gave 39/7/22 and 84.78% precision at 63.93% recall. Only its post-NMS output entered fusion. The native point has no full score sweep. AP for fusion follows the historical 101-point class average using the 11B tail down to 0.001 and the fixed qualified secondary detections. Detector scores have different scales.

### Exact matched-recall precision

Each cell gives the highest observed pooled precision at exactly the requested TP count and its inclusive score. Ties move together. There is no interpolation or precision envelope. These retrospective operating points did not set the fusion policy.

| Detector | 42/61 (68.85%) | 45/61 (73.77%) |
|---|---:|---:|
| Original | 68.85% @ .167356 | 27.27% @ .040878 |
| 11B | 80.77% @ .283954 | 73.77% @ .177636 |
| 12D | 84.00% @ .305081 | 76.27% @ .192687 |
| DINO mapped | 70.00% @ .180996 | 50.56% @ .106277 |
| 12I | 80.77% @ .283954 | 73.77% @ .177636 |

### Category and error analysis

Counts below are TP/FP/FN at IoU .50. The full per-category AP and matched IoU records are in results.json under exposed.arms.

| Detector | Chair | Sofa | Bed |
|---|---:|---:|---:|
| Original | 24/19/15 | 11/1/2 | 7/5/2 |
| 11B | 27/19/12 | 11/1/2 | 7/5/2 |
| 12D | 27/19/12 | 11/1/2 | 7/5/2 |
| DINO mapped | 25/26/14 | 10/0/3 | 7/4/2 |
| DINO native | 21/4/18 | 10/0/3 | 7/0/2 |
| 12I | 27/19/12 | 11/1/2 | 7/5/2 |

- Chair precision and recall remained 58.70% and 69.23%. Chair AP75 rose from 40.99% to 43.12%. Sofa remained at 91.67% precision, 84.62% recall and 76.24% AP75. Bed remained at 58.33%, 77.78% and 64.78%.
- All 11 matches marked occluded or truncated survived. Zero objects were recovered or lost at .50. Zero scored FP identities were added or removed. One scored duplicate remained. Of 25 scored FPs, 15 were geometric fragment candidates (9 Chair, 5 Bed, 1 Sofa). A candidate has IoU below .50, at least 80% of its area inside a known same-class box, and less than 60% of that box's area. Geometry cannot establish object identity.
- 30 box replacements yielded seven better and two worse matched IoUs. Mean IoU rose from .84958 to .85175. Five groups saw only improvements, one saw only regressions, one saw both and 12 had no change. The single strict gain in group `a357aa55410ccb0c` was a Chair at .71834 → .75030.
- The nine additions were six Cabinets, two Lamps and one Desk, all unscored. Total predictions rose from 294 to 303. Their validity remains unresolved.
- With perfect knowledge of the labels, a one-to-one union of active 11B and qualified secondary outputs could reach **45** matches at .50 and **42** at .75. Actual fusion reached **45** and **37**. At .75 the first applicable guards blocked two crowded Chairs, two possible duplicate Chairs and one border Bed. This audit does not establish that relaxing a guard would be safe.

## Real diagnostic cohort

There are 46 known targets across 13 photos in 13 groups. Coverage is incomplete. Only known-object counts are supported.

| Detector | Matches .50 / .75 | Chair / Sofa / Bed at .50 | Predictions | Unscored |
|---|---:|---:|---:|---:|
| Original | 35 / 31 | 17 / 10 / 3 | 173 | 138 |
| 11B | 37 / 33 | 19 / 10 / 3 | 184 | 147 |
| 12D | 37 / 33 | 19 / 10 / 3 | 185 | 148 |
| DINO mapped | 37 / 30 | 19 / 10 / 4 | 272 | 235 |
| DINO native | 31 / 25 | 15 / 9 / 4 | 121 | 90 |
| 12I | 37 / 32 | 19 / 10 / 3 | 196 | 159 |

All 37 existing .50 matches survived, including four flagged partial Chairs. Across 27 replacements, five matched IoUs improved and five declined. Mean IoU fell from .87055 to .86932. Group `733b59802fdb0680` lost a strict Chair hit (.81276 → .71614) on a flagged partial instance. The other 12 groups had no strict count change. All 12 additions were unscored (eight Cabinets, two Desks, one Lamp, one Chair). No new duplicate or fragment candidate appeared.

The same qualified union could reach 40 and 35 matches respectively. At .50 the duplicate guards rejected two Chairs and the boundary guard rejected one Bed. No new target was recovered. The [trace](attribution.json) records the first applicable guard and matched IoUs in 11B, native DINO and 12I order. The union uses ideal matching and distinct-coordinate capacity. It cannot be deployed as a selector.

## Fixed rule and feasibility decision

The plan and source fingerprints were locked before the 55 optimization forwards. Plan SHA-256 `5f2f852f1e759dc77e4d965b8f45fcd7684d4d0ca797f179e8e95f5c0216c4dd`. The lock SHA-256 is `455345dce3566306da95e01400eaaf652b0e5df67f6c744522ac695b158bd108`.

- Fusion receives predictions only. The unchanged 12H prompt and phrase policy require a complete alias of just one category without partial or excluded spans. Historical class NMS uses .50 IoU and a 300-output limit.
- A replacement requires mutual best same-label IoU ≥ .65. Keep the 11B class, confidence and query. Reject border contact within .005 of normalized bounds and ambiguous neighbors. Same-label conflicts use IoU ≥ .35 or intersection ≥ 70% of the smaller area. Competing labels conflict at IoU ≥ .55. The same guards protect original and replaced boxes from additions.
- Process the secondary by descending uncalibrated native score then ascending query ID. Add at most two distinct eligible objects per frame, with query IDs offset by 3600. No confidence averaging. Preserve all active primary outputs and reapply historical NMS including the low-score tail. The code asserts primary preservation.
- The implementation defines systematic risk as a new duplicate, fragment or cross-label collision type in at least two groups. A new scoped Chair violation alone fails. A cross-label flag measures new IoU ≥ .50 with an already matched target of another class. Separately count new overlaps at IoU ≥ .30 with legacy or restricted regions as unresolved.

| Training, 158 admitted objects | Hits .50 / .75 | Outputs | Unscored | Duplicate / fragment candidates | Scoped Chair |
|---|---:|---:|---:|---:|---:|
| 11B | 136 / 107 | 666 | 530 | 5 / 52 | 0 |
| DINO native | 105 / 91 | 425 | 320 | 2 / 7 | 0 |
| 12I | 137 / 109 | 698 | 561 | 5 / 52 | 0 |

**Pass via strict localization.** All 136 .50 matches and 24 flagged partial matches survived. Of 101 replacements, 20 matched IoUs improved and eight regressed, with a mean gain of .00991 over all shared targets. At .75, two Sofas and one Bed gained matches in three groups, one Chair lost a match in another and 48 groups stayed level. All 32 additions met the cap. They recovered one Chair in one group at IoU .66442 and left 31 unscored. Recovery by itself fell short of two groups. The ideal union could reach 140 / 119.

No new duplicate or fragment candidate or scoped violation appeared. One group had a new cross-label risk. Two new legacy overlap flags and one ignored or restricted native overlap flag remain unresolved. No regions were relabeled. The training data contained 30 scoped negative entries. Known-object matches cannot establish training precision.

[Training group records](pilot.json) and [cohort group records](results.json) give per-photo and per-group counts for 11B then 12I. The count order is hits .50, hits .75, active outputs, partial hits, duplicate candidates, fragment candidates and unscored outputs, with scored FP last for the exposed panel. Groups and photos use one-way identifiers.

## Execution and verification

The RTX 4070 Laptop GPU completed 55 FP32 batch-one DINO forwards in 24.79 s including preprocessing, validation and persistence. Peak allocation was 2,187,332,096 bytes (2.04 GiB) and peak reservation 4,429,185,024 bytes. Private storage totaled 115,363,840 allocated bytes (110.02 MiB). The run preserved all 49,500 queries. Of 882 above the native score threshold, 498 qualified and 425 survived NMS. Maximum coordinate verification error was under .00007 pixel.

| Cohort | Historical 11B interval | DINO processing | CPU fusion | Sequential estimate |
|---|---:|---:|---:|---:|
| Training | 621 ms | 373 ms | 5.71 ms | 1.000 s |
| Diagnostic | 711 ms | 468 ms | 7.43 ms | 1.186 s |
| Exposed | 705 ms | 333 ms | 6.23 ms | 1.044 s |

These are per-photo means. DINO forward time alone averaged 329 ms on training. The 11B interval includes historical validation and cache I/O. A live two-detector pass was never timed. Both comparison cohorts used existing caches exclusively.

The 12H checkpoint SHA-256 was `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`. Parameter and buffer fingerprints matched before and after GPU use. The CPU tests verified historical seals, source isolation across 84 groups, every new prediction cache, frozen policy, gate receipts, both cohorts, and byte-equivalent PR reconstruction. 48 tests passed. No retries, downloads, optimizer updates, reserved-panel scoring, checkpoint writes or deployment occurred.

### Reproduce the read-only checks

Run from the project root with the original private receipts present. The single-use preparation, capture and evaluation commands reject existing destinations. Do not launch another capture.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=tools/phase12i-v1:tools/phase12h-v1:tools/phase12g-v1:tools/phase12f-v1:tools/phase12e-v1:tools/phase12d-v1:src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1
.venv/bin/python -B -m unittest test_fusion_i test_gate_i test_final_i test_integrity_i test_receipts_h test_complement_h test_mapping_h test_metrics_h test_reconcile_e
```

**One next step.** Run a training-only, cache-based audit of the 52 fragment candidates against native instance masks and the qualified DINO boxes. Measure whether whole-object support distinguishes duplicate parts from adjacent or occluded furniture. Keep ambiguous identities unresolved and require preservation of verified partial matches before considering a suppression experiment.
