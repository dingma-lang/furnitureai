# Phase 12F • Targeted region inference

**Retain Phase 11B.** The single training-side pilot produced no new source-supported matches and no material localization gains in 20 source groups. The gate required three improved groups. It closed before any diagnostic or exposed-panel crop inference. There was no second configuration, optimization, rendering or deployment.

## Locked approach

[Phase 9](PHASE9.md) found no new TP from guarded uniform tiles, substantial boundary exposure and a duplicate cost from scale NMS. This run used targeted native pixels at a larger effective model scale. The [plan](plan.json) and six executable modules, adapter, split and scoring references were sealed before the control replay. The complete local lock has SHA-256 `ce72c8d571dcfc034ed0306896bf73348c2434cbb333a3d80b464e166d2cd38d`. The parent commit is `b11f430`.

- Rank optimization photos first by supported target count capped at six, then by uncovered weak anchors, view count, combined priority and a deterministic tie break. Take one photo per source group. Only scores, categories, geometry and competition from the full-image cache enter [crop selection and merging](policy_f.py).
- Consider full-image queries at 0.025–0.45, including NMS losers. Prefer unsupported subthreshold queries, Chair and Sofa, ambiguity, confidence near the decision point and small objects. Require a 14 px short side, 28 px long side and aspect ratio at most 6. Center a window spanning at least twice the long side, 240 px and 40% of the photo's long dimension. Exclude requested spans over 78%, shift inside the source and fit the short side. Permit three windows with mutual IoU below 0.45.
- Use frozen OWLv2 and 11B with seven original prompts, nine Chair descriptions, the historical FP32 detector, FP16 visual cache and FP32 adapter. Keep the 0.15 threshold, 0.001 AP floor, class NMS at 0.50 and 300-output cap. Square padding goes on the bottom or right before resizing to 960. Clip inside the unpadded crop, restore the integer offset and normalize to the full frame. Reject empty intersections and incompatible EXIF frames.
- Exclude votes within the greater of 6 px or 2.5% of crop span of an artificial edge. Discount crop confidence by 20%. Require same-class full-image evidence at score ≥0.015 and IoU ≥0.40. Protect all active full-image detections. Block additions for same-class IoU ≥0.35, same-class smaller-box coverage ≥70% or cross-class IoU ≥0.55. Add at most two detections per photo. For an isolated same-class match at IoU ≥0.58 with full score below 0.35 and clear of the photo boundary, permit one 35% coordinate blend if safe under NMS. Never raise a full detection's score.

## Control replay only

The 19-photo historical exposed panel reproduced exactly from caches before GPU execution. Exact matched-recall precision uses the best observed precision at the specified integer TP count with tied scores kept together. See the [Phase 12E definitions](../phase12e-v1/RECALL.md). No Phase 12F estimate exists for this panel or the 13-photo diagnostic cohort.

| Control | Precision | Recall | AP50 | AP75 | TP/FP/FN | P at 42/61 | P at 45/61 |
|---|---:|---:|---:|---:|---|---:|---:|
| Original | 62.69% | 68.85% | 74.99% | 55.28% | 42/25/19 | 68.85% | 27.27% |
| 11B | 64.29% | 73.77% | 79.31% | 60.67% | 45/25/16 | 80.77% | 73.77% |
| 12D | 64.29% | 73.77% | 79.46% | 60.78% | 45/25/16 | 84.00% | 76.27% |

## Pilot on 20 optimization photographs

The [recorded results](pilot.json) include hashed per-photo and per-group changes. All 60 selected windows had uncovered subthreshold anchors, including 39 Chair and 17 Sofa anchors. Effective scale increased 1.32–2.50× with median 2.50×. This resampling creates no additional optical detail.

| Source label | Known targets | Matches ≥0.50, both | Matches ≥0.75, both | Outputs 11B → 12F |
|---|---:|---:|---:|---:|
| Chair | 67 | 56 | 43 | 122 → 130 |
| Sofa | 20 | 18 | 15 | 34 → 34 |
| Table | 7 | 6 | 4 | 61 → 62 |
| Bed | 4 | 4 | 2 | 7 → 7 |
| Cabinet | 1 | 1 | 1 | 21 → 26 |
| Desk | 0 | — | — | 19 → 19 |
| Lamp | 0 | — | — | 77 → 80 |
| All | 99 | 85 | 65 | 341 → 358 |

No object was recovered or lost at either IoU threshold. All 15 matches explicitly flagged occluded or truncated survived (12 Chair, two Bed, one Sofa). At IoU 0.50, both methods matched 10/15 targets smaller than 1% of image area, 52/60 from 1% to under 10%, and 23/24 at least 10%. At IoU 0.75 the corresponding counts were 7, 38 and 20.

- Of 594 post-NMS crop votes at 0.15, the artificial-boundary guard rejected 289 (48.7%), the discount rejected 80, full support was insufficient for 11, overlap blocked 153 and the cap blocked 15. No artificial-edge vote was used.
- Of 281 interior votes paired to the closest same-class raw full query at IoU ≥0.50 and full score ≥0.015, 143 had subthreshold full scores. Median crop minus full score was +0.0913 before discount. The crop-side cutoff selects high scores, and several crops can share a match. This statistic does not establish calibration. The nearest post-NMS full proposal at IoU ≥0.50 had a different category for 27 of 294 interior pairs. The frozen adapter switched 10 Sofa and three Table crop proposals to Chair and one Chair to Desk among crop votes reaching 0.15.
- Seventeen additions across ten groups all had subthreshold full-image support. All 17 remain unscored. Incomplete annotations prevent a precision or FP estimate. Unscored detections rose from 256 to 273. Duplicate candidates stayed at five and fragment candidates at 27. These geometric flags cannot establish object identity. No counted Chair detection entered any of the 15 scoped negative entries on these photos before or after merging.
- Twenty-nine coordinate refinements across 11 groups moved just two matched boxes, both Tables. IoU rose from 0.72289 to 0.72946 in group `702a46fdf5f743a2` and fell from 0.94305 to 0.94154 in `68ca9eb1d8457453`. Mean matched IoU moved from 0.828328 to 0.828388. Neither shift met the predeclared change of 0.05 or a 0.75 crossing with at least 0.02 change.
- Output growth of 4.99% stayed below 10%. All guard checks passed except the minimum three improved groups. Zero groups improved materially and zero regressed materially.

### Why the 14 misses persisted

The read-only [receipt tests](test_integrity_f.py) trace the saved pilot decisions and all raw valid crop queries after the gate closed. A best crop contained the entire target box for ten misses, half to under all for three and less than half for one. Coverage alone was insufficient.

| Best available crop evidence per missed target at IoU ≥0.50 | Targets |
|---|---:|
| No valid raw query reached that overlap | 3 |
| Overlap existed but the source class always scored below 0.15 | 5 |
| The source class reached 0.15 but another class always outranked it on qualifying queries | 4 |
| Correct class won and reached 0.15 | 2 |

Only one Chair and one Table produced qualifying same-class votes after crop NMS. The Chair touched the artificial-edge guard. The Table fell below 0.15 after discount. Four missed Chairs had only competing proposals at IoU ≥0.50 after crop NMS (three Sofa, one Desk). Eight misses lacked any such proposal. Neither relaxing the guards nor changing the ranking was tested. Class overlap in crowded scenes cannot by itself prove misclassification.

## Runtime and preservation

The RTX 4070 Laptop GPU completed 60 forwards, three per photo, and stored 216,000 mapped queries with validity flags and crop provenance. The synchronized detector calls totaled 17.746 s (0.887 s/photo). Crop preparation through adapter and mapping totaled 25.131 s (1.257 s/photo, including those calls). CPU selection, proposal postprocessing and merging added 1.073 s overall. The combined measured processing estimate was **1.310 s/photo** excluding startup, input file reads, receipts and integrity checks. The separately measured GPU-stage wall interval including setup and cache persistence was 30.666 s (1.533 s/photo). No full-image inference was repeated.

Peak allocated memory was 2,007,325,696 bytes (1.87 GiB), peak reserved 2,654,994,432 bytes. Private allocation was 262,795,264 bytes under `data/open-images/experiments/phase12f-v1/`. No optimizer updates or model writes occurred. Detector tensor fingerprints and the adapter matched before and after. Historical checks covered the original processor and model, 11B, 12D, 12E, prior synthetic seals, the split and 204 positives, 160 masks, 186 restricted regions and 41 scoped entries. No reserved evaluation material was used.

The 22 CPU checks included 300 coordinate round trips, real preprocessing geometry, EXIF rejection, policy limits, exact matched-recall replay, gate reconstruction, all cache receipts and historical integrity. The maximum difference from the historical inverse transform across actual crop coordinates was 0.000038 px. The maximum reconstructed detector logit error was zero. To verify locally with the original private caches present, run from the project root.

```bash
export PYTHONPATH=tools/phase12f-v1:tools/phase12e-v1:tools/phase12d-v1:src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1
export CUDA_VISIBLE_DEVICES='' FURNITURE_11B_RECOVERY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest test_geometry_f test_policy_f test_outcomes_f test_reconcile_e test_integrity_f
```

**Next action.** Run a training-only, cached-query audit of all 55 optimization photographs to measure the ceiling for recovering missed Chairs from alternate category scores on already localized boxes, including competing Sofa and Desk evidence and any risk to existing correct detections. Use that evidence before choosing another model intervention.
