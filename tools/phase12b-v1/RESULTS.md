# Phase 12B • Controlled synthetic supervision

**Keep Phase 11B.** The training families supplied zero qualified pairs across zero families against a minimum of six across three. Neither detector supplied a verified synthetic hard negative under the scoped rule. The experiment stopped at the evidence gate. No training loss, gradients, epochs, optimizer updates or new checkpoint. No real-photo ranking eligibility was inferred.

## What the renderer achieved

Mesa llvmpipe produced 64 distinct 768 × 576 frames. Each row of the local gallery holds one camera, layout and physical Chair fixed. The clear frame omits the foreground object. The remaining frames translate a table, cabinet or plant, positioned using isolated silhouette projections. A pixel counts as hidden when the complete scene replaces the solo target ID with the foreground ID. No target was clipped. Unobstructed target masks covered 8.81–24.06% of the frame. Scene variants share physical identities.

| Split | Families | Frames | Clear | 10–20% | 20–30% | 30–40% |
|---|---:|---:|---:|---:|---:|---:|
| Training | 12 | 48 | 0% | 14.992–15.006% | 24.991–25.010% | 34.987–35.010% |
| Diagnostic | 4 | 16 | 0% | 14.995–15.000% | 24.992–25.005% | 34.998–35.092% |

Each band contains one frame per family. Dining, office and upholstered Chairs and seating stools vary in shape, materials and viewpoint. The gallery still shows stylized geometry, repeated wall treatments and oversized foreground objects. Screen coverage and mask fidelity alone cannot establish visual transfer.

| Visible native instances | Sofa | Chair | Table | Bed | Desk | Cabinet | Lamp | Visible | Fully hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 5 | 56 | 25 | 4 | 5 | 27 | 16 | 138 | 10 |
| Diagnostic | 4 | 20 | 7 | 4 | 4 | 10 | 4 | 53 | 0 |

201 furniture appearances include 191 visible boxes and instance masks. Only visible objects enter scoring. RGB, object IDs and part IDs share the rendered samples. Support footprints and foreground depth separation passed. These checks do not certify every mesh triangle. Clipping is separate from occlusion. For 25 of 80 clipped non-targets including props, the extended silhouette differed by 1–9 in-frame pixels from the native view. The supplemental projection check first used a mismatched framebuffer. Matching the original buffer verified native visibility for all 80. Use the private registration.json overrides for those objects. This did not change any scene, visible label, target silhouette or detector input.

## Why ranking failed

Across 48 training scenes, 545 raw query matches reached visible-box IoU ≥0.75 across 46 of 56 Chair appearances. Require ≥85% of visible mask pixels and no other visible Chair pixels for a unique whole. The best eligible whole may be suppressed or subthreshold.

| Whole-query outcome | Original | 11B |
|---|---:|---:|
| No geometry at 0.75 | 10 | 10 |
| Precise but below 0.15 | 25 | 23 |
| Lost category competition | 2 | 1 |
| Suppressed | 0 | 1 |
| Precise unique query retained | 19 | 21 |
| Any Chair match at 0.50 | 38 | 44 |
| Sofa detections overlapping a Chair at 0.50 | 9 | 6 |

Of 23 low-score 11B appearances, 19 had another matching Chair at IoU ≥0.50. For 22 of 23, including all four misses, even the maximum original Chair logit over all unique precise queries plus 1.0 falls below log(0.15/0.85). This is a hard constraint on those queries. Other boxes can still match.

- Original → 11B yielded 16 → 29 active part-like query observations, 14 → 20 after suppression and 5 → 13 ranking inversions. Of 29, 22 involved office Chairs. These observations are candidates, not verified fragments.
- Eleven 11B inversions involved protected partial Chairs. Both unobscured inversions were on scene 12, the same terrace stool. No active query reached 60% of its pixels in one component. The maximum was 38.35%. Only 12 reached 80% instance purity. Overlapping blockers include 21 conflicts, 18 protected and 15 without a reliable whole.
- Across all scores, 8,237 geometric component observations passed both pixel tests. Maximum 11B Chair score was 0.10276. Of these, 1,664 also had an unobscured, unclipped unique whole and no foreign foreground. Their maximum score was 0.05953. The 130 inversions in that subset were all below 0.15. The summary key below_floor_inversions refers to this decision threshold, not the AP floor.
- No retained unmatched training Chair cleared both zero amodal Chair intersection and 80% non-Chair object purity. Diagnostic mistakes cannot supply training evidence.

The controlled occlusions succeeded. Missing precise geometry accounts for some failures. For ranking, the limiting factor was the lack of credible active single-component fragments. The policy deliberately excludes ambiguous composites and partial Chairs. Lowering it would risk suppressing legitimate seats.

## Locked comparisons

Fixed historical evaluator, 0.15 operating threshold, per-class NMS 0.50, AP floor 0.001. The ranking decision was sealed before diagnostic comparison. Counts below show TP/FP/FN. All rates are percentages.

| Cohort | Model | P | R | AP50 | AP75 | Counts | Chair P/R | Outputs |
|---|---|---:|---:|---:|---:|---|---|---:|
| 12B diagnostic | Original | 40.35 | 43.40 | 37.12 | 33.47 | 23/34/30 | 37.04/50.00 | 57 |
| 12B diagnostic | 11B | 37.29 | 41.51 | 32.11 | 28.02 | 22/37/31 | 36.11/65.00 | 59 |
| 12A diagnostic | Original | 66.00 | 75.00 | 80.48 | 64.89 | 33/17/11 | 81.25/65.00 | 50 |
| 12A diagnostic | 11B | 63.16 | 81.82 | 81.60 | 64.89 | 36/21/8 | 66.67/80.00 | 57 |
| Exposed 19 | Original | 62.69 | 68.85 | 74.99 | 55.28 | 42/25/19 | 55.81/61.54 | 284 |
| Exposed 19 | 11B | 64.29 | 73.77 | 79.31 | 60.67 | 45/25/16 | 58.70/69.23 | 294 |

| Target occlusion | Training Chair hits /12 | Diagnostic Chair hits /4 | Diagnostic all-class TP/FP/FN |
|---|---|---|---|
| Clear | 8 → 9 | 1 → 2 | 6/8/5 → 6/9/5 |
| 10–20% | 10 → 11 | 2 → 3 | 6/9/8 → 6/9/8 |
| 20–30% | 10 → 11 | 2 → 3 | 6/8/8 → 6/8/8 |
| 30–40% | 6 → 9 | 1 → 1 | 5/9/9 → 4/11/10 |

12B gained three Chair matches and lost none. All gains were the den armchair. Five partial matches stayed, two more appeared. In all four den variants query 1065 changed from a correct Sofa to a retained unmatched Chair on the same Sofa. Four observations represent one repeated failure. Chair outputs grew 27 → 36. Retained part-like observations grew 4 → 5 with one addition in cafe. Cafe and workshop each added one FP. Alcove totals were unchanged. On 12A, suite gained three Chair matches, loft added four FP, all three partial hits stayed and part-like observations grew 2 → 4 under the earlier candidate definition.

The 13 partial real photographs have 46 known targets. Coverage at 0.50 rose 35 → 37, Chair 17 → 19 of 27, Chair outputs 26 → 37. Both gains came from one group. Precision and AP are unsupported here. On the exposed panel only three photos changed scored counts. One added three true positives, one lost two FP and another added two FP. Output totals include unscored detections. Neither panel establishes independent acceptance.

## Reproducibility and preservation

- 67.40 s scene rendering including placement, 1.53 s successful supplemental registration. 64 GPU forwards, 230,400 queries including suppressed and low scores, 34.37 s GPU execution, peak 2,007,325,696 allocated and 2,654,994,432 reserved bytes. Private outputs occupied 323,874,816 allocated bytes. No additional scene cycle, detector retries or downloads.
- Original 418 state tensors and 11B unchanged. Zero-initialized residual exactly reproduced cached 11B logits on all frames. Frozen calibration, prompt alignment and ±1 bound checked. The plan pinned the 75/25 real/synthetic objective before capture. Loss and gradient gates remained unevaluated after evidence failure.
- Historical hashes, real partitions and protections, 87 real semantic caches and saved outputs, and the 235-file 12A tree passed preservation checks. Replayed 12A and real metrics matched archived values exactly. No reserved scoring.
- See scenes.json for per-frame provenance and metrics.json for seals, category results, bands, families, frames and pseudonymous photo groups. Count arrays use TP, FP, FN, outputs. Paired arrays use original then 11B. Private files remain under data/open-images/experiments/phase12b-v1/.
- CPU checks require the local private records. All ten passed.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
PYTHONPATH=src:tools/phase12b-v1:tools/phase12a-v1 .venv/bin/python -B -m unittest -v test_12b
```

**Next action.** Audit original-to-11B Chair label changes on native, verified real training Sofas using cached query IDs. Count distinct source groups and protect competing seats and ambiguous regions. Establish whether the den failure recurs in real training data before proposing any new loss or training run.
