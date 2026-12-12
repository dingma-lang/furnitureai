# Phase 12D • Instance quality from frozen queries

**Retain 11B.** The single 12D run preserved all previously recovered Chairs. On exposed development photos it raised AP50 by 0.15 percentage points and AP75 by 0.11, with no change in matched boxes or scored errors at 0.15. The head failed to beat a constant IoU predictor on held-out source groups. There is no independent acceptance claim.

## Supervision and gates

Replayed the original and 11B saved predictions before training. All 19-photo baseline metrics and the separate 13-photo known-positive counts matched the archived report exactly. Checks bound the original checkpoint, frozen adapter, split, query indices, native inputs, 204 boxes, 160 masks, 186 restrictions and 41 scoped entries. Development annotations entered only baseline verification and evaluation. No synthetic training or reserved data.

Each target is the continuous IoU of a clipped, original-frame query and the native visible box. Registered COCO Chair/Couch and LVIS Chair polygon unions were rasterized at pixel centers. Membership required the same winning category, IoU ≥0.40, at least 55% of visible mask pixels covered, no other admitted object at IoU ≥0.25 and no intersection with other protected or ignored regions. The current seat's own positive protection is exempt. No empty-area penalty, inferred amodal extent or background zeros. Boundary contact is recorded. Occlusion is unknown on these masks, so only visible geometry is used. These conservative exclusions disproportionately omit mixed and crowded scenes.

| Cohort | Masks checked | Geometry and coverage candidates | Eligible | Deduplicated | Seats (Chair/Sofa) | Source groups |
|---|---:|---:|---:|---:|---:|---:|
| Real train | 94 | 1,673 | 181 | 164 | 22 (12/10) | 16 |
| Held-out real diagnostic | 33 | 809 | 90 | 76 | 9 (8/1) | 6 |

Raw matches had no cutoff on class score. We kept higher-confidence representatives at 0.95 box IoU with at most 32 per object. Training IoU min/p10/median/p90/max was 0.403/0.459/0.651/0.836/0.969 with SD 0.146. Moderate [0.40,0.75) and high [0.75,1] bins contributed 114 and 50 queries. All feasibility checks passed. Selected queries were unique, disjoint across sources, and independently rechecked against polygon pixels, box IoU and protected regions.

## Fixed training run

The 527-parameter affine sigmoid uses only the frozen 512-vector, normalized box coordinates and size, seven original logits and 11B winning confidence. The zero head produced 0.5 exactly. Neutral and disabled replay preserved predictions, and the optimizer saw only the new FP32 head. Ground truth was confined to target construction, weighting and evaluation. AdamW at 0.001 used Smooth L1 with beta 0.1, weight decay 0.01 and gradient clipping at 1. Each group had 6.25% nominal objective weight per epoch, divided equally among its instances and then among their queries. The initial loss was 0.087670 and gradient norm 1.22329. All gradients, updates and optimizer state remained finite.

| Epoch | Updates | Balanced loss | Balanced MAE | Pre-clip gradient norm range |
|---|---:|---:|---:|---:|
| 1 | 14 | 0.072706 | 0.11175 | 0.768–3.365 |
| 2 | 28 | 0.057131 | 0.09942 | 0.240–3.472 |
| 3 | 42 | 0.050095 | 0.08684 | 0.293–4.209 |
| 4 | 56 | 0.045405 | 0.08315 | 0.240–2.560 |
| 5 | 70 | 0.045522 | 0.08257 | 0.210–2.391 |

The predetermined fifth epoch was fixed and hashed before diagnostic or panel replay. NVIDIA GeForce RTX 4070 Laptop GPU, 1.558 GPU-stage seconds, peak 67,589,120 allocated and 69,206,016 reserved bytes, 1,400,832 private allocated bytes. Zero detector forwards, downloads, rendering or retries. CPU preparation and replay time are excluded from GPU duration.

Private checkpoint `data/open-images/experiments/phase12d-v1/quality.pt` has SHA-256 `91c17a46aa09ff1f794f5ac5f4f105c06b0b4682e78debe01200ebf128ccc84b`. Disabling score adjustment restores frozen 11B. Nothing was deployed.

## IoU prediction

The reference always predicts the training median of 0.65107. MAE uses individual queries unless marked balanced.

| Cohort | Head MAE | Constant MAE | Neutral 0.5 MAE | Balanced head / constant | Pearson r | Predicted p10/50/90 |
|---|---:|---:|---:|---:|---:|---|
| Train | 0.1268 | 0.1255 | 0.1657 | 0.0826 / 0.1289 | 0.359 | 0.505/0.572/0.640 |
| Diagnostic | 0.1327 | 0.1284 | 0.1704 | 0.1357 / 0.1295 | 0.262 | 0.509/0.579/0.626 |

The head beat the median in only three of six diagnostic groups. For 50 moderate queries the mean prediction was 0.560 against 0.565 actual (MAE 0.081). For 26 high queries it was 0.595 against 0.827 (MAE 0.232). Scores compressed the quality range. Diagnostic multipliers on selected queries ranged from 0.981 to 1.085 with median 1.040. Within the seven diagnostic instances containing pairs separated by ≥0.10 IoU, the better box ranked first 60.83% of the time with 11B and 60.90% with 12D, averaging instances equally. These are correlated observations. Only one diagnostic Sofa qualified.

## Detection comparison

Apply min(1, score × (0.75 + 0.5 × quality)) after the original 11B class vote on Chair and Sofa alone. All queries remain available before the 0.001 AP floor, class NMS at 0.50, cap 300 and operating threshold 0.15. Boxes and logits stay unchanged. P@R is the historical precision envelope at or above each cohort's 11B operating recall. This descriptive curve statistic did not select a threshold. Rates are percentages.

| Cohort | Arm | P | R | AP50 | AP75 | P@R | TP/FP/FN | Outputs |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Exposed 19 | Original | 62.69 | 68.85 | 74.99 | 55.28 | 27.27 | 42/25/19 | 284 |
| Exposed 19 | 11B | 64.29 | 73.77 | 79.31 | 60.67 | 73.77 | 45/25/16 | 294 |
| Exposed 19 | 12D | 64.29 | 73.77 | 79.46 | 60.78 | 76.27 | 45/25/16 | 296 |
| Synthetic 12A | Original | 66.00 | 75.00 | 80.48 | 64.89 | 50.00 | 33/17/11 | 50 |
| Synthetic 12A | 11B | 63.16 | 81.82 | 81.60 | 64.89 | 72.00 | 36/21/8 | 57 |
| Synthetic 12A | 12D | 63.16 | 81.82 | 81.61 | 64.89 | 72.00 | 36/21/8 | 57 |
| Synthetic 12B | Original | 40.35 | 43.40 | 37.12 | 33.47 | 52.38 | 23/34/30 | 57 |
| Synthetic 12B | 11B | 37.29 | 41.51 | 32.11 | 28.02 | 44.90 | 22/37/31 | 59 |
| Synthetic 12B | 12D | 37.29 | 41.51 | 32.07 | 28.01 | 44.00 | 22/37/31 | 59 |

- On the exposed panel Chair precision/recall stayed 58.70/69.23 (27/19/12) with Chair AP50/AP75 moving 68.43/40.99 → 68.89/41.32. Sofa stayed 91.67/84.62 (11/1/2), AP50/AP75 90.10/76.24. All three recovered Chairs and 11 flagged partial hits stayed. Mean matched IoU remained 0.84958. Two more Chair outputs fell outside scored FP scope.
- On 13 incompletely labeled real diagnostics, known hits at IoU 0.50 were 35 → 37 → 37 of 46 and at 0.75 were 31 → 33 → 33. Chair hits were 17 → 19 → 19 of 27, Sofa hits 10 → 10 → 10 of 10. Four flagged partial Chairs and both recovered Chairs stayed. Total outputs were 173 → 184 → 185. No precision or AP claim for partial coverage.
- On synthetic 12A, 11B and 12D each had 16/8/4 Chair and 4/5/0 Sofa. On 12B both had 13/23/7 Chair and 0/9/4 Sofa. All 20 and 15 partial matches respectively stayed, including three and seven Chairs. No claim of resolving the den Sofa errors.
- No known object was added, lost or assigned a different matched query relative to 11B at 0.15 in any cohort. Zero scored fragment candidates were removed. Counts stayed 15 exposed, eight 12A and five 12B. A candidate is a scored FP with IoU <0.50, area <60% of a same-label box and ≥80% contained. This heuristic does not establish physical fragmentation.

See results.json for per-photo and group records. Frame arrays give TP, scored FP (null if unknown), outputs and flagged partial hits. The only output-count changes from 11B were +1 each for real groups 336a46e610d2bdad, 4cb9e1c7e5fbffc7 and a357aa55410ccb0c. No synthetic family changed counts. Unflagged occlusion remains unknown. The two small synthetic sets and exposed panels do not establish real-world generalization.

## Verification and next step

All 26 CPU regression tests passed, including source registration, disabled and neutral NMS, scoring a threshold-crossing query, exact historical replay, bounds, isolation, checkpoint reload and recorded results. Original OWLv2, 11B and prior dataset and experiment fingerprints passed preservation checks.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:tools/phase12d-v1:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1 \
.venv/bin/python -B -m unittest -v test_quality_d test_evidence_c test_12b
```

**Next step.** Use only cached real training queries to test whether agreement among neighboring same-class boxes predicts IoU errors within each instance. Compare against the training median with source-group cross-validation. This would test the value of spatial context before authorizing a new training experiment.
