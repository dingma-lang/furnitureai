# Phase 12J — Cross-detector supervision decision

**Close fragment-ranking research and keep Phase 11B.** There were **zero new trustworthy ranking pairs across zero qualifying source groups**. The minimum was six pairs across three groups. Native evidence alone ruled out every Chair pair. No experimental adapter, optimizer or new checkpoint was created.

[Gate and counts](qualification.json) · [Per-query evidence](associations.csv) · [Visual observations](observations.json) · [Policy](policy.json) · [Previous rejections](../phase11d-v1/RESULTS.md)

## What the detectors could establish

The 52 unmatched active 11B queries came from 23 optimization photos in 23 source groups. There were 36 distinct native object references and 53 query-to-object associations. Query 50 intersects two plausible Chair instances. It appears twice in the CSV and counts only once in the query totals. Repeated evidence for one source instance cannot supply multiple pairs. An annotation ID alone does not prove physical independence.

| Candidate category | Queries | Mask available | Raw DINO ≥.75 | Phrase-qualified ≥.75 | After NMS ≥.75 | Better than assigned 11B | Clean DINO support | New pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chair | 27 | 16 | 27 | 22 | 17 | 7 | 1 | 0 |
| Bed | 15 | 6 | 15 | 14 | 12 | 12 | 0 | 0 |
| Sofa | 6 | 6 | 6 | 4 | 4 | 2 | 1 | 0 |
| Desk | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0 |
| Total | 52 | 32 | 52 | 44 | 37 | 25 | 6 | 0 |

Each cell counts candidate queries with at least one qualifying association. The raw column selects the same-category mapped vote with highest source-box IoU among 900 queries. This uses training annotations for analysis and can select very low confidence or unresolved predictions. It is an upper bound. Qualified columns use the frozen 12H native thresholds of 0.25 for both detection and text. Confidence and IoU are separate quantities.

The improvement column requires a qualified post-NMS same-category box at IoU ≥.50 with higher source IoU than the admitted 11B whole. Clean DINO support separately requires one strict match without another eligible target, at least 85% visible mask coverage, at least 80% containment of the smaller query and no protected conflict. Neither measure certifies a fragment. Six supporting observations represent only four native instances. Five observations involve Desk or Sofa. Those classes cannot supervise the authorized Chair-only correction.

## Why the Chair gate failed

1. **Eleven Chair flags had no native instance mask.** A rectangle alone cannot separate a backrest from another chair behind it. One query was associated with two native Chair boxes.
2. **Fifteen of the 16 masked Chair flags failed the 80% purity rule.** Purity divides intersecting pixels by candidate box pixels. Visible coverage divides by total visible mask pixels. Low purity can result from valid gaps between slats or from occlusion. The rule withholds uncertain supervision without labeling these objects background.
3. **The sole purity pass was still protected.** Candidate 16 (prior rejection 3) had 5,411 of 5,920 pixels inside the mask, or 91.40%. Its assigned whole query crossed a restricted dining table, the seat was hidden, and the best qualified DINO Chair reached only .2081 IoU on this target. The 11B whole already led by .429 logits.
4. **DINO evidence did not reverse any previous rejection.** All 15 historical rows were matched by photo digest, native identity, assigned whole and part query. Group, source annotation fingerprint, mask measurements and exclusion reasons were checked. DINO gave a tighter box for candidates 24, 34 and 36, but their part purities were 45.85%, 46.71% and 72.92%. The one clean Chair corroboration, candidate 41, had only 45.87% purity. The remaining masked Chair outside the earlier 15, candidate 17, had 69% purity, multiple seating overlaps and no admitted whole assignment.

Even ignoring the extra DINO, margin and visual requirements, only one Chair could pass purity and that Chair fails protection. No parameter setting in this experiment could meet six pairs while retaining the historical rules. The six earlier 11B ranking pairs remain existing supervision.

## Photo and mask review

I inspected the original scenes alongside magnified regions with the candidate, assigned query, native extent, available visible mask and any qualified DINO match at .50. The assistant observations are qualitative flags and carry no human attestation. Seven local boards show all 53 associations. No private pixels are published.

| Main visual concern | Flags |
|---|---:|
| Occluded furniture | 16 |
| Possible components | 11 |
| Overlapping objects | 9 |
| Ambiguous seating or modular boundaries | 7 |
| Partial or cropped furniture | 5 |
| Alternative plausible object extent | 2 |
| Box entirely outside the native object mask | 2 |

The small Chair box in candidate 32 contains 96.91% of the visible mask. Suppressing it could penalize a legitimate view. Candidate 18 may describe a distinct chair behind a sofa. Candidates 30 and 31 lie over the vanity area within a broad Bed rectangle yet overlap zero visible Bed pixels. Candidate 23 isolates a section of a Desk with 100% purity. The category is outside the adaptation objective. None of the 52 flags was simultaneously a duplicate under the historical same-class IoU ≥.50 definition. Annotation and registration checks passed, but they cannot settle every semantic or cross-publisher ambiguity.

## Reproducibility and stopping point

- The audit checked all 55 optimization photo hashes and orientation, 158 admitted objects in 52 groups, 198,000 11B query indices and 49,500 DINO query indices. Reconstructed 11B counts matched the 12I baseline. The original publisher comparison verified 208 COCO, 223 LVIS and 72 Open Images records on the candidate photos.
- Training supervision still contains 84 Chair positives, 58 competition terms, six ranking pairs and 262 negative terms from 30 restricted-scope evidence entries. All 145 restricted and 301 legacy training regions stayed in place. No annotations, partitions or weights changed.
- Rechecked original detector, 11B, 12D, DINO, 12I and historical receipt fingerprints. Only optimization annotations entered qualification. The diagnostic and exposed cohorts were not scored. No reserved data was used.
- The pre-training evidence gate failed. Zero detector forwards, training epochs, optimizer updates, GPU seconds, downloads or renderings. Private output used 2,248,704 allocated bytes under the ignored local directory `data/open-images/experiments/phase12j-v1/`. No experiment metrics exist. The [Phase 11B historical reference](../phase12i-v1/RESULTS.md) remains 45/25/16 TP/FP/FN on the exposed panel.
- All 34 focused CPU tests passed. To verify from the original workspace without generating new predictions, use the checks below. The frozen-record checks require the existing private evidence.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=tools/phase12j-v1:tools/phase12i-v1:tools/phase12h-v1:tools/phase12g-v1:tools/phase12f-v1:tools/phase12e-v1:tools/phase12d-v1:src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1:tools/phase11d-v1
.venv/bin/python -B -m unittest test_j test_mapping_h test_fusion_i test_gate_i \
  test_evidence.Gates.test_polygon_union_and_gap test_evidence.Gates.test_invalid_mask \
  test_evidence.Gates.test_no_diagnostic_queries test_evidence.Gates.test_six_distinct_pairs_three_groups \
  test_evidence.Gates.test_sort_and_deduplicate test_evidence.Gates.test_independent_exclusions \
  test_evidence.Gates.test_exact_self_exemption
```

## One next direction

Test **direct visible-instance segmentation** using frozen 11B spatial features and a small query-conditioned mask decoder. The optimization partition already contains 119 admitted masks across 35 source groups, including 66 Chairs, 28 Sofas and no Cabinets. Train only from matched native masks with unknown and protected regions ignored. Measure mask IoU on isolated source groups while tracking partial-object retention. This changes the learning target to visible object extent and requires no second detector at inference. No such experiment was initiated here.
