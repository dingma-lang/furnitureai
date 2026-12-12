# Phase 12G • Category competition and recovery ceilings

**Retain Phase 11B.** On 158 admitted training objects, 136 matched at IoU 0.50. Of 22 misses, 14 had insufficient correct-class confidence, four lost to a competing class, two were suppressed and two lacked a suitable query. The one conditional alternative-category policy preserved every detection and recovered zero objects. It failed the three-group requirement. No experimental evaluation on the 13 diagnostic or 19 exposed photos followed.

- [Missed objects by photo and category](MISSES.md) and [full values](inventory.json)
- [Pinned plan](plan.json), [oracle results and input fingerprints](assessment.json), [one policy run and source-group changes](result.json)

## Control and scope

The historical 19-photo exposed-panel control reproduced with 45/25/16 TP/FP/FN, 64.29% precision, 73.77% recall, 79.31% AP50 and 60.67% AP75. Replaying all [12E references](../phase12e-v1/RECALL.md) also recovered 11B exact matched-recall precisions of 80.77% at 42/61 and 73.77% at 45/61. This control used existing full-frame records only.

The distinct optimization partition contains 55 photographs from 52 source groups with 198,000 full-frame queries. The 20-photo Phase 12F subset supplies 216,000 additional queries from 60 views. A source instance contributes at most once at each IoU threshold, regardless of the number of queries or overlapping views. Counts describe coverage of admitted annotations. The remaining objects have unknown completeness, so the 530 unscored 11B outputs cannot establish training precision or a false-positive count.

| Class | Admitted | Original at .50 | 11B at .50 | Original at .75 | 11B at .75 |
|---|---:|---:|---:|---:|---:|
| Chair | 88 | 70 | 74 | 53 | 59 |
| Sofa | 30 | 25 | 25 | 20 | 20 |
| Bed | 24 | 23 | 23 | 17 | 17 |
| Table | 8 | 6 | 6 | 4 | 4 |
| Desk | 5 | 5 | 5 | 4 | 4 |
| Cabinet | 1 | 1 | 1 | 1 | 1 |
| Lamp | 2 | 2 | 2 | 2 | 2 |

At .50, 11B recovered five Chairs versus original and lost one Chair through suppression. At .75 it recovered six Chairs with no loss. For every original or adapted miss the inventory retains the highest achievable IoU and query ID, the best correct-class query at the required overlap, the scores in the recorded seven-class order, the strongest rival, assignment stage, bound eligibility and any corresponding crop evidence. The two thresholds have overlapping populations and should never be summed.

## One-to-one ceilings

Every cell is a count out of 158. The first row uses the actual historical greedy matching protocol. Subsequent rows use ground-truth assistance and measure optimistic opportunity only.

| Box and class constraint | Original .50 | 11B .50 | Original .75 | 11B .75 |
|---|---:|---:|---:|---:|
| Observed at 0.15 after NMS | 132 | 136 | 101 | 107 |
| A. Optimal assignment of the same retained predictions | 132 | 136 | 101 | 107 |
| Raw top class at 0.15 before NMS | 133 | 138 | 108 | 116 |
| B. Oracle class with its own score ≥0.15 | 138 | 142 | 112 | 119 |
| Raw top class without the cutoff | 154 | 155 | 145 | 144 |
| C. Oracle class without any score restriction | 156 | 156 | 150 | 150 |
| D. Pure geometry | 156 | 156 | 150 | 150 |
| E. Full plus available crops, top class at 0.15 | 136 | 140 | 116 | 121 |
| E. Full plus available crops, oracle class at 0.15 | 142 | 145 | 121 | 126 |
| E. Full plus available crops, pure geometry | 156 | 156 | 155 | 155 |

Maximum matching uses one graph per photo across all seven classes. Target nodes are admitted source instances. Query nodes have capacity one across classes. A view offset separates query IDs, and exact copies of a box share capacity. Historical postprocessing chooses a top label per query, ranking from 0.001 with same-class NMS above 0.50 IoU and a 300-output cap. Matches use inclusive overlap. A retains that output set at 0.15. Raw bounds allow ideal selection before suppression and never substitute a competitor's score for the correct-class score. C and D coincide because every usable query has all seven logits. Pinning all existing 11B matches to their exact queries gives the same full-frame B and C bounds. Full-plus-crop counts use the original full-frame set on the other 35 photos.

**Interpretation.** At 0.50, the 11B gap decomposes into two suppressed winners, four qualifying losing categories, 14 below-cutoff categories and two missing boxes. Even an oracle granting ideal suppression and class selection at the current cutoff reaches 142/158 (89.87%). The 156/158 (98.73%) geometric limit requires ignoring confidence completely. At 0.75 the corresponding breakdown is nine suppressed, three competition, 31 confidence and eight geometry. These are nested diagnostic constraints. They do not predict how a threshold change would affect precision. A correct-direction classification intervention could still harm other instances.

At .50 the low-score cases include eight Chairs, all five missed Sofas and one Table. In 11 of 14 cases the best correct-class query already ranked the source class first. The two geometric failures were Chairs on one photograph with maximum IoU 0.3885 and 0.1245. They require different boxes. No score-only change can resolve those cases.

### Correction bound

On each original query, maximize the Chair logit by one for a Chair target or minimize it by one for another target. Keep all six other logits fixed and preserve category tie order and the 0.15 cutoff. The resulting optimistic pre-NMS capacities are 145/158 at .50 and 121/158 at .75. At .50, nine current misses have a feasible raw winner under these independent extremes. Two of those winners already exist and are suppressed (one Bed and one Chair). Four low-confidence Chairs and three outvoted Chairs account for the other seven. No shared adapter is known to realize all these independent choices. This is the total bound relative to original OWLv2.

## The separate crop evidence

| 11B evidence on the same 99 targets | Top class ≥0.15 | Oracle class ≥0.15 | Geometry |
|---|---:|---:|---:|
| Full only, IoU .50 | 86 | 89 | 97 |
| Crops only, IoU .50 | 70 | 74 | 85 |
| Union, IoU .50 | 88 | 92 | 97 |
| Full only, IoU .75 | 71 | 73 | 91 |
| Crops only, IoU .75 | 48 | 52 | 69 |
| Union, IoU .75 | 76 | 80 | 96 |

These are raw capacities. The recorded actual 12F merge retained 85 matches at .50 and 65 at .75 on this subset, identical to its 11B control. Rejecting artificial-edge queries reduces the .50 union oracle at 0.15 from 92 to 90 and the .75 geometry ceiling from 96 to 94. For the 14 full-image misses at .50, crops yielded two raw winners, four qualifying class losses, five below-cutoff cases and three with no adequate overlap. The [original pilot](../phase12f-v1/RESULTS.md) documents the edge and discount rejections. These views offer no additional geometric coverage at .50.

## The single conditional policy

An optimistic full-frame screen allowed any qualifying secondary class on a Chair, Sofa or Desk winner, with one capacity per query and without geometric safeguards or a margin limit. It could increase the total from 136 to 140 across four source groups even when existing matches were pinned. This justified the single comparison. The [policy](policy_g.py) then required the runner-up to independently reach 0.15 within 0.25 logits of the winner. It ordered candidates by descending runner-up score and query ID, guarded the outer 0.5% of the image, protected original outputs and allowed at most two additions per photograph. It rejected same-class IoU ≥0.35 or smaller-box containment ≥70%, and cross-label IoU ≥0.55.

| Known target | Strongest competing label | Source score | Rival score | Decision |
|---|---|---:|---:|---|
| Chair | Sofa | .3510 | .3618 | Overlap with an active different label |
| Chair | Desk | .2493 | .3079 | Table at .2984 outranked Chair for second place |
| Chair | Sofa | .1971 | .2509 | Gap .31079 logits exceeded .25 |
| Table | Desk | .2168 | .2602 | Overlap with an active different label |

All 61 qualifying runner-up query proposals were excluded. The margin rejected 41, the boundary guard nine, same-label overlap four and cross-label overlap seven. They are correlated votes. In particular, a surviving winner blocks a second label at its own location. Only a sufficiently displaced suppressed vote can add a label under these safeguards. Removing that protection risks labeling a single physical object twice. The four rows above describe annotated overlaps and do not independently establish which physical object a model query intended.

The policy retained all 136 matches, including all 24 flagged partial matches, with 666 active predictions, 530 unscored, five duplicate candidates and 52 fragment candidates on each side. There were zero new overlaps in the 30 scoped negative entries. The source-group gate failed at **0 of 3 required groups**. Count, retention, duplication and scoped-negative checks passed. No margin adjustments, second policy, conditional development scores or reserved-set access followed.

## Verification and decision

Thirty CPU checks passed. These include exhaustive matching on all 512 possible three-by-three graphs, a long augmenting chain, class conflicts, synthetic NMS and score-bound fixtures, control replay and independent SciPy assignment checks across both IoUs and the full, crop and union evidence. The implementation keeps recorded GPU maxima separate from CPU sigmoid recomputations to avoid reversing ties through rounding. The union summary reports only columns valid over all 55 photos. Active predictions are counted only for historical runs or the actual policy.

The original and 11B fingerprints, 12D checkpoint and replay, earlier synthetic archives and 12F receipts passed their seals. The partition and annotation checks preserve 204 admitted positives, 160 masks, 186 restrictions and 41 negative entries across training and diagnostics. The private output was 532,480 allocated bytes. GPU use, detector forwards, optimizer steps, downloads and new renders were zero.

**Recommendation.** Keep Phase 11B and benchmark [one different pretrained detector](NEXT.md) under a new authorization. The current 55-photo pool has only four qualifying competition groups, sparse class coverage and incomplete negatives. It gives little basis for more second-label heuristics or another confidence-tuning round. The main question is whether a different model can put higher correct-class confidence on well-localized instances without inflating scored false positives.

### Read-only verification

From the project root with the original local receipts, set the following process environment. The tests do not rerun the real policy.

```bash
export PYTHONPATH=tools/phase12g-v1:tools/phase12f-v1:tools/phase12e-v1:tools/phase12d-v1:src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest test_match_g test_diagnosis_g test_records_g test_reconcile_e test_policy_f test_outcomes_f
```
