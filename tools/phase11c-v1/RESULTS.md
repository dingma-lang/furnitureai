# Phase 11C · Frozen Chair adapter

**The fixed-threshold gain depends on one source group. The ranking gain survives its removal.** The visual features account for most of the direct correction. Keep 11B frozen and require better evidence about whole chairs and fragments before another training run.

## Reproduction and source sensitivity

The [frozen configuration](../phase11b-v1/config.json) retained the nine descriptions, preprocessing, centered features, ±1 correction, 0.15 confidence and class-aware 0.50 NMS. The historical evaluator scores Sofa, Chair and Bed only where source scopes permit. AP averages supported categories using ranked detections from 0.001. All results are exposed diagnostics.

| Panel | Model | TP / FP / FN | Precision | Recall | AP50 | AP75 | Chair P / R |
|---|---|---|---:|---:|---:|---:|---:|
| 19 groups | Original | 42 / 25 / 19 | 62.69% | 68.85% | 74.99% | 55.28% | 55.81% / 61.54% |
| 19 groups | 11B | 45 / 25 / 16 | 64.29% | 73.77% | 79.31% | 60.67% | 58.70% / 69.23% |
| Other 18 | Original | 42 / 25 / 6 | 62.69% | 87.50% | 84.66% | 63.04% | 55.81% / 85.71% |
| Other 18 | 11B | 42 / 25 / 6 | 62.69% | 87.50% | 86.90% | 67.68% | 55.81% / 85.71% |

At exactly 42/61 recall, 11B achieved **80.77% precision** (42 TP, 10 FP). This PR-curve statistic differs from the historical envelope at or above that recall (81.13% at 43/61). Neither changes the operating threshold. Removing the gain group also removes 11 Chair and two Sofa targets, changing the denominator and case mix. Compare detectors within each row pair.

The 19 photos represent 19 recorded identity groups. At IoU 0.50, two groups benefited, one regressed, 16 had unchanged TP and FP counts. A benefit means more TP or fewer FP without a worsening count. Separately, groups beginning 42eb and 8b5d each gained one match at IoU 0.75. No existing TP was lost. See [every photo, group and error](development.json). Group IDs are shortened digests.

| Group prefix | Context from local photo | TP change | FP added / removed | Interpretation |
|---|---|---:|---:|---|
| d766292f | Waiting area, people and visually similar upholstered armchairs | +3 | 0 / 0 | All three were Sofa votes above the Chair confidence floor. Two foreground seats and one rear seat switched. |
| 9ae71f60 | Café, people, plants and repeated dining chairs | 0 | 1 / 3 | Ten scored Chair mismatches remain. Several distant or overlapping seats make semantic attribution uncertain. |
| 67eb3bb1 | Desk, office chair and foreground structure | 0 | 2 / 0 | One back-sized fragment and one weak-overlap prediction at the left edge. |
| 9665892a | Conference table obscuring rolling chairs | 0 | 1 / 1 | Six scored Chair mismatches remain. The newly scored fragment has IoU 0.4964. |

**Diagnostic cohort.** Both additional matches came from group bb3192fb, one of 13. Two tiny Chair boxes in a mirrored bedroom rose from 0.140 to 0.273 and 0.109 to 0.213. Chair already won each query. The boxes appear in the reflected area, so these native matches do not establish detection of two distinct physical seats. At IoU 0.50, coverage rose from 17 to 19 of 27 and at 0.75 from 14 to 16. The other 12 groups remained at 17/25 and 14/25. No positive counts regressed. Chair detections rose from 26 to 37 across eight photos. Partial coverage precludes calling the extra outputs false positives. Diagnostic Cabinet support is zero. This cohort was never used to train or select a variant.

## Error inventory

All 16 misses had a query at IoU ≥0.50. We traced each from raw geometry through the category score, vote, threshold and NMS. The first limiting condition is reported. It does not exclude other difficulties such as occlusion.

- Nine Chair, two Bed and two Sofa targets had no overlapping correct-class score reaching 0.15. Three more Chairs exceeded 0.15 but lost to Sofa. Zero primary failures came from missing geometry, another above-threshold rival, NMS or greedy assignment.
- The two Bed boxes occupy overlapping, cropped strips at the edge of a desk scene. The two Sofa boxes belong to the waiting area where several separate chairs resemble one bench. Some Chair targets cover very small visible pieces. Source annotations remain unchanged. Whole-object semantics are uncertain in these cases.
- For each missed Chair, compare its **original** logit plus one to both the threshold logit and the strongest other category on every overlapping query. Five cannot reach threshold. Three more cannot win a vote while reaching threshold. Only **four of 12** are individually possible before suppression and assignment. This is an optimistic ceiling, with no guarantee of simultaneous recovery. The four non-Chair scores are immutable.

| Scored mismatches | Fragment-like | Mixed extent | Duplicate | Weak/no same-label overlap | Total |
|---|---:|---:|---:|---:|---:|
| Chair | 9 | 2 | 1 | 7 | 19 |
| Sofa | 1 | 0 | 0 | 0 | 1 |
| Bed | 5 | 0 | 0 | 0 | 5 |

A fragment has at least 80% of its area within a same-class box and under 60% of that box's area. Mixed extents cover at least 70% of each of two or more same-class targets. The historical duplicate flag takes priority. Weak overlap is below 0.30 IoU after these checks. No remaining FP overlapped another scored object class at IoU ≥0.50. Three of four newly scored FPs were fragment-like. The café and meeting room account for 16/19 Chair FPs. Four Bed fragments correspond to bunk components, one to bedding under netting. The Sofa fragment covers part of a couch. One weak Chair mismatch overlaps a high child's seat, illustrating the taxonomy risk. These observations are hypotheses, never negative labels.

Post-NMS detections rose 284 → 294 overall and 57 → 70 for Chair. The unscored Chair population rose 14 → 24 (11 new box identities, one removed). All remain unresolved. Geometry is unchanged. Exact-box comparisons can count changes in which neighboring query survives as turnover.

## Direct contributions and correction pressure

We used the original per-image top-64 centering on all coordinates. We split the frozen dot product before tanh into visual, Chair, six competing logits and nine description differences. Each omission sets only that term to zero. The original Chair score, centering references and Chair-dependent alias differences remain intact when omitting the direct Chair term. No weights changed. The full CPU reconstruction matched all operating totals and AP exactly, with maximum logit discrepancy 0.000003815. These interventions describe this fitted model and cannot establish the outcome of retraining without a component.

| Frozen replay | TP / FP / FN | AP50 | AP75 | Chair hits on 55 training / 13 diagnostic photos |
|---|---|---:|---:|---:|
| All inputs | 45 / 25 / 16 | 79.31% | 60.67% | 74 / 19 |
| Omit visual | 42 / 25 / 19 | 75.22% | 55.35% | 71 / 17 |
| Omit direct Chair | 45 / 25 / 16 | 79.31% | 60.67% | 74 / 19 |
| Omit six competing logits | 45 / 25 / 16 | 79.37% | 60.69% | 74 / 19 |
| Omit descriptions | 45 / 24 / 16 | 79.30% | 60.67% | 74 / 19 |

On the 84 optimization positives, mean absolute pre-tanh contributions were 1.139 visual, 0.002 direct Chair, 0.009 competitors and 0.014 descriptions. This supports visual adaptation. A one-FP difference on the exposed panel cannot justify deleting descriptions. No new prompts or variant selection.

| Query scope | n | Median signed correction | Median Chair score before → after | Absolute correction ≥0.90 |
|---|---:|---:|---:|---:|
| Assigned positive | 84 | +0.844 | 0.2425 → 0.4225 | 27 |
| Previously missed positive | 16 | +0.504 | 0.0863 → 0.1132 | 1 |
| Trusted scoped negative | 262 | +0.091 | 0.0001215 → 0.0001086 | 0 |
| Isolated Sofa competitor | 10 | −0.051 | 0.0290 → 0.0205 | 0 |
| Development Sofa → Chair vote | 5 | +0.690 | 0.2304 → 0.3737 | 0 |

The median of paired changes and the change of medians need not have the same sign. One active Chair vote switched to Sofa (−0.299). Across 313,200 queries, 146 reached absolute correction 0.90, 17 reached 0.95 and zero reached 0.99. Scoped negatives in 16 regions peaked at 0.0191 → 0.0262, all far below 0.15. They do little to test hard confusions. Training Chair detections rose 138 → 178, while matches rose 70 → 74 of 88. Part-like outputs rose 18 → 27 across 11 → 15 training groups. See [distributions and diagnostic rows](attribution.json). Distribution vectors are minimum, 10th percentile, median, 90th percentile and maximum. Score counts there precede voting and NMS.

## Readiness and the single proposed next experiment

[Metadata-only checks](readiness.json) found **zero qualified independent seven-class rooms**. The 120 historical training-side and 36 development photographs lack complete project scope or independence. The three modern-room records have no annotations. Of 60 reserved slots, 18 provisional photos had image-level flags for just one to five of seven native category IDs. Even seven flags would require semantic and exhaustiveness checks. No reserved pixels or model predictions were opened.

The [independent pilot](independent-pilot.json) specifies 30 separate creator-room components and exhaustive seven-category provider evidence. First obtain separate authorization for metadata and provider contact only, up to 60 records and 16 MB. No contact occurred. Actual image IDs require another approval after rights and isolation checks. No manual user labeling is required.

**Recommended next step** — Verify mask registration and conflicts on the 55 optimization photos before considering [one disabled 11D proposal](phase11d-disabled.json). The [box prefilter](geometry-only.json) found 15 queries near 12 mask-backed objects across 12 groups. Zero pairs are certified. Require six eligible same-object ranking pairs across three groups or stop. The proposal keeps 11B frozen and adds a zero-initialized 512-weight visual correction inside the same bound. It addresses fragment inflation without treating unknown regions as background. No parameter update, download, detector call, deployment or threshold change occurred.

## Reproduction

Parent `2db8d3c`. Frozen adapter SHA-256 `aed0112cf7fbacc61dbf45c629a6985e114ed1d1bfb18626ca22f2dcc2aa6897`. Original OWLv2, 11A, pinned historical weights, prediction contracts, images, masks, training order, 11B weights, original queries and boxes passed the existing preservation verifier. Seven new tests and 18 prior tests passed. The commands below read existing records with GPU visibility disabled.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in tools/phase11b-v1/{evaluate_b,verify_b}.py tools/phase11c-v1/{panel,attribute,readiness11c,feasibility}.py
do
  .venv/bin/python -B "$s" || exit 1
done
for s in tools/phase11{a,b,c}-v1
do
  .venv/bin/python -B -m unittest discover -s "$s" || exit 1
done
```
