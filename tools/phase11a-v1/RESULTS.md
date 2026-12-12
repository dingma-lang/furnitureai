# Phase 11A · Fresh bounded residual training

11 December 2026 · parent `f465383` · one completed run · decision **C, ineffective adaptation**

The fixed fifth epoch preserved all 42 historical development matches and all 25 scored false positives. It recovered zero missed objects and lost zero existing matches. Precision exceeded 60%, as it already did originally. Recall did not improve beyond the baseline of 42/61. AP75 fell 0.0062 percentage points. No independent acceptance claim is supported.

[Predeclared training configuration and hashed split](protocol.json) · [Full compact measurements](results.json)

## Why this design

C8 corrected classification yielded 6.86% precision and 95.08% recall after widespread score inflation. Phase 10D preserved the original operating point while losing 4.62 AP75 points from box changes. E5 selective distillation still produced 573 scored false positives and 8.76% precision. The E21 original recognized all nine recovered Desk/Lamp positives at .50 IoU. E22 added 17 objects, with 14 original hits, a single wardrobe and no new trusted hard negatives. These results motivated a frozen original with limited relative corrections. No distillation, box optimization, E23 experiment, threshold change or alternate endpoint was used.

## Evidence and split

The frozen private parent SHA-256 was `4aa261d7cc018efd20cb79eecf98a334c462f09e2f00532b84945cedd170d9aa`. E22 reconstruction matched the original 210 boxes and 165 masks, the photograph-specific saved rights and attribution evidence, native records, image hashes, oriented dimensions, group exclusions and prior partitions. No new rights clearance was inferred. The manifest retains 186 restrictions and 41 scoped Chair-negative entries. All 1,344 separate machine proposals remain inactive. Completeness remains unknown.

- COCO 122414, 120066, 1965366, 1617903 and 2132318 each match an ignored historical region at the same extent. All five boxes and their masks are excluded from targets.
- Open Images nightstand 664453e01ba8fbb24713 also overlaps restricted Desk 843489c87c46a1dfdab4 at IoU .959. Its unresolved class conflict excludes it. This extra exclusion triggered recomputation of the preliminary split using the identical label-only rule before training.
- The sole wardrobe has documented same-unit aliases. It supplies a positive only. Its alternate labels stay protected. The other bedside Table and two coffee tables have same-object aliases already resolved by E22. Earlier restrictions remain in force for negative, ranking and category competition terms. The two known overlapping lampshades are parts of the E20 Lamp positives. Positive eligibility follows the qualified whole object. Using a context-overlap veto on every positive would have erased the entire Cabinet and Lamp supervision.

Seed 11061 selects the first 13-group draw meeting a fixed class-count window. Identity sets include creator groups, known aliases, source IDs, image IDs and hashes. All 65 known groups remain distinct across splits. Physical scene independence is not proven. No selection used exposed panel results. The 13 diagnostic photos are training-side examples used only for final positive coverage. They are not independent acceptance material.

| Category | Admitted | Training boxes | Matched positive terms per epoch | Diagnostic targets | Original hits .50 / .75 | Adapter hits .50 / .75 |
|---|---:|---:|---:|---:|---:|---:|
| Sofa | 40 | 30 | 29 | 10 | 10 / 10 | 10 / 10 |
| Chair | 115 | 88 | 84 | 27 | 17 / 14 | 17 / 14 |
| Table | 11 | 8 | 7 | 3 | 3 / 3 | 3 / 3 |
| Bed | 28 | 24 | 24 | 4 | 3 / 2 | 3 / 2 |
| Desk | 6 | 5 | 5 | 1 | 1 / 1 | 1 / 1 |
| Cabinet | 1 | 1 | 1 | 0 | unavailable | unavailable |
| Lamp | 3 | 2 | 2 | 1 | 1 / 1 | 1 / 1 |
| Total | 204 | 158 | 152 | 46 | 35 / 31 | 35 / 31 |

Training used 55 photos, 52 groups, 119 masks and 30 scoped negative regions. Diagnostics used 13 photos, 13 groups, 41 masks and 11 held-out regions. Masks were preserved as provenance. The objective used boxes and trusted negative interiors. The single Cabinet group stayed in training. No seven-category precision was calculated.

## Frozen features and objective

The original OWLv2 safetensors SHA-256 is `e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7`. All 418 original parameters, both buffers and the derived tensor were fingerprinted. The complete model stayed in evaluation mode with gradients disabled. Original predictions were reused for 59 optimization photos from the E1 index (FP16 forward, FP32 arrays), eight E21 photos and 19 original FP32 development photos. Only COCO 208995 needed a new original FP32 detector forward. It used the validated v2 candidate cache plus atomic full-query storage. The historical mixed capture precision limits fine comparisons. The adapter and losses used FP32.

Per query, concatenate seven tanh(logit/8) values, seven sigmoid scores, four square-frame center/size coordinates and two bounded center offsets from the 60×60 query grid. These 20 frozen features carry no independent visual appearance embedding. Two bias-free matrices (20×32 and 32×7) with tanh hidden and output activations give 864 parameters. Only the second matrix starts at zero. For output u, set v = u − mean(u) across classes and add 0.5 v / max(1, max|v|) to the original logits. One inward FP32 step guards addition rounding at the cap. There is no global offset. Disabled mode returns the original tensor. All 87 original logit tensors matched exactly at initialization. GPU class winners and scores on the 19 development rows also matched exactly.

- Match original queries once by the historical Hungarian cost, negative sigmoid target score plus 5× L1 and 2× GIoU loss. Require IoU ≥.50 to exactly one admitted object. Two weak overlaps and four ambiguous matches did not supply positive terms.
- Average positive softplus(−target logit), coefficient .25. For 71 clean isolated matches at IoU ≥.75 compare the target against the strongest original alternative with softplus(.25 + rival − target), coefficient .5.
- For eight clean pairs, both queries uniquely localize the same object at IoU ≥.50, the tighter one reaches .75, and the gap is at least .10. Both originally vote for the target at score ≥.01. Compare the tighter query with the strongest competing query by softplus(.25 + lower-quality logit − tighter logit), coefficient 1. No background label is assigned. Competition and ranking exclude queries with substantial overlap with restricted or unresolved context.
- Use .5 times mean softplus(Chair logit) for 262 fully contained queries from 16 training regions, excluding any overlap with protected objects, historical restrictions or positive targets. Unmatched regions supply no implicit negatives. Add mean squared logit correction with coefficient 1.
- Average each term per photo. Multiply the sum by 55/(52 × photos in group). Present every training photo once per epoch in seed-plus-epoch order. Batch four, last batch three. AdamW at 1e-4, betas .9/.999, epsilon 1e-8, decay .01, gradient clip 1. No sweep. The full preflight backward pass used zero updates. The initial hidden gradient was zero as expected with a zero output matrix. Output gradient norm was .06485.

| Epoch | Updates | Positive | Competition | Rank | Negative | Regularizer | Weighted total | Mean / max gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 3.10789 | .27785 | .21233 | .0000971 | .0000030 | 1.08698 | .1007 / .2351 |
| 2 | 28 | 3.10597 | .27743 | .21230 | .0000975 | .0000222 | 1.08628 | .0980 / .2134 |
| 3 | 42 | 3.10403 | .27700 | .21226 | .0000979 | .0000675 | 1.08558 | .0991 / .1789 |
| 4 | 56 | 3.10197 | .27644 | .21222 | .0000983 | .0001421 | 1.08481 | .0938 / .1658 |
| 5 | 70 | 3.09976 | .27590 | .21218 | .0000987 | .0002519 | 1.08405 | .1059 / .1882 |

## Exposed development comparison

Historical top class, confidence .15, .001 candidate floor, class-aware NMS IoU .50 and 300 limit, unchanged scope masks and 101-point AP. Saved final outputs were written before CPU scoring. Only Sofa, Chair and Bed have scored ground truth here.

| Model | Precision | Recall | TP / FP / FN | AP50 | AP75 | Precision at ≥42/61 recall |
|---|---:|---:|---:|---:|---:|---:|
| Original | 62.69% | 68.85% | 42 / 25 / 19 | 74.9881% | 55.2776% | 68.85% |
| Residual | 62.69% | 68.85% | 42 / 25 / 19 | 74.9926% | 55.2714% | 70.00% |

The curve envelope went from 42/19 TP/FP to 42/18 at matched recall. The operating point stayed fixed. There were no recovered or newly missed objects, new or removed scored false positives, box switches among the 42 shared matches, or .75 crossings. Mean matched IoU change was zero. Both retained one scored duplicate Chair FP.

| Class | Both TP / FP / FN | Both precision / recall | AP50 original → residual | AP75 original → residual |
|---|---:|---:|---:|---:|
| Sofa | 11 / 1 / 2 | 91.67% / 84.62% | 90.099 → 90.099 | 69.307 → 69.307 |
| Chair | 24 / 19 / 15 | 55.81% / 61.54% | 55.459 → 55.473 | 31.745 → 31.727 |
| Bed | 7 / 5 / 2 | 58.33% / 77.78% | 79.406 → 79.406 | 64.781 → 64.781 |

Raw top scores ≥.15 went from 323 to 322. Post-NMS counts went from 284 to 282, entirely from two fewer unscored Cabinet predictions. Unknown unmatched counts were 217 and 215. Median / p90 scores went from .3700 / .5416 to .3733 / .5447 for TPs and .1973 / .3081 to .1998 / .3114 for scored FPs. The score distributions moved together. No shared confidence explosion occurred.

Across 478,800 development logit corrections, median absolute change was .017396, p90 .024042, p99 .028882 and maximum .032661. None reached .495. Mean shared change was 1.13e−9. The largest absolute per-query mean was 1.09e−6. Mean changes in order were Sofa +.01729, Chair +.02455, Table −.01684, Bed +.01851, Desk −.01119, Cabinet −.02049, Lamp −.01183. The signs were consistent across queries within each class. 1,256 of 68,400 query winners changed. This looks like small relative class preferences with little object-specific discrimination. Independent seven-class effects remain unknown.

For each original miss, inspect every raw query reaching .50 IoU. Eleven misses (seven Chairs, two Beds and two Sofas) have peak correct-class logit below log(.15/.85) − .5. Even the allowed maximum cannot bring those queries to threshold with fixed geometry. Six other Chairs have a target score reaching threshold but lose the class vote. Two Chairs fall below threshold within the theoretical correction range. The weak scoped negative terms and limited ranking evidence provided little separation. This post hoc diagnostic must not become a tuning set.

**Next action.** Build a training-only set of difficult, source-verified Chair positives and visually similar verified non-Chair regions, including occlusions and seating stools, with independent source groups reserved before scoring. Prioritize examples near real competing predictions. Keep original OWLv2 in place. No further run is authorized.

## Integrity and local recovery

- RTX 4070 Laptop GPU. One forward, 70 updates, 5 epochs. Timed GPU-stage wall interval including checks and final predictions 9.917 s. Peak allocated 1,977,334,272 bytes, reserved 2,690,646,016 bytes. Private outputs after CPU analysis 12,144,640 bytes.
- Local endpoint `data/open-images/experiments/phase11a-v1/adapter.pt`, SHA-256 `6ac4083887b4dcd136961a8976a53b0aec27a8ba20d7892a9b102fbe20fdcdd5`. Only adapter weights and binding metadata are stored. Disable with `enabled=False` or omit the adapter. No production change requires rollback.
- 25 tests passed across E21, E22 and 11A. E18 verified four historical checkpoint hashes. E22 replay matched input and output digests. Post-run verification checked all 68 query bindings, 55 training masks, every update and 32 endpoint predictions against CPU adapter replay within 5e−6 absolute logit tolerance. The original detector remained unchanged. Reserved images were not used.
- Only local CPU verification is needed to recheck this run. The launcher is single-use and refuses an existing run directory.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src HF_HUB_OFFLINE=1
.venv/bin/python -B -m unittest discover -s tools/phase11a-v1
.venv/bin/python -B tools/phase11a-v1/verify11.py
```
