# Phase 9 evidence for targeted crops

Sources include the [historical report](../../reports/phase9-multiview-v1/report.md), [timing summary](../../reports/phase9-multiview-v1/summary.csv), [view mapping](../phase9-v1/infer.py), [merge rules](../phase9-v1/fusion.py), and SHA-256 checked private prediction records under `phase9-multiview-v1/{passes,evaluations}/exposed/`. This review used saved outputs only. No images were opened.

The 18 exposed photographs had 41 scoped targets. The adapted model here is **Phase 5C**. The experiment predates Phase 11B. Uniform tiling added four overlapping corner crops covering 62.5% of each image dimension, each processed at 960. Operating cutoff 0.15, class NMS 0.50.

| Model and method | TP/FP/FN | Duplicate FP | Fragment flags | Outputs ≥0.15 | AP75 | Inference s/photo |
|---|---:|---:|---:|---:|---:|---:|
| Original full | 28/101/13 | 2 | 9 | 228 | 51.91% | 0.425 |
| Original guarded tiles | 28/101/13 | 2 | 9 | 228 | 51.91% | 1.725 |
| Adapted full | 29/67/12 | 3 | 7 | 181 | 53.60% | 0.364 |
| Adapted guarded tiles | 29/68/12 | 3 | 7 | 182 | 53.59% | 1.705 |
| Adapted scale NMS | 30/116/11 | 7 | 12 | 276 | 50.56% | 1.161 |

Times use the CSV's mean inference pipeline seconds, excluding loading and analysis. Guarded tiles added about 1.30–1.34 s/photo. Fragment flags count targets with two or more geometrically plausible fragments. Outputs include unknowns. These incomplete native annotations cannot confirm real-world precision.

## Edge and score audit

- The coordinate fixtures for fractional crop bounds, offsets and flip inversion passed. Phase 9 used actual rounded integer regions, but mapped predictions before clipping to the local crop. Global clipping allowed some boxes to extend outside their tile. Of 500 original and 404 adapted post-NMS tile proposals at ≥0.15, respectively 102 and 147 exceeded their tile, all flagged. Including proposals within 2.5% of an internal edge, the guard excluded 248/500 and 241/404. There is no evidence that a beyond-tile box survived the guard. The saved data indicate a clipping limitation. No systematic offset was established.
- For each remaining ≥0.15 interior proposal, pair it to the highest-IoU same-class full-frame proposal at IoU ≥0.50, including scores down to 0.001. Multiple crops may match the same full proposal. Original tile scores rose in 159/250 pairs and fell in 91, with median change +0.0227. Adapted scores rose in 122/160 and fell in 38, with median change +0.0315. The tile-side cutoff conditions these comparisons. No score calibration or independent evidence follows.
- Among those pairs, 42 original and 32 adapted full scores fell below 0.15. Phase 9 vetoed additions overlapping any same-class full proposal at IoU ≥0.30, even below operating confidence. Remaining candidates required crop score ≥0.25 and area ≤20% of the photograph. Only one adapted Desk survived as a scored FP (0.2843). No new TP survived.

Scale NMS amplified duplicates. Weighted scale fusion cut adapted FP to 54 with unchanged recall, but hurt Bed, Cabinet and Lamp AP75. Flip agreement lost a Cabinet match and lowered Table AP75. On the separate historical fresh comparison, flip agreement lost seven TPs and reduced the precision envelope at 106/126 recall from 52.22% to 34.53%.

**Design implications.** Select padded regions with headroom to improve effective scale. Clip locally, guard artificial edges and protect original-frame detections. Treat subthreshold full-frame support as a possible corroborating cue. Preserve query provenance and measure both candidate gains and residual duplicate or fragment costs.
