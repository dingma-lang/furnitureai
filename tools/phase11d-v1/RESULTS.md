# Phase 11D · Stopped at the evidence gate

**Zero eligible new ranking pairs, objects or source groups.** The frozen [proposal](../phase11c-v1/phase11d-disabled.json) requires six new pairs across at least three optimization groups. The six existing 11B ranking pairs cannot satisfy that requirement. The conditional training authorization did not activate. Keep 11B.

## Qualification

All 15 proposals were reproduced from 11B snapshots and frozen 11C geometry on 12 training photos, 12 native instances and 12 groups. The 55 optimization photos have 158 admitted boxes in 52 source groups. The 13 diagnostic photos retain 46 boxes and 13 groups. The 19 exposed development photos were used only for historical replay. No training label came from either comparison cohort.

The [publisher comparison](publisher.json) matched 166 COCO and 190 LVIS context records on the candidate images, including instance IDs, categories, native arrays and dimensions. All 12 target masks passed the identity, orientation, polygon and registration checks. All proposed second queries were distinct from admitted positives and scoped negatives. The assigned query had better source-box IoU in every case. That comparison alone cannot establish which part of a partly hidden chair is visible.

We rasterized the union of original polygons on the oriented native grid using even-odd scanlines and half-open pixel-center inclusion. This explicit convention can differ at boundaries from other polygon decoders. **Inside** is intersection pixels divided by candidate-box pixels. **Visible** is intersection divided by native mask pixels. Only Inside has an 80% threshold. Overlap checks include other seating, ignored and restricted boxes, possible cross-publisher aliases, protected furniture and legacy regions. Exact own-positive boxes are exempt. Conflicts are conservative warnings, and overlapping annotations can refer to the same physical seat. We did not merge them.

All rows below remain **protected**. The observations are assistant review of local training photos, with no human attestation. The [full record](qualification.json) preserves original instance references, group digests, pixel counts and separate conflicts for each query. Scores are Chair probabilities even when another category wins. The first value in each pair is the assigned whole query.

| # | Instance | Query IDs | Box IoU | Chair scores | Inside | Visible | Evidence |
|---|---|---|---|---|---:|---:|---|
| 1 | COCO:104986 | 1107 / 1232 | 0.8652 / 0.4165 | 0.447 / 0.221 | 21.70% | 40.65% | Right portion of the occupied wooden chair. A person obscures the middle and another chair crosses the lower region. |
| 2 | COCO:104986 | 1107 / 1165 | 0.8652 / 0.3654 | 0.447 / 0.162 | 41.15% | 58.68% | Left visible portion of the same occupied chair. Disconnected mask components and the foreground chair prevent clean attribution. |
| 3 | COCO:100718 | 724 / 790 | 0.8877 / 0.4999 | 0.311 / 0.227 | 91.40% | 66.06% | Right portion of a slatted dining-chair back. Table and papers hide the seat. The assigned whole box crosses the restricted table and the smaller box is almost at 0.50 IoU. |
| 4 | COCO:110534 | 1096 / 1098 | 0.7973 / 0.0857 | 0.033 / 0.326 | 62.34% | 17.57% | A separate back is visible behind the sofa. The broad COCO box spans two LVIS chair extents. Whole query votes Table. Protect a potentially distinct seat. |
| 5 | COCO:109780 | 1730 / 1497 | 0.8921 / 0.3393 | 0.454 / 0.241 | 45.85% | 43.52% | Upper rocking-chair area includes open rails and background. Possible cross-source armchair alias, with sofa overlap. |
| 6 | COCO:373860 | 1402 / 1280 | 0.9649 / 0.2634 | 0.472 / 0.424 | 59.02% | 51.04% | Back of a slatted chair between bed and table. Bed hides its lower extent. The box also contains gaps between slats. |
| 7 | COCO:373860 | 1402 / 1466 | 0.9649 / 0.2549 | 0.472 / 0.158 | 53.69% | 46.22% | Seat cushion of the same chair beside the bed. The visible extent is interrupted by bedding. |
| 8 | COCO:2120643 | 810 / 1239 | 0.9177 / 0.1455 | 0.476 / 0.342 | 60.03% | 22.07% | Booth cushion with a separate overlapping Couch label. A seated person and table obscure the seat. |
| 9 | COCO:2120643 | 810 / 689 | 0.9177 / 0.4416 | 0.476 / 0.252 | 70.86% | 76.35% | Booth divider or back. Unclear Chair versus connected bench identity, table overlap and a competing Couch annotation. |
| 10 | LVIS:839538 | 1923 / 2043 | 0.9333 / 0.4113 | 0.393 / 0.289 | 51.45% | 96.91% | Small seat below a dressing table, obscured by bed and desk. The smaller query covers almost all visible instance pixels. COCO and LVIS extents differ. |
| 11 | COCO:290154 | 1049 / 988 | 0.8751 / 0.3384 | 0.605 / 0.262 | 46.71% | 52.37% | Small chair near a dressing table. Bed and desk obscure the outline. Thin back and legs give limited support. |
| 12 | COCO:103919 | 1221 / 1220 | 0.7825 / 0.4617 | 0.334 / 0.448 | 72.92% | 60.87% | Very narrow chair-back strip behind a sofa beside the dining table. The source box is about 12 pixels high. Protect the visible portion. |
| 13 | COCO:290042 | 758 / 818 | 0.8757 / 0.4977 | 0.424 / 0.167 | 77.73% | 85.13% | Dark dining chair behind smaller seating. Adjacent Chair and table boxes cross the query. Most visible target pixels are already covered. |
| 14 | COCO:381583 | 1923 / 1744 | 0.9674 / 0.4721 | 0.445 / 0.211 | 45.87% | 67.32% | Left narrow chair back at the desk. Bag obscures the lower section and another chair is nearby. The visible back may be legitimate. |
| 15 | COCO:101031 | 1374 / 1431 | 0.9606 / 0.3959 | 0.603 / 0.155 | 40.05% | 38.68% | Dim back-room chair below the table. The query includes open space between legs and the desk or table area. |

Fourteen candidates fail the mask threshold. For #3, 5,411 of 5,920 candidate pixels fall in the Chair mask. Its assigned whole query overlaps a restricted dining table, and the seat is obscured. Its candidate IoU is 0.499935. Even if the whole-box restriction were disregarded, only one group could pass the mask test. #10 covers 96.91% of the visible mask despite low IoU. #4 may correspond to a different chair. None became a background example.

Over the 15 candidate comparisons before deduplication, median whole / candidate IoU was 0.892 / 0.396, median Chair score 0.447 / 0.241, and median paired score gap +0.223. Thirteen whole queries already outranked their candidates. Both reversed rankings (#4 and #12) lack clear evidence. Median candidate area was 41.13% of the source box. No accepted-pair distribution or group weights exist. The qualifier retains at most one eligible candidate per object by descending score, then lower query ID.

## Frozen CPU replay

| Endpoint | Precision | Recall | AP50 | AP75 | TP / FP / FN | Chair P / R | Precision at 42/61 recall |
|---|---:|---:|---:|---:|---|---|---:|
| Original OWLv2 | 62.69% | 68.85% | 74.99% | 55.28% | 42 / 25 / 19 | 55.81% / 61.54% | 68.85% |
| 11A | 62.69% | 68.85% | 74.99% | 55.27% | 42 / 25 / 19 | 55.81% / 61.54% | 70.00% |
| 11B | 64.29% | 73.77% | 79.31% | 60.67% | 45 / 25 / 16 | 58.70% / 69.23% | 80.77% |
| 11D | — | — | — | — | No endpoint | — | — |

These are exposed-panel metrics under the original 0.15 confidence and 0.50 NMS protocol. The 11B diagnostic Chair counts remain 19/27 at IoU 0.50 and 16/27 at 0.75. Its three development gains are concentrated in one photo, with nine scored fragment-like Chair mismatches and ten additional net unscored Chair predictions. No 11D metrics, recoveries, regressions, false positives or changes in unresolved detections can be measured.

## Safety and next decision

- Parent `02455bd`. Frozen 11B SHA-256 `aed0112cf7fbacc61dbf45c629a6985e114ed1d1bfb18626ca22f2dcc2aa6897`. Original detector, 11A, 11B, pinned historical checkpoints, split, supervision and saved predictions passed existing verification.
- Gates 1–3 passed for historical replay, cohort identity and native mask registration. Individual mask eligibility and protected-region checks feed gate 4, which failed. No new adapter was initialized. Initial equivalence, gradient, trainable scope and bound checks for a new model were never reached. No training path was enabled.
- Zero detector forwards, epochs, optimizer updates, GPU time or private run outputs. No loss, gradient, saturation or VRAM measurements. No acquisition, reserved-set scoring, new checkpoint, annotation edits or deployment.
- Next action for separate approval: expand the optimization-only evidence pool with source-masked, well-separated whole chairs. Require native visible-instance masks, clear object boundaries, no protected overlaps and a repeat of this same six-pair / three-group gate. Do not lower the threshold or mine exposed-panel errors.

## CPU verification

All 33 tests passed (8 Phase 11D, 7 Phase 11C, 10 Phase 11B and 8 Phase 11A). The new tests cover polygon union, empty and invalid masks, diagnostic exclusion, overlap protection, deduplication, gate minima and exact replay.


Run with the original local inputs. The publisher check streams the original annotation files. No command updates a published result.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B tools/phase11b-v1/evaluate_b.py
.venv/bin/python -B tools/phase11b-v1/verify_b.py
.venv/bin/python -B tools/phase11d-v1/evidence.py --publisher
for phase in phase11d-v1 phase11c-v1 phase11b-v1 phase11a-v1
do
  .venv/bin/python -B -m unittest discover -s tools/"$phase" || exit 1
done
```
