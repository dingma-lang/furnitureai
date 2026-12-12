# Phase 10E.21 · Original OWLv2 recovered-object diagnostic

11 December 2026 · parent `e4b4277` · authorization consumed

**All six Desks and three Lamps survived at confidence 0.15 and IoU 0.50. Eight survived at IoU 0.75.** The eight photographs were selected for recognizable source annotations. They come from eight training-side groups. All six Desks fill 33–54% of their frames. Two of the three Lamps share one photograph. The observations cannot establish precision, general seven-class performance, or transfer to less visible furniture. Unmatched detections remain unknown.

## Per-instance evidence

Native labels are LVIS v1 desk (361) and lamp (626). Dimensions and areas describe original visible boxes. Queries are zero-based within each photograph. Max IoU examines all 3,600 clipped queries without a score floor. The retained column identifies the highest-scoring correctly classified query at IoU ≥0.50. Every retained query survived class-aware NMS and was also the lowest-cost positive assignment under the historical matching formula. The competitor is the largest other sigmoid score on that query. Scores are uncalibrated.

| COCO | LVIS | Native | Width × height px | Frame | Max query / IoU | Score there | Retained query / IoU | Score | Competitor | Mask inside retained box |
|---:|---:|---|---|---:|---|---:|---|---:|---|---:|
| 110593 | 764252 | desk | 498.47 × 172.69 | 51.55% | 1698 / 0.9467 | 2.908e-07 | 1583 / 0.9056 | 0.4841 | table 0.2021 | 98.8% |
| 139503 | 814271 | desk | 639.72 × 178.88 | 41.78% | 2595 / 0.9245 | 6.163e-05 | 2175 / 0.8722 | 0.5007 | table 0.2410 | 88.0% |
| 254745 | 156540 | desk | 508.32 × 251.69 | 41.65% | 1893 / 0.8195 | 9.6e-05 | 1956 / 0.7454 | 0.5123 | table 0.1521 | 77.5% |
| 306822 | 999899 | lamp | 55.53 × 175.50 | 3.17% | 985 / 0.9439 | 5.321e-06 | 1104 / 0.9211 | 0.3260 | chair 0.0240 | 95.6% |
| 306822 | 999901 | lamp | 39.11 × 123.46 | 1.57% | 1221 / 0.9414 | 0.3233 | 1221 / 0.9414 | 0.3233 | chair 0.0339 | 100.0% |
| 351549 | 351748 | desk | 632.12 × 229.21 | 53.02% | 1897 / 0.9543 | 0.5951 | 1897 / 0.9543 | 0.5951 | table 0.2132 | 99.3% |
| 422792 | 854743 | desk | 500.00 × 201.12 | 53.63% | 1456 / 0.9635 | 0.02204 | 1468 / 0.9514 | 0.5646 | table 0.1668 | 99.2% |
| 489645 | 37748 | desk | 572.68 × 158.01 | 33.11% | 1817 / 0.9783 | 0.4943 | 1817 / 0.9783 | 0.4943 | cabinet 0.1784 | 99.7% |
| 516834 | 952952 | lamp | 101.56 × 252.53 | 15.36% | 347 / 0.9498 | 0.07731 | 407 / 0.9435 | 0.4613 | desk 0.0157 | 100.0% |

The [per-instance results and receipt manifest](results.json) includes all seven scores on each reported query, native category IDs, unclipped overlaps, candidate counts, mask and protection diagnostics, hashes and the 15 one-to-one match outcomes per object. [Threshold details](thresholds.json) provides strongest correctly classified queries and mechanisms for every cutoff. For each photo and category, higher scores match first to the highest-IoU unused target. The two adjacent lamps matched distinct queries. The estimated mask coverage rasterizes the original polygons and counts visible foreground within outward-rounded query edges. It does not measure predicted segmentation quality.

## Threshold sensitivity

| Confidence ≥ | IoU ≥0.30 | IoU ≥0.50 | IoU ≥0.75 |
|---:|---:|---:|---:|
| 0.05 | 9 | 9 | 8 |
| 0.10 | 9 | 9 | 8 |
| 0.15 | 9 | 9 | 8 |
| 0.30 | 9 | 9 | 8 |
| 0.50 | 4 | 4 | 3 |

At 0.15 / 0.50 there were zero localization (A), insufficient confidence (B), competing-category (C), postprocessing (D) or inconclusive (E) misses. At 0.50 / 0.50, the two Desks 764252 and 37748 and all three Lamps fell below the score requirement. No threshold was selected or changed.

At IoU 0.75, all nine objects have geometrically adequate raw queries, even without clipping. Desk 156540 has five clipped queries at this overlap. Query 1956 won with Desk score 0.51235 and IoU 0.74542. The strongest tighter Desk query 1704 reached IoU 0.77793 but scored 0.10358. At confidence 0.15 it fails the score requirement before NMS matters. At 0.05 and 0.10 it clears confidence but overlaps 1956 at 0.56445, exceeding the 0.50 NMS limit. Hence a lower threshold alone cannot recover this stricter match. A single near-boundary ranking case offers weak evidence for generalized box adaptation.

## Positive targets and protected context

The CPU replay used the existing Hungarian cost on the saved original FP32 outputs, with one minus generalized IoU weighted by 2, L1 center-size distance weighted by 5, and the target sigmoid score subtracted. Only the nine E20 positives were considered. Every assignment had the correct top category, at least 0.745 IoU and at least 77% of its rasterized visible mask inside the box. No new source labels or negatives were created.

**Nine query correspondences are plausible. Zero are currently authorized or supported by the old loss gate.** The [historical objective](../phase10e1-v1/objectiveE.py) explicitly accepts only Sofa, Chair and Bed. The geometric calculation does not enable that objective for new classes. E20 remains inactive. No query hit a pre-existing explicit restricted rectangle or prior negative on these eight photos. Preserve the source masks and unknown background. In particular, retain Desk 156540's drawer parts, the foreground Chair across Desk 351748, and the adjacent desk and shade annotations around Lamps 999899 and 999901. Part containment and occlusion do not create duplicate positives or verified negatives. Table was the strongest competitor on five Desks, Cabinet on one. Neither won. No new trusted hard negatives resulted.

## Integration and integrity

- Verified the E20 index and four private output hashes, all eight unchanged photo hashes, individual rights receipts and evidence hashes, LVIS boxes and mask fingerprints, source groups and original training-side assignments. Exclusions used manifest identifiers only. No development or reserved photograph was opened. EXIF orientation was 1 throughout.
- Original local `google/owlv2-base-patch16-ensemble` SHA-256 `e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7`. All 418 stored tensors matched the file before and after. Fingerprints of 418 parameters, two buffers and one derived tensor were unchanged. Historical Phase 5C, E5 and SigLIP 2 checkpoint files passed read-only hash checks. No adapted checkpoint was loaded into a model.
- Original slow OWLv2 processor, RGB, bottom/right square padding, 960 × 960, FP32, fixed ordered prompts from the pinned binding. Each real model input matched its CPU tensor digest. The v2 CandidateCache invoked Owlv2Detector.detect once per photo. A hook captured complete queries atomically in parallel with the existing adapter's candidate path. All eight v2 payloads read back and all 5,863 pre-NMS candidates at the declared 0.001 floor matched the full-query reconstruction in order, label, score and pixel coordinates within numerical tolerance. Only the candidate-cache layer was exercised. No full-scene evaluator ran.
- Raw outputs include 28,800 query IDs, 201,600 class logits and scores, square CXCYWH, unclipped XYXY pixels and clipped normalized coordinates. The historical baseline scales by the original maximum side, clips to the original frame, uses the top class, floor 0.001, same-class IoU suppression above 0.50 and a 300-detection cap. CPU replay used the existing Phase 9 NMS. Complete raw arrays and image-specific receipts remain private under `data/licensed-rooms/diagnostics/phase10e21-v1/`.
- One RTX 4070 Laptop GPU run. Eight forward intents, eight calls, eight completions, zero retries, zero backwards or updates. GPU phase 7.221 s including device transfer and integrity work, synchronized detector calls 3.034 s, worker wall time 13.180 s. Peak allocated 1,977,334,272 bytes (1.842 GiB), reserved 2,654,994,432 bytes (2.473 GiB). Private run allocation 4,624,384 bytes. No downloads or deployment.

## Decision

Keep original OWLv2 unchanged. The recovered examples provide little evidence for broad classifier updates, class-specific recalibration, residual adaptation or box training. **Next action — run one CPU-only Table and Cabinet source-mask qualification pass on existing licensed training-side context**, excluding already adjudicated parts, exposed groups and unresolved multi-unit regions. Require a visible whole table or bounded enclosed cabinet, retain ambiguity as ignored and report only additive instances. The prepared pool still contains one Table and zero Cabinets.

## Read-only reproduction

Seven E21 tests and 34 synthetic pipeline tests passed. The first synthetic suite invocation lacked the repository's src import path. The command below supplies it. Use CPU replay only. The single GPU authorization is spent.

```sh
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src
.venv/bin/python -B -m unittest discover -s tools/phase10e21-v1
.venv/bin/python -B -m unittest discover -s tests -p test_pipeline_reliability.py
.venv/bin/python -B tools/phase10e21-v1/analyze21.py
.venv/bin/python -B tools/phase10e21-v1/detail21.py
```
