# Phase 12C — Real Chair and Sofa competition

**Stop at the evidence gate.** One Chair source group and zero Sofa source groups qualified. Each direction required three. No optimizer, checkpoint, further evaluation, synthetic generation or deployment. Phase 11B remains preferred.

## How to interpret the counts

We replayed 198,000 stored query rows from the 55 real optimization photos in 52 groups. The 13 real diagnostic photos, 19 exposed photos and synthetic families supplied no evidence. Only active native Chair and Couch targets were eligible. No missing annotation supplied a negative.

| Training evidence | Chair targets | Sofa targets |
|---|---:|---:|
| Annotated objects / photos / groups | 88 / 33 / 31 | 30 / 25 / 23 |
| Objects with native masks | 66 | 28 |
| At least one raw query with IoU ≥0.75 | 81 | 30 |
| Original retained opposite label, IoU ≥0.50 | 7 | 2 |
| 11B retained opposite label, IoU ≥0.50 | 4 | 3 |
| 11B opposite label without a correct retained overlap | 3 | 1 |
| Qualified wrong label / material margin loss | 1 / 0 | 0 / 0 |
| Distinct eligible source groups | 1 | 0 |

These are object overlaps, not one-to-one detector performance metrics. A single query can overlap several targets. At IoU ≥0.50, correct retained Chair overlaps changed from 70 to 74 and correct Sofa overlaps held at 25. No originally retained correct Sofa query switched to Chair. The new Chair overlap on a Sofa was a previously subthreshold query near a separate seat. There is no corresponding confirmed training example of the Sofa switch observed in the synthetic den.

### Admission decisions

The plan fixed the existing 0.15 cutoff and 0.50 NMS. It looked for wrong votes even before suppression. We used the Phase 11B competition geometry of IoU ≥0.75 and no second positive at ≥0.25. We also screened restricted and ambiguous regions, mask conflicts and overlapping seating. We conservatively excluded Chair candidates intersecting another Sofa and kept the prohibition on lowering Chair logits over possible seating. Some box overlaps may be harmless in reality. These rules protect against assigning a neighboring object's label. Even without the extra Chair-vs-Sofa contact check, only two Chair groups cleared the prior competition geometry.

- Chair query 1358 on hashed photo 45b8c5399a2e6b1b had IoU 0.870. Its Chair minus Sofa margin improved from −1.936 to −1.656. Its best possible margin under the total +1 Chair bound is −0.936. It supplies a margin gradient direction but cannot flip. No selected error can be fully corrected by this adapter.
- The other four active wrong Chair-query observations across three objects failed on low IoU twice, multiple targets once and another Sofa intersection once. On photo 92384a84085e58c4 the apparent errors in both directions matched neighboring objects better. Query 1435 matched the Chair at 0.919 versus Sofa at 0.513. Query 1189 matched the Sofa at 0.866 versus Chair at 0.583.
- Of three apparent Sofa-to-Chair errors, two fell below 0.75 and one intersected protected seating. For the last one, query 1239, roughly 96% of the query box lay inside a protected Chair box. A real Sofa annotation alone cannot authorize Chair suppression there.
- We measured Sofa minus Chair on identical query IDs. Of 25 originally retained Sofa matches, 12 lost margin, seven materially. We counted erosion of at least the existing 0.25 logit margin or any decline ending below 0.25. Including pre-NMS votes gave eight material cases across eight groups. Four intersected restrictions, three missed the IoU requirement and one had unresolved overlapping annotation evidence. The original 25 remained retained Sofa matches.

The private evidence file retains all object observations. In results.json, count triples are objects, photos and groups. The raw, active and kept fields track opposite-class winners at any score, at 0.15, and after NMS. Each case lists the query, hashed photo, target and group, margins, decisions and exclusion. A selected case denotes evidence only. No loss was activated.

## Checks and resources

The CPU replay matched original boxes, verified all six unchanged logits and the ±1 bound, and reconstructed the original training masks. Zero visual residual reproduced the CPU 11B logits exactly. The maximum absolute difference from the stored GPU result was 0.000003815, within the prior 0.000005 tolerance. Winners and threshold decisions agreed. Training loss and gradient gates were never reached.

Historical fingerprints passed before and after the audit, including the 235-file Phase 12A tree, 525 Phase 12B files, model identities, split, cached features and saved snapshots. Private storage was 135,168 allocated bytes. Zero GPU seconds, detector forwards, epochs, updates, downloads or rendering.

All 16 CPU tests passed including a fresh read-only reconstruction of every training decision. From the project root with private records available, run

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1 \
.venv/bin/python -B -m unittest -v test_evidence_c test_12b
```

The archived 11B exposed-panel reference remains 45 TP, 25 FP, 16 FN, 64.29% precision and 73.77% recall. There is no 12C checkpoint to compare. No new real or synthetic scores and no independent acceptance result.

## Next objective

Assess a class-agnostic instance-quality predictor on cached real training queries. The 94 masked seating targets are an upper bound for screening. Measure how much of a single visible instance a query covers, its tightness against visible bounds, and contamination by other known instances. Ignore ambiguous, incomplete and restricted cases. Predict continuous localization quality on unambiguous positive matches, while freezing class scores. First check source-group coverage and whether this could distinguish useful boxes from mixed-object boxes without losing existing matches. No new experiment has started.
