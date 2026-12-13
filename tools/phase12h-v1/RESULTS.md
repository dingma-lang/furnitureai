# Phase 12H • Grounding DINO Tiny versus Phase 11B

**Decision B. Grounding DINO provides complementary evidence.** Keep Phase 11B as the preferred experimental detector. At the historical 0.15 cutoff DINO localized many shared objects more accurately and found some different Chairs, but lost more existing matches than it gained on the 19-photo panel. At equal 45/61 recall it incurred 44 scored false positives versus 16 for 11B. The evidence does not justify replacement.

**One next direction.** Propose a separately authorized conservative dual-detector fusion test that preserves 11B decisions by default and measures whether same-category DINO box agreement can improve localization without losing correct objects. No fusion rule was implemented, tuned or run here.

[All results and object matches](results.json) · [Photographs and source groups](frames.csv) · [All 8,182 PR steps](precision-recall.csv) · [Offline category charts](categories.html) · [Protocol](plan.json) · [Model provenance](provenance.json)

## Exposed development panel

These 19 photographs support the historical scoped Chair, Sofa and Bed protocol with 61 admitted positives. Positives and explicit negatives retain the historical native coverage and ignore rules. Precision uses only scored predictions. AP uses the historical class average with 101 recall points. Neither cohort is independent acceptance data.

| Detector at 0.15 | TP/FP/FN | Precision | Recall | AP50 | AP75 | Unscored | Duplicate FP | Fragment FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original OWLv2 | 42/25/19 | 62.69% | 68.85% | 74.99% | 55.28% | 217 | 1 | 12 |
| Phase 11B | 45/25/16 | 64.29% | 73.77% | 79.31% | 60.67% | 224 | 1 | 15 |
| Phase 12D | 45/25/16 | 64.29% | 73.77% | 79.46% | 60.78% | 226 | 1 | 15 |
| DINO Tiny | 42/30/19 | 58.33% | 68.85% | 77.79% | 66.89% | 266 | 0 | 15 |

At equal numeric cutoff 11B produced 294 detections and DINO 338. DINO's extra scored errors concentrate in Chair (26 versus 19). It scored one fewer FP each for Bed and Sofa. A fragment flag means a surplus same-label box below 0.50 IoU with at least 80% of its area inside a known object and area under 60% of that object. Geometry alone cannot prove a fragment. Unscored outputs are unresolved.

| Class | Detector | TP/FP/FN | Precision | Recall | AP50 | AP75 |
|---|---|---:|---:|---:|---:|---:|
| Chair | Original | 24/19/15 | 55.81% | 61.54% | 55.46% | 31.75% |
| Chair | 11B | 27/19/12 | 58.70% | 69.23% | 68.43% | 40.99% |
| Chair | 12D | 27/19/12 | 58.70% | 69.23% | 68.89% | 41.32% |
| Chair | DINO | 25/26/14 | 49.02% | 64.10% | 69.52% | 54.12% |
| Sofa | Original | 11/1/2 | 91.67% | 84.62% | 90.10% | 69.31% |
| Sofa | 11B and 12D | 11/1/2 | 91.67% | 84.62% | 90.10% | 76.24% |
| Sofa | DINO | 10/0/3 | 100% | 76.92% | 82.05% | 69.31% |
| Bed | Original, 11B and 12D | 7/5/2 | 58.33% | 77.78% | 79.41% | 64.78% |
| Bed | DINO | 7/4/2 | 63.64% | 77.78% | 81.81% | 77.23% |

### Calibration and ranking

The [12E definitions](../phase12e-v1/RECALL.md) use observed score-tie groups at IoU 0.50 with no interpolation. Exact precision maximizes precision at the requested integer TP count. The four recall columns show the highest observed recall at or above the indicated precision. These are retrospective diagnostics. The 0.15 numerical cutoffs do not imply equal calibration.

| Detector | Precision at 42/61 | Precision at 45/61 | R at 60% P | R at 65% P | R at 70% P | R at 80% P |
|---|---:|---:|---:|---:|---:|---:|
| Original | 68.85% | 27.27% | 68.85% | 68.85% | 67.21% | 62.30% |
| 11B | 80.77% | 73.77% | 73.77% | 73.77% | 73.77% | 70.49% |
| 12D | 84.00% | 76.27% | 73.77% | 73.77% | 73.77% | 72.13% |
| DINO | 70.00% | 50.56% | 68.85% | 68.85% | 68.85% | 67.21% |

![Pooled PR curves at two overlap requirements](precision-recall.svg)

Dots indicate 0.15 and can overlap. Lines connect observed points for readability. Curves include all scored steps down to the historical 0.001 floor after same-class NMS at 0.50 and the 300-output cap.

### Published operating points

The installed Transformers 4.57.6 processor uses a strict maximum token score above 0.25 and extracts tokens strictly above 0.25. It performs no NMS. The model card gives a different example with 0.40 and 0.30. Its older box_threshold argument maps to the installed threshold keyword. Both references require a complete unambiguous category interpretation. The two NMS rows also apply the project's common suppression rule.

| DINO reference | Mapped outputs | TP/FP/FN | Precision | Recall | Unscored |
|---|---:|---:|---:|---:|---:|
| Installed defaults before NMS | 166 | 39/7/22 | 84.78% | 63.93% | 120 |
| Installed defaults with NMS | 149 | 38/4/23 | 90.48% | 62.30% | 107 |
| Model-card example before NMS | 87 | 27/0/34 | 100% | 44.26% | 60 |
| Model-card example with NMS | 86 | 27/0/34 | 100% | 44.26% | 59 |

At defaults, 365 raw queries cleared the box threshold. Only 166 had a valid, complete, single-category interpretation. The other 199 were withheld before NMS. The high precision is conditional on those exclusions and the narrow scoring scope. With NMS the default Chair point is 21/4/18 (84.00% precision, 53.85% recall). No deployment threshold was selected.

## Real diagnostic cohort

Only known-object coverage is available on these 13 photographs. Precision, AP and scored FP counts are unsupported. Counts below are matches at IoU 0.50, with the total at 0.75 shown separately. No Cabinet target is available.

| Detector | Chair /27 | Sofa /10 | Table /3 | Bed /4 | Desk /1 | Lamp /1 | Total /46 | At .75 | Unscored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 17 | 10 | 3 | 3 | 1 | 1 | 35 | 31 | 138 |
| 11B | 19 | 10 | 3 | 3 | 1 | 1 | 37 | 33 | 147 |
| 12D | 19 | 10 | 3 | 3 | 1 | 1 | 37 | 33 | 148 |
| DINO at 0.15 | 19 | 10 | 2 | 4 | 1 | 1 | 37 | 30 | 235 |
| DINO defaults with NMS | 15 | 9 | 1 | 4 | 1 | 1 | 31 | 25 | 90 |

DINO at 0.15 produced 272 detections versus 184 for 11B. Fragment candidates increased from 17 to 27. Both had zero duplicate candidates. DINO retained three of four explicitly flagged partial matches. Its 68 Cabinet outputs cannot be judged from zero known Cabinet targets. At default thresholds 143 of 244 queries could be mapped before NMS.

## Complementary matches and limitations

| Cohort and IoU | Both | 11B only | DINO only | Neither | One-to-one active union ceiling |
|---|---:|---:|---:|---:|---:|
| Diagnostic .50 | 32 | 5 | 5 | 4 | 42/46 |
| Diagnostic .75 | 27 | 6 | 3 | 10 | 36/46 |
| Exposed .50 | 39 | 6 | 3 | 13 | 48/61 |
| Exposed .75 | 30 | 6 | 9 | 16 | 45/61 |

The last column uses ground truth for maximum bipartite matching on the combined 0.15 detections with original class assignments, one capacity per box and one per target. Exact box copies share capacity. This is an oracle upper bound. No combined detector was executed and there is no ensemble precision estimate.

- On the exposed panel, DINO alone found three Chairs across two groups. It missed five Chairs and one Sofa matched by 11B across four groups. It retained all 11 flagged partial matches. Localization improved on 33 of 39 shared targets with mean IoU change +0.0716, including +0.0925 for 22 shared Chairs.
- On diagnostic photos, DINO alone found four Chairs and one Bed across four groups. It lost four Chairs and one Table across five groups. Shared IoU improved on 20 of 32 targets with mean change +0.0128. The lower number of .75 matches on this cohort limits the localization conclusion.
- Raw-query analysis of exposed DINO misses identified seven ambiguous or vetoed cases, five below-score cases, six category losses (five Chair to Sofa and one Bed to Chair), and one filtering or assignment case. The three exposed 11B misses DINO recovered were all below-score cases for 11B. On diagnostic images DINO lost a Table to Desk and a Chair to Sofa. The panel does not score Desk precision. Overlapping real objects can contribute to these assignments.

## Model, mapping and reproducibility

[IDEA-Research's pinned Hugging Face card](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) declares Apache 2.0. The [official repository](https://github.com/IDEA-Research/GroundingDINO) publishes the [Apache 2.0 license](https://github.com/IDEA-Research/GroundingDINO/blob/main/LICENSE) and lists O365, GoldG and Cap4M for GroundingDINO-T. The available records do not independently establish per-image pretraining rights, complete checkpoint lineage, absence of benchmark overlap or downstream commercial clearance. Preserve license, attribution and applicable notices on redistribution. No proprietary images or weights are published.

The pinned 689,359,096-byte safetensors file matched the published LFS SHA-256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`. Git blob identities verified all eight small Hub files. Metadata, redirects, license and files consumed **690,328,520 response-body bytes** in the project downloader. TLS overhead, Git traffic and separate documentation browsing are outside that payload count. No acquisition retries. New private allocation was **753,840,128 bytes**. The copy lives in the ignored `data/open-images/experiments/phase12h-v1/` directory.

The Tiny configuration uses a Swin backbone, BERT text encoder, six encoder and six decoder layers, 900 queries and 172,249,090 loaded parameters. Local Python 3.14.4, Torch 2.14.1+cu132, CUDA 13.2 and Transformers 4.57.6 loaded all weights without missing or unexpected keys. Only standard local code was used, with remote execution disabled. The native processor uses RGB, shorter edge 800, longer edge capped at 1333, bilinear resizing, 1/255 rescaling and ImageNet normalization. Single-image batches had no padded image pixels. All image hashes, native frames, upright EXIF status, group IDs, processor tensor digests and historical annotation scopes were checked.

The fixed prompt was `sofa. couch. chair. armchair. seating stool. bar stool. table. bed. desk. cabinet. lamp. footstool. ottoman. step stool. cabinet door. drawer front. cabinet handle.`

- Fast BERT offsets partitioned all 44 token positions into ordered spans, punctuation and special tokens. Couch maps to Sofa. Armchair, seating stool and bar stool map to Chair. Desk and Table stay separate. The last six phrases serve only as exclusions. Bare stool, component words and generic lighting do not map automatically.
- For the historical curve, use the minimum sigmoid probability within each complete phrase and maximum across aliases. Ignore punctuation and special tokens. Withhold tied category winners, multiple complete positive categories above 0.25 and exclusion scores above 0.25 or at least as high as the winner. The historical 0.15 point uses the same mapping as the full curve. No 0.25 text-extraction floor removes otherwise unique 0.15–0.25 phrases. In the 13/19 cohorts, 71/119 above-cutoff raw queries were unresolved before NMS. Exclusions reduce risk but cannot guarantee semantic correctness.
- Native reference rows use the installed token extraction, including exact text verification. Require all selected lexical tokens to form complete positive phrases of one class without any exclusion hits. Label projection and historical NMS are separate operations.
- The frozen configuration digest is `266db49bd4dbee65cc5829c3edd87238147a20d4b642297881faeb0d3f51bbbe`. Raw normalized CXCYWH, original pixel XYXY, clipped normalized boxes, query IDs, token logits, probabilities, mapped scores and unresolved flags were saved atomically. Every active logit was finite. The 212 unused token slots had the expected negative-infinity sentinel and exactly zero probability. Coordinate conversions agreed within 0.000069 px.

The RTX 4070 Laptop GPU completed 32 forwards including the first diagnostic smoke photograph. Peak allocation was 2,103,285,760 bytes (1.96 GiB), peak reservation 2,554,331,136 bytes. The GPU stage lasted 16.15 s including setup and integrity checks. Synchronized forward time averaged 344 ms, or 294 ms excluding the first 1.876 s call. Measured additional processing averaged 388 ms/photo including decode, preprocessing, transfer and postprocessing, excluding cache publication and separate tensor checks. 11B came from cache. This is the cost of an additional DINO pass, without a contemporaneous 11B timing comparison.

Thirty CPU tests passed, including a full replay of metrics and PR steps, both published postprocessors on stored logits, synthetic exclusions and coordinates, one-to-one matching, historical panel equality, cache receipts, original and adapted weight seals and preservation of prior data. Zero optimizer updates, extra image acquisitions, training, rendering or reserved scoring. The resulting evidence remains exploratory.

For local read-only verification with private receipts available, run from the repository root.

```bash
export PYTHONPATH=tools/phase12h-v1:tools/phase12g-v1:tools/phase12f-v1:tools/phase12e-v1:tools/phase12d-v1:src:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest test_mapping_h test_metrics_h test_complement_h test_receipts_h test_reconcile_e test_match_g
```
