# Phase 12A · Procedural rooms and real anchors

**Stopped at the evidence gate. Retain 11B.** Zero trustworthy whole-versus-fragment pairs in zero training families. The minimum was six across three. No optimizer, updates, epochs or new weights. No conclusion about synthetic-to-real transfer is possible. The separate six-pair, three-group real-photo requirement remains in place.

## Generated supervision

Neither Blender nor bpy was available. Mesa llvmpipe (LLVM 21.1.8) rendered perspective 3D triangle meshes on CPU through surfaceless EGL. A test triangle confirmed exact ID colors. Original rounded boxes, solids of revolution, spindles, casters, furniture assembled from rigid components, textiles, wood grain, art, lighting, area shadows and ambient occlusion required no external assets. The 32 distinct rooms took 27.95 seconds of elapsed generation time. The [scene manifest](scenes.json) records seeds, cameras, families and hashes. The full deterministic specification is design.spec(index).

| Split | Scenes | Families | Chair | Sofa | Table | Bed | Desk | Cabinet | Lamp | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 24 | 6 | 52 | 12 | 12 | 4 | 8 | 20 | 20 | 128 |
| Diagnostic | 8 | 2 | 20 | 4 | 0 | 4 | 4 | 4 | 8 | 44 |

Training Chairs comprise 12 dining chairs, eight office chairs, 16 armchairs, eight bar stools and eight seating stools. The loft and suite layouts, object seeds and geometry realizations are diagnostic only. Four variations per family share a layout. Categories, geometry-building primitives and room decoration recur across the two splits. These stylized images have obvious repetition and little clutter. There are eight families, not 32 independent room designs.

Local output is under `data/open-images/experiments/phase12a-v1/`. Each room has rgb.png, instances.png (integer object IDs), parts.png (integer component IDs) and scene.json. An individual visible instance is precisely the set of pixels equal to its ID. Target furniture is distinguished from background architecture, decoration and props. IDs, positions and normals came from the same camera and meshes, with shading computed on the registered pixel grid. Labels came from the scene, independent of predictions. Visible XYXY bounds use top-left pixel edges with exclusive maxima. Amodal bounds use an object-only projection, including outside the frame where necessary. Only visible bounds enter scoring. Occlusion counts in-frame solo pixels hidden by other objects. Truncation is recorded separately.

All 172 target instances were visible. Checks covered finite geometry, floor support, Chair height, inter-furniture convex footprint separation, room margins, ID channels, mask area, exact bounding boxes, projected registration, image brightness and contrast, duplicate hashes and thumbnail differences. No discrepant solo raster pixels. Minimum pairwise grayscale thumbnail mean absolute difference was 21.59 on the 0–255 scale. These checks cannot rule out every intra-object mesh intersection or prove realism. One tiny visible diagnostic Lamp was retained under the complete visible-object convention.

85 furniture instances had some occlusion. Only two training Chairs and one diagnostic Chair did, at most 0.60% of a Chair mask. One training Chair and three diagnostic Chairs were clipped. No severe Chair occlusion claim is supported. Neither partition supplies a useful test of robust occlusion handling. The local gallery is gallery.jpg.

## Frozen execution and pair qualification

One GPU pass per scene on the RTX 4070 Laptop GPU, 32 total, 115,200 aligned queries. The seven original prompts and nine 11B aliases were unchanged. FP32 detector, cached FP16 normalized visual embeddings and FP32 residual. Shift/scale and the native text contraction reproduced all seven logits with maximum absolute difference zero. Each atomic NPZ contains query index, visual embedding, alias logits, original and adapted logits and probabilities, square CXCYWH and normalized visible-frame XYXY predictions. The original 418 state tensors and the complete parameter, buffer and derived-state fingerprints were verified. No new real-photo forward.

GPU interval 17.99 seconds including initialization and checks, peak 2,007,325,696 allocated bytes and 2,654,994,432 reserved. Private outputs used 162,697,216 allocated bytes. No retries. The [configuration](experiment.json) was sealed before inference.

| Training-side measure | Original | Frozen 11B |
|---|---:|---:|
| Matched Chairs at IoU ≥0.50 | 25/52 | 40/52 |
| Matched Chairs at IoU ≥0.75 | 14/52 | 23/52 |
| Partially visible or clipped Chairs matched | 3/3 | 3/3 |
| Chair targets covered by a Sofa prediction at IoU ≥0.50 | 11 | 5 |
| Sofa targets covered by a Chair prediction at IoU ≥0.50 | 0 | 1 |
| Possible fragment observations | 3 | 5 |
| Qualifying pairs | 0 | 0 |
| Conservative Chair-negative queries | 0 | 1 |

Competition counts can include a correct detection of the same object. Negative verification required complete scene labels, no assigned Chair match, at least 80% of query pixels on one non-Chair target and no overlap with any amodal Chair box. Room 20 query 1292 covered the sofa at Chair confidence 0.2983. It remains inactive.

The five 11B candidates were in rooms 03, 04, 17 and 18. None had an assigned post-NMS whole Chair at IoU ≥0.75. Four also touched other target instances. The one inverted ordering was query 1605 versus 2079 in room 03. Its Chair logit was 0.788 higher, yet only 57.82% of query pixels belonged to the Chair. Query 1287 in room 04 reached 80.01% but had no matched whole and included another target. No candidate supported a trustworthy component label. No previous candidate was promoted or counted as real evidence.

We chose conservative additional filters of at least 60% of query pixels in one named geometric component, a less than 0.25 whole-minus-part logit gap, and exclusion of any occluded or clipped whole. These were fixed before inference. None of the five would pass even without those extra filters because every whole match failed. The [pair records](metrics.json) include query IDs, support, margins and blockers.

## Training decision

Checkpoint integrity, annotation registration, family separation, real partitions, frozen detector and adapter correspondence passed. The zero-initialized 512-vector inside the original tanh reproduced 11B on all 32 cached scenes. Fixture tests covered the total ±1 bound and the 75/25 group weighting. The proposed FP32 objective in mixed.py keeps the real positive, competition, ranking and scoped-negative terms, adds an 11B anchor and uses only qualified synthetic pairs and negatives. Its preparation rejects the current data before creating trainable state. Combined loss and gradient checks, training and final-model comparison were never reached. No Phase 12A checkpoint exists. The stopped decision and unchanged 11B endpoint were locked before diagnostic scoring.

## Frozen comparisons

Fixed confidence 0.15, AP floor 0.001, class-aware NMS 0.50, cap 300. AP averages supported categories. Scores are never pooled across cohorts. All counts are original → 11B. [Full metrics](metrics.json) include category and group breakdowns.

| Cohort | Arm | Precision | Recall | AP50 | AP75 | TP / FP / FN | Chair P / R |
|---|---|---:|---:|---:|---:|---:|---:|
| Synthetic diagnostic | Original | 66.00% | 75.00% | 80.48% | 64.89% | 33 / 17 / 11 | 81.25% / 65.00% |
| Synthetic diagnostic | 11B | 63.16% | 81.82% | 81.60% | 64.89% | 36 / 21 / 8 | 66.67% / 80.00% |
| Historical exposed | Original | 62.69% | 68.85% | 74.99% | 55.28% | 42 / 25 / 19 | 55.81% / 61.54% |
| Historical exposed | 11B | 64.29% | 73.77% | 79.31% | 60.67% | 45 / 25 / 16 | 58.70% / 69.23% |

**Eight synthetic diagnostics.** Total outputs rose from 50 to 57 (+14%). All three recovered Chairs came from suite. Loft added four scored FPs with no new TP. Chair TP/FP/FN changed from 13/3/7 to 16/8/4. Mean matched Chair IoU fell from 0.753 to 0.733. Both arms matched six Chairs at IoU 0.75. No original Chair match was lost, including the three partially visible or clipped Chairs. The two geometry-based possible fragment queries remained and two more appeared. None was verified. Sofa stayed at four hits, with FPs down from six to five. Bed stayed at one of four. Table had no diagnostic targets and two FPs in each arm. Only six classes contributed to synthetic macro AP.

**Thirteen source-separated real diagnostics.** Partial annotation allows known-positive matching. Unmatched predictions lack enough verified negative scope for global precision or AP. Matched targets at IoU 0.50 rose from 35 to 37 of 46, at 0.75 from 31 to 33. Chair hits rose from 17 to 19 of 27 (62.96% → 70.37%) and Chair outputs from 26 to 37 (+42.31%). Both extra hits came from group bb3192fb2df45acf. Sofa remained 10/10 and Bed 3/4 at 0.50.

**Nineteen exposed real photos.** The historical scoped evaluator covers Sofa, Chair and Bed only where supported. Outputs across all classes increased from 284 to 294 (+3.52%). All three recovered targets were Chairs in group d766292f9555d035. No previous hit was lost. Four scored FPs appeared and four disappeared. Group 9ae71f6054bef1bb removed two net FPs and 67eb3bb1d92306a7 added two. Sofa remained 11/1/2 and Bed 7/5/2. Unscored outputs do not imply errors. Neither real cohort is independent acceptance data.

## Preservation and recommendation

Thirty historical and input SHA-256 checks, both sets of 87 real cache and output receipts, 11E inventory and shortlist hashes, and 11F JSON manifests matched. Existing 204 admitted boxes, 160 masks, 186 restrictions and 41 scoped negatives remained unchanged. No images, weights, caches or private manifests are committed. The independent evaluation proposal is untouched.

Eleven offline tests passed. To rerun only those tests with the existing local outputs use the following command.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:tools/phase12a-v1 .venv/bin/python -B -m unittest -v test_pilot
```

**Next action.** Design a separately authorized geometry-stratified pilot with larger front and oblique views of complete chairs, distinct backs and seats, plus paired camera views with controlled 10–40% foreground occlusion. Verify visibility bins before allocating inference, keep every camera pair in the same family and measure eligible whole/part query yield before proposing updates. Preserve the real-photo evidence gate.
