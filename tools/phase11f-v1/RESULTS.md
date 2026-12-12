# Phase 11F · Public DataSeeds sample

**Decision.** Keep Phase 11B. The free sample supports semantic exploration and a short provider verification list. Zero photographs currently meet the whole-Chair or independent acceptance gates. No purchase decision is justified.

## Access and coverage

The [provider dataset card](https://huggingface.co/datasets/Dataseeds/DataSeeds.AI-Sample-Dataset-DSD/blob/ec9d657bedb70db5f70c9d49a634ad119153b993/README.md) and the matching Hub and Dataset Viewer metadata describe 7,010 train and 762 validation records. The Parquet dataset download size is 4,134,168,610 bytes. We used the [documented full-text search API](https://huggingface.co/docs/dataset-viewer/search) on train only. Its JSON includes image dimensions and an HTTPS reference. The client discarded that reference, retained text and polygon arrays privately and made no file, asset, Parquet, image or binary mask requests. No visual verification occurred.

We received 14 results for chair, 7 for armchair, 4 for stool, 12 for a combined bed/sofa/lamp/desk/cabinet query and 5 for office. Two duplicate records matched by full projected row and provider ID, leaving **40 unique images from 42 results**. The office hits were building exteriors according to their descriptions. Search hits include text-only matches and have no statistical interpretation for the full collection. We stopped once the evidence gap was established.

| Label family | Photos | Polygon entries | Singular wording | Plural wording |
|---|---:|---:|---:|---:|
| Chair | 30 | 120 | 71 | 49 |
| Sofa | 8 | 11 | 11 | 0 |
| Table | 24 | 45 | 40 | 5 |
| Bed | 8 | 8 | 8 | 0 |
| Desk | 6 | 6 | 6 | 0 |
| Cabinet | 5 | 8 | 7 | 1 |
| Lamp | 14 | 24 | 19 | 5 |

These overlapping counts describe native terms from segmented_objects only. Discovery includes armchairs, pool chairs, couch, loveseat, table types and named lamps including oil lamps. Broad synonyms remain provisional. Cupboard (three polygons on one image) and Wooden Stool (two polygons on another) are separate. Verify seating purpose before mapping stools or bar stools to Chair. Footstools, poufs, chaise lounges, lamp reflections, lampshades, chandeliers and desk bells are excluded. Unlabeled space remains unknown. Seven images have both chair and sofa family regions.

## Instance qualification

The [DSD technical report, section 3](https://arxiv.org/html/2506.05673v1) describes semantic segmentation and manual verification. The card describes flattened x,y sequences. The viewer supplies dimensions, optional EXIF orientation, image_id, labels and polygons. All 661 polygons across all labels had a corresponding label by position, finite paired coordinates, nonzero signed area and extrema inside viewer dimensions within 0.000001 pixels. This supports computing a region envelope. These checks cannot establish simple topology, original orientation, hole handling, mask-to-photo registration, visibility, full extent or object identity. Polygon ordinal is only a local reference.

| Train row | Metadata observation | Decision |
|---|---|---|
| 4161 | Four seats described, one Chairs polygon spanning approximately (14,120)–(1880,1428) | Treat as group risk. Never divide into guessed chairs. |
| 3859 | Pile of small wooden chairs described, one full-frame polygon | Unsuitable for whole-object ranking. |
| 6902 | Four kitchen seats described, one singular and one plural Chair region | Group or partial coverage unresolved. |
| 23 | Two separate Chair extents and one Loveseat extent | Highest priority for confirming individual identity and category boundaries. |
| 3700 | One Armchair extent separate from Couch | Strong candidate for checking upholstered Chair versus Sofa. |
| 3278 | Chair, Desk, Bed and table lamps in a bedroom | Useful cross-category context. |
| 6950 | Nine Chair polygons around a dining table | Occlusion, truncation and instance assignment require evidence. |
| 3785 | Two Wooden Stool extents | Confirm seating function and component boundaries. |

Seventeen singular Chair extents in 12 photos clear a one-pixel frame margin and do not intersect another mapped Chair, Sofa or stool extent. Some are outdoor or otherwise unsuitable. Singular nouns and separated envelopes cannot distinguish fragments from valid partial objects. The schema supplies no persistent per-object identity, trusted part links, group/completeness ledger, contributor, room, property or capture IDs. Zero independent groups established. No training or evaluation assignments.

## Rights assessment

The pinned provider card expressly states commercial and noncommercial availability of this sample and labels it Apache-2.0. That is affirmative collection-level evidence covering a named release, stronger than a third-party license guess. The [Apache license](https://www.apache.org/licenses/LICENSE-2.0) grants broad rights to the covered work. If redistributing covered material, retain the license, applicable notices and attribution, mark modifications and carry forward any applicable NOTICE content. No separate NOTICE appeared in the Hub file listing. Do not assume all model weights are derivative works or infer unrestricted redistribution of third-party likenesses.

[DataSeeds](https://www.dataseeds.ai/about) describes provenance, contributor consent and release documentation. [GuruShots contributor terms](https://gurushots.com/terms) explicitly cover third-party AI use for submissions in challenges incorporating the supplemental AI terms. The inspected release does not link contributions to those particular terms or provide an equivalent documented chain, individual release status or specific commercial weight terms. Seek provider confirmation binding this exact release or IDs to contributor authority, privacy, training, evaluation, commercial weights and redistribution. A sufficient collection grant can resolve this without individual public Creative Commons pages. Even with rights confirmed the instance and grouping gaps remain.

## Manifests and next decision

- [A · Free training](A-free.json) has zero cleared records.
- [B · Commercial](B-commercial.json) has zero exact paid candidates. A catalog is not an offer.
- [C · Unresolved or unsuitable](C-unresolved.json) records all 40 exact public IDs, native furniture labels, counts, geometric cues and inactive status.
- [D · Independent](D-independent.json) has zero records. Keep the [30-room protocol](../phase11c-v1/independent-pilot.json) sealed. Require independently complete seven-class annotations, scoped ignores and source disjointness from all training, exposed and reserved material. Never reuse this screen for acceptance.

**Next approval after provider response.** Request metadata-only verification for the five IDs corresponding to rows 23, 3700, 3278, 6950 and 3785 in C. Cap the response at 4,000,000 bytes and local storage at 16 MiB. Seek a signed release-level grant or equivalent, role-safe source groups, exact per-instance IDs, polygons, oriented dimensions, visibility and completeness. No image or mask binaries, payments or automatic follow-up. If unavailable, require a separately approved metadata list for any alternative sample. There is no current basis for photo acquisition.

Preserve the [11D gate](../phase11c-v1/phase11d-disabled.json). Image registration and actual frozen model-query correspondence must precede any qualification. Protect genuine occluded seats and overlapping objects. Require six new trustworthy whole-versus-fragment pairs across at least three independent training groups. No claims about query performance are possible here.

## Reproducibility

[Assessment receipts](assessment.json) record response hashes, timestamps, repository revision and status. Fourteen direct requests, including five HTTP 503 responses during index loading. One 2,776,073-byte response was declined at headers, charged in full and replaced by a smaller slice. The initial 503 body was not read. A different search term was submitted immediately after the first armchair 503, before the 10-second service interval elapsed. Later attempts enforced the interval across terms. No repeated retry loop or account changes. Total application body bytes read were 6,248,193. Conservative accounting including that declined response and 32 KiB per request was 9,483,018 bytes. This is project HTTP accounting, not a packet-level measure of external documentation browsing or Git. Private allocation was 10,153,984 bytes at screening. The private folder is ignored by Git.

Offline replay with the local metadata uses the following commands at the project root.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tools/phase11f-v1
.venv/bin/python -B tools/phase11f-v1/assessment.py
.venv/bin/python -B -m unittest -v test_assessment
```

Ten focused CPU tests passed. Thirty pinned file checks matched, including the original detector, Phase 11A and 11B adapters, 11B configuration, historical inputs and selected older checkpoints. The 11E inventory and inactive shortlist hashes also matched. Membership reconstruction preserved 68 photographs, 65 groups, 204 boxes, 160 masks, 186 restrictions and 41 scoped negatives. No other historical files were modified. No training, inference, scoring or deployment.
