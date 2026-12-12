# Phase 11E · Chair mask expansion

**Keep 11B. Zero photographs cleared for acquisition.** The [exact acquisition manifest](acquisition-manifest.json) is empty. The [screening record](screening.json) includes 40 exact public train2017 IDs and annotation references for documentary review only. They supply zero new accepted positives, negatives, pairs or independent groups. No person needs to draw boxes.

## Why this pool

The [Open Images V7 page](https://storage.googleapis.com/openimages/web/download_v7.html) points to a [350-class segmentation vocabulary](https://storage.googleapis.com/openimages/v7/oidv7-classes-segmentation.txt). Joining its IDs to the local box vocabulary rules out native Chair (/m/01mzpv) and Stool (/m/0fqt361) instance masks. It includes Couch, Loveseat, Sofa bed and Studio couch. A Chair box, a semantic foreground map or a sofa mask cannot establish individual Chair pixels.

HEAD responses put the training segmentation CSV at 806,943,628 bytes, boxes at 2,258,447,590 and the boxable image crosswalk at 638,407,721. None is required for this screen. [Next step](next-step.json) records exact scope for the optional segmentation index if sofa context later warrants a separate request. No justification to buy bandwidth for it now.

The local COCO and LVIS train indexes supplied **750 unique source photographs**. We selected 284 new IDs through LVIS polygon facts first, then 466 through COCO Chair and indoor-context filters, under the same COCO image license code. The sample is purpose-selected. It cannot estimate population prevalence. ID and original asset exclusions covered the historical registry, earlier attempts and paused records, Phase 10E.9, Open Images pilots and existing training and exposed sources. We never repeated the 15 rejected query checks.

| Check | Photos |
|---|---:|
| At least one noncrowd seating polygon | 750 |
| Strict native chair, COCO 62 | 727 |
| Strict native chair, LVIS 232 | 222 |
| Both strict sources | 203 |
| Strict union | 746 |
| LVIS validation matches | 89 |
| Open Images test asset matches | 3 |
| Both split exclusions | 1 |
| Remaining after 91 unique exclusions | 659 |
| Strict Chair after exclusions | 655 |
| At least one target passing initial size, edge, geometry, label and split filters | 418 |
| At least one ranking bin before rights checks | 313 |

COCO has 2,405 individual chair polygons at the annotation-record level. LVIS has 2,185 chair, 76 armchair, 64 folding chair, 7 rocking chair and 17 stool records. Multiple polygons may describe one visible instance. Publishers can label the same seat. These totals must never be summed as physical objects. Five photos have LVIS stools. Seat use is unresolved. Protect seating stools and bar stools as potential Chairs, keep footstools, ottomans and step stools separate, and ignore uncertain examples. Preserve highchairs, deck chairs and other subclasses in context.

**Visibility limits.** Native occlusion, truncation, group-of and depiction flags for the selected COCO/LVIS mask rows are unknown on all 750 photographs. There is no confirmed visible-versus-occluded breakdown. On a per-photo basis, 446 have at least one target within one pixel of a border, 304 have none. Some 289 have multipart seat polygons, 461 have none. Multiple components can reflect either geometry or occlusion. Some 465 have multiple seat annotations from a single publisher, 455 have person context, 33 have crowd annotations and 50 have a target flagged non-exhaustive by LVIS. Indicators overlap. No missing label establishes absence.

## What the 40 support

| Metadata priority | Count | Remaining risk |
|---|---:|---|
| Separated Chair proxy | 15 | No person, multipart target or other seat box overlap in scanned categories. Backs, legs, seats and visibility need pixel checks. |
| LVIS armchair | 10 | Seven with sofa or couch context. All ten overlap another publisher's seat box. Keep unresolved until instance correspondence is established. |
| Dining or office context | 10 | Dining table, laptop, desk or keyboard tags are scene cues only. No guaranteed subtypes. |
| Challenging | 5 | All multipart, four overlapping a same-publisher seat. May only support partial positives or ignores. |

All 40 are in both publishers' training splits. One primary target per photo, 30 COCO and 10 LVIS. The screen requires local room cues, filters obvious outdoor cues, enforces minimum 45 px sides, 1,800 px² mask area, edge clearance over 1 px, polygon extrema within 2 px of the source box, and rejects crowd, ignored or conflicting targets. Metadata priorities exclude the selected class's LVIS non-exhaustive flag on LVIS targets, fill below 20% or over 35% same-publisher seat overlap relative to the box. Separated targets require 32% fill. The ranking favors sofa context for armchairs, multipart for challenges and larger relative masks with less cross-source conflict. These are discovery heuristics only. No output or pair requirement entered selection.

Each exact native object was re-read from the pinned local train annotations, matched by ID, image and canonical SHA-256, then rasterized in memory with 11D's even-odd pixel-center union. All 40 masks passed geometry and area consistency within 5%, with 5,279–126,390 visible pixels. No image dimensions or EXIF alignment have been verified against photo bytes. No extra binary mask transfer is needed for these polygons.

## Rights and budget

All 750 have COCO image-specific code 4, a [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) claim. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) separate Flickr image rights from annotation licensing. COCO and the pinned LVIS ledger identify CC BY 4.0 annotations. The only three local Open Images author crosswalk matches are test assets. There are **zero independently verified photo permissions and zero confirmed independent creator-room groups**. Distinct identifiers establish neither. The blocked Flickr route stayed closed.

Local-only files under `data/open-images/preparation/phase11e-v1/` include inventory.json, rights-status.json, crosswalk.json, raster.json and rights-queue.json. The last binds exact original asset references, candidate object locators, dimensions, license evidence hash, estimated bytes and native identities. Creator, attribution, permitted endpoint and group remain null on the 40. No unresolved source is authorized. Do not publish private evidence or use the queue as downloader input.

The project fetched 79,903 metadata response-body bytes across two GETs plus seven HEADs, 227,359 bytes accounted with a 16 KiB allowance per request. These figures cover instrumented project requests. Public documentation browsing is separate and has no wire-byte telemetry. New private allocation was 3,956,736 bytes. Zero photo or mask bodies. Current approved image transfer and storage are zero. The conditional projection for 40 JPEGs is 5,571,480 bytes, using the rounded mean of prior Phase 6C and 7 manifests (19,221,593 bytes across 138 images). Object sizes remain unverified. Recheck exact sizes before proposing any download. A later 3 MiB per-image cap would require up to 120 MiB for originals. Allow 256 MiB total including screening and temporary output, decode masks one at a time.

## Decision and later gates

Prefer one separately approved metadata inquiry for annotated rooms with traceable grants. [DataSeeds.AI](https://huggingface.co/datasets/Dataseeds/DataSeeds.AI-Sample-Dataset-DSD/blob/main/README.md) describes a commercial collection and custom sourcing. Its public semantic masks do not establish separate Chair instances or item-level permission. The [Expo Chairs listing](https://universe.roboflow.com/expo-mesi1/chairs-yaeiv) does not establish an individual creator and grant chain. Neither source has been admitted or contacted. Require the provider to supply rights and original annotation records before any image approval.

1. Block unknown creators and overlaps with prior IDs, creators, properties, rooms, shoots, hashes or duplicate groups, including exposed and reserved sources. Keep one photo per independent component before model inspection. Verify exact rights, attribution, retrieval method and source split. After separate approval verify SHA-256, decoded dimensions, orientation, near duplicates, native mask registration, depiction, ignores, adjacent seating, visible support and completeness. Unknown stays ignored.
2. Only after acquisition and separate inference approval, run the [bounded plan](next-step.json). Keep the original query ID through postprocessing. A complete individual Chair needs visible whole-object evidence, no truncation or protected conflict and an assigned query at IoU ≥0.75. A partial visible seat can be a valid partial object. A separate overlapping seat needs a distinct identity. Neither is a fragment. Ignore unresolved aliases, clutter, occlusion, uncertain parts and component-like distractors.
3. Apply the unchanged [11D gate](../phase11c-v1/phase11d-disabled.json). A different post-NMS Chair query needs score ≥0.15, IoU <0.50, area <60% of whole box and ≥80% of its box pixels inside the same instance mask. Require unambiguous same-chair part evidence and no other seat, protected, ignored, assigned-positive or scoped-negative conflict. One best eligible part per object, tie by lower query ID. Relative ordering only. Require six **new** pairs across three or more confirmed training groups before proposing updates.
4. Preserve 11B's recovered training detections via frozen query correspondence and a no-regression replay before any new optimization. Favor difficult native Chair positives, same-object ordering, separately verified Chair-versus-Sofa competition and scoped non-Chair negatives. Keep all other regions ignored. No training labels from exposed errors.
5. The [30-room acceptance proposal](../phase11c-v1/independent-pilot.json) stays separate, with zero new qualifying rooms. Require a disjoint rights-holding studio or provider cohort and independently signed exhaustive Sofa, Chair, Table, Bed, Desk, Cabinet and Lamp coverage and ignores. Seal before scores. No current partial source qualifies.

## CPU verification

The offline replay command is `CUDA_VISIBLE_DEVICES='' PYTHONPATH=src .venv/bin/python -B tools/phase11e-v1/screen.py` with the existing private files. The single-use discovery ledger prevents repeated transfers. The inventory builder uses only local train indexes. No sampling or scoring of held-out images. Eleven Phase 11E tests and seven synthetic 11D tests passed. Thirty historical and input file digests matched, including original OWLv2, 11A, 11B, 11B configuration and masks, selected previous weights, and E18 inactive proposals. Reconstructed partition membership matched 68 photos, 65 groups, 204 admitted boxes, 160 masks, 186 restrictions and 41 scoped negatives. No claim of individually rehashing every historical checkpoint.
