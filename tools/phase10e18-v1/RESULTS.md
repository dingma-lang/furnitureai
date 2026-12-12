# Phase 10E.18 annotation-light room dataset

Two additional published instance annotations survived the local evidence checks. A COCO Chair and an LVIS coffee Table each contribute a box and a polygon mask. One occurs on a previously unassigned training-side photograph. The other adds an instance to a photograph already used in optimization. Neither required a new drawing, model forward or partition change.

## What is available

The combined historical readiness manifest records photograph-specific rights support for 120 prospective training photographs (373 native boxes, 297 masks) and 36 development photographs (126 boxes, 103 masks). Those are source-native records, with incomplete coverage of the project's seven classes. Training-side sources account for 29 Open Images, 45 COCO and 46 LVIS acquisition slots. COCO and LVIS annotations on the same underlying photograph share one image identity. Acquisition source and annotation publisher can differ.

The 120 training-side photographs divide into 59 optimization, 19 exposed internal-development and 42 inactive expansion photographs. The 19 internal-development photographs contain 61 previously used positive boxes. They are separate from the 36 development photographs. The 36, the 19 and the earlier reserved material contributed zero photographs to the new import. The independent seven-class evaluation intake remains empty. The native tag or acquisition slot alone cannot establish that every photograph depicts a representative modern room.

| Project category | Published boxes in 120-photo historical pool | Previously used optimization boxes | Additional source boxes retained | Inactive import total |
|---|---:|---:|---:|---:|
| Sofa | 53 | 40 | 0 | 40 |
| Chair | 153 | 114 | 1 | 115 |
| Table | 63 | 0 | 1 | 1 |
| Bed | 38 | 28 | 0 | 28 |
| Desk | 41 | 0 | 0 | 0 |
| Cabinet | 7 | 0 | 0 | 0 |
| Lamp | 18 | 0 | 0 | 0 |
| **Total** | **373** | **182** | **2** | **184** |

The 184 positives cover 60 photographs and 57 recorded source groups. They include 143 published masks. All four automatically importable categories carry source provenance. Full-scene annotation completeness, independently verified whole-object labels, new trusted hard negatives, newly acquired photographs and newly activated examples are all zero. Physical room independence cannot be established from creator accounts alone.

## Evidence checks and limits

- Verified 101 original training-side file hashes, image-specific licence evidence and attribution-record hashes. All 101 had the registered raw dimensions and identity EXIF orientation. Their recorded photograph licence is CC BY 2.0. The native annotation licence is separately recorded as CC BY 4.0. The import preserves creator, credit link, source, original verification time, evidence hash, native IDs and source-file hashes. This offline audit did not renew permissions or establish property and privacy releases.
- Re-read the original publisher files and compared all 2,272 source annotations in this training-side inventory: 868 COCO, 1,168 LVIS and 236 Open Images records. Comparison included native class IDs/names, exact instance contents and polygon data where supplied. Reconstructed pixel-edge XYXY from native pixel XYWH or normalized XYXY and checked against registered coordinates. Each positive envelope passes the existing source-import validator.
- Kept known creator aliases, original acquisition groups and later group IDs connected before reading training-side pixels. Checked IDs and source identities against historical development and reserved assignments. There were zero known group conflicts in the 101. No images from evaluation partitions supplied candidate boxes or model scores.
- Of the 2,272 source rows, 182 correspond to historical positive targets, 129 were held by historical masks or overlay policy, 1,860 supply native context, and 96 additional rows were withheld for possible object overlap or protected-region intersections. Conservative geometric withholding at 30% intersection over the smaller box can also withhold distinct nearby objects. No rows were silently merged.
- Five additional candidates remained. Inspection of their actual photographs with original source masks and boxes supported **COCO:109578** on **coco2017:000000208995**, a wooden chair partly occluded by its occupant, and **LVIS:1202542** on **coco2017:000000489700**, a coffee table cut by the bottom image edge. The other three stay protected: two filing-cabinet fragments and a possible chair back. These assessments came from assistant inspection. The source supplied the extents and masks. There was no new independent human review.
- Inspected eight additional historically masked examples, two each for native desk, lamp, cabinet and dining table. A pedestal desk and a likely standalone lamp provide promising future policy examples. The same sample contains a folding work surface, a face of an overhead cabinet partly hidden by a person, and a table with unclear boundaries between adjacent dining surfaces. All eight retain their historical masks. All 33 previously inactive LVIS overlays remain unavailable as new positive targets.
- Retained 186 prior restricted-region entries, the 41 pre-existing scoped Chair-negative evidence entries, native ignore/crowd/group flags, all historical targets and LVIS per-image negative/nonexhaustive flags. All seven project completeness states remain unknown for every photograph. Seating stools remain protected; footstools and ottomans do not supply automatic Chair negatives.
- The E17 Lake-view and Winnipeg projects remain at revision zero with no native boxes, draft labels or confirmed negatives. The Workspace and Wellcome photographs provide no usable native whole-room boxes. ABO product views carry catalogue labels. Previously exposed room-integration photographs have no established new ML permission or exhaustive labels.

## Automatic proposals

A separate CPU export turns the 59 saved Phase E5 optimization caches into **1,344 inactive model proposals**. It verifies the source identity, model/checkpoint digest, prompt order, receipt, query IDs, cached dimensions and inverse bottom/right square-padding transform. The export contains the seven sigmoid scores, original query ID, raw and clipped pixel coordinates, uncertainty flags and overlapping protected annotation IDs. It uses a 0.50 display floor and category-wise 0.50 IoU suppression. These settings affect only the draft export.

| Sofa | Chair | Table | Bed | Desk | Cabinet | Lamp |
|---:|---:|---:|---:|---:|---:|---:|
| 148 | 805 | 84 | 83 | 64 | 39 | 121 |

Chair accounts for 805 proposals; prior E5 confidence inflation limits their use. An unmatched prediction may be a valid unannotated object. No proposal supplies a trusted classification target, absence label, hard negative or acceptance score. The original OWLv2 can propose extents on future approved training-side rooms. The pinned SigLIP 2 classifier can provide a separate crop-agreement flag, but cannot establish localization or ground truth. Generic semantic segmentation and relative depth cannot certify instance identity. No new model execution is necessary to use this export.

## Bounded next acquisition decision

The prior COCO/LVIS 64-ID shortlist has native annotations and **zero individually rights-cleared acquisition IDs**. Earlier rights-positive COCO and LVIS cohorts had already consumed their eligible acquisition slots or excluded overlaps. For a small future pilot, prioritize these three original photograph IDs. Each offers a native underrepresented class. COCO and LVIS records can describe the same physical objects.

| COCO ID | Original Flickr ID | Useful LVIS evidence already available |
|---|---|---|
| 141346 | 5272477146 | Three table lamps and one coffee table. Lampshades and a sofa-bed stay separate. |
| 28281 | 5187802452 | Two desks and two chairs. Desk/Table mapping still requires scene evidence. |
| 42492 | 7375922896 | Five native cabinets, three chairs and two lampshades. Cabinet-front ambiguity remains open. |

**Next approval requested:** a photograph-specific rights-evidence check for only those three IDs, training-side intent, zero photograph bodies, at most one permitted evidence request per ID, 2,000,000 total transfer bytes and 8 MiB storage. Proceed only with independently supplied grants or documented provider-permitted access. The previously blocked Flickr client route remains closed. No automatic outreach, alternate identities or substitutions. If no permitted channel becomes available, keep all three pending; the local import can already be used for preparation.

A **separate later approval** would name only rights- and group-qualified survivors. Three bodies together are estimated at 450,000–1,200,000 bytes from existing metadata, with at most one attempt and 3,145,728 bytes per object, 10,000,000 cumulative bytes and 32 MiB storage. The candidate metadata lists 13 COCO furniture boxes across the three photos and additional LVIS annotations. The obtainable project-compatible yield is unknown and can be zero. No new independent evaluation images are proposed. The private conditional manifest contains exact source objects and native IDs.

Use the new native package for positive-only dataset preparation and keep the model proposals in a separate advisory stream. Expand source-backed Desk, Cabinet and standalone Lamp supervision before another seven-class training batch.
