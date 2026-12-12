# Phase 10E.20 · Local supervision recovery

11 December 2026 · parent `dbdd3e2` · **inactive, no model calls**

Nine additional LVIS v1 boxes and nine native polygon masks passed automatic qualification. They come from eight photographs in eight known source groups. Assistant inspection used the original scenes, native mask outlines, source boxes and enlarged crops. No human verification is implied. The [public manifest](manifest.json) contains all 63 decisions, reasons, original annotation and mask digests, parent hashes and local output checksums. The full [disposition list](#all-63-dispositions) below uses native LVIS instance IDs.

## Reconciliation

| Native category | Phase 7 | Phase 8C | A qualified | B ambiguous | C unsuitable or excluded | Of C, development |
|---|---:|---:|---:|---:|---:|---:|
| Desk 361 | 40 | 1 | 6 | 20 | 15 | 2 |
| Lamp 626 | 10 | 5 | 3 | 4 | 8 | 4 |
| Cabinet 181 | 7 | 0 | 0 | 3 | 4 | 0 |
| Total | 57 | 6 | 9 | 27 | 27 | 6 |

All 63 were present across 44 photos and 41 known groups. Four internal-development photos with six targets were excluded before inspection, with only integrity and partition checks. Three optimization images had five explicitly ignored targets. Those five remain inactive. The other 52 targets occur on 37 inactive training-side photos. The 57 eligible-for-inspection instances have specific observations in [inspection.tsv](inspection.tsv). This phase never used reserved or independent evaluation examples as training supervision.

Both acquisition manifests, the saved individual CC BY 2.0 photograph receipts and original evidence hashes, creator credits, file and decoded hashes, identity orientation, dimensions, source groups and historical assignments matched. These are historical rights records, with no new external clearance or property/privacy assessment. LVIS / Gupta, Dollár and Girshick annotations are separately credited under CC BY 4.0. The original LVIS train ZIP matched its digest and all target records, category IDs and source-photo URLs. Pixel XYWH boxes were converted to continuous oriented pixel XYXY by addition. Original polygons and native IDs remain intact.

Comparisons to 324 local screening records used SHA-256, decoded pixels, source identities, dHash distance ≤4 and pHash distance ≤6. Zero other-image hits. Creator aliases and known groups were checked against historical exclusions. These tests cannot establish room independence. Three views of a distinctive dark double-pedestal desk share a creator and a matching setup. Only 156540 was retained. An overhead surface in the same group as 351748 stays ambiguous. No acquisition group moved.

## Supervision and diversity

Size S/M/L is the box fraction of the source frame, below 1%, 1% to under 10%, and at least 10%. The final score column reports the median maximum E5 same-category sigmoid score per matched source box at raw unclipped IoU ≥0.5, using the saved 3,600 queries. Matches can reuse queries. This training-side diagnostic measures neither accuracy nor calibration. Scores were computed after disposition decisions.

| Category | Historical optimizer | E18 | E20 | Photos | Groups | Masks | S/M/L | Matched / cached boxes | Median |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| Sofa | 40 | 40 | 40 | 34 | 32 | 38 | 0/20/20 | 40/40 | .903 |
| Chair | 114 | 115 | 115 | 43 | 41 | 89 | 32/73/10 | 111/114 | .898 |
| Table | 0 | 1 | 1 | 1 | 1 | 1 | 0/1/0 | 1/1 | .665 |
| Bed | 28 | 28 | 28 | 25 | 22 | 15 | 0/3/25 | 28/28 | .912 |
| Desk | 0 | 0 | 6 | 6 | 6 | 6 | 0/0/6 | 0/0 | — |
| Cabinet | 0 | 0 | 0 | 0 | 0 | 0 | 0/0/0 | 0/0 | — |
| Lamp | 0 | 0 | 3 | 2 | 2 | 3 | 0/2/1 | 0/0 | — |
| Distinct totals | 182 | 184 | 193 | 68 | 65 | 152 | 32/99/62 | 180/183 | .903 |

The optimizer used 59 photos, 56 groups and 141 masks. E18 had 60 photos, 57 groups and 143 masks. E20 adds 11 boxes over the optimizer, including both E18 additions. Chair still contributes 115 of 193 boxes. No complete scene is established for any category. The seven-category coverage flags all remain unknown. Sofa and Bed retain native partial extents. Chair coverage does not exhaust seating stools. Table still has just one coffee table. Preserve all earlier ambiguity and native nonexhaustive flags.

- All six added Desks are large, partly obscured or clipped computer workstations. The visible structure includes drawer banks, knee space, a keyboard shelf or shaped workstation support. This helps category variety but says little about distant desks. Two boxes overlap chair boxes at IoU 0.378 and 0.325. The respective native masks overlap only 2.65% and 1.14% of the smaller raster. Preserve both objects. Desk 425606 remains B because a touching COCO book crowd's RLE area disagrees with its declared area.
- Two Lamp masks in one photograph have separate bases, stems and shades. The other is a clipped articulated task lamp. Shade parts and the pedestal desk's drawer parts remain contextual. Only these explicitly identified parts can exceed the conservative 5% smaller-mask overlap guard. Rasterization is approximate and never replaces source polygons.
- Cabinet evidence comes from only three photos. Four door fronts, two partly obscured storage units overlapping filing-cabinet labels and an integrated radio console do not establish a dependable whole cabinet.
- No added object has a cached E5 score. The five previously ignored optimization instances do, including two fixed sconces with Lamp scores of .671 and .750. Scores cannot grant a category. All 1,344 model proposals remain separate and inactive.
- The saved proposal export includes 931 rows with Chair score ≥.50. Across the E18/E20 additional masks there were 12 same-image pairs and zero fully contained Chair rectangles. This screen covers only saved proposals and does not exhaust unobserved scenes. The [E8 review](../../reports/phase10e8-v1/report.md) also found zero new trusted negatives. There are no additional negative targets. Keep all 41 prior scoped entries, 186 restrictions, ignored regions and uncertain seating protected. Positive source masks never authorize surrounding background.

## Decision

**Defer training.** The new coverage makes a bounded geometry check useful. It cannot justify seven-class training or an independent precision claim. [Disabled design](disabled-proposal.json) proposes only an eight-photo original-OWLv2 coverage check as the next authorization, one FP32 forward per new photo, zero updates, 180 seconds and 6.5 GiB allocated. Record target coverage before designing any adaptation. No new thresholds or scoring panels.

For later training, first obtain whole Cabinet examples, more distinct Table and Lamp groups, smaller and less clipped Desks, verified class-specific confusions and separate sufficiently annotated development groups. The [E5 experiment](../../reports/phase10e5-v1/) produced 573 scored false positives versus the original 25 on its exposed panel. A future diagnostic should freeze all shared weights and boxes and test only a bounded class-specific veto where both positive and negative evidence exist. Suppression can decrease recall and cannot recover missing detections. Require matched-recall precision and per-class regression checks, keep unsupported classes unchanged and reject any upward logit drift. No current training authorization or production switch.

## Local files and verification

Private root `data/licensed-rooms/preparation/phase10e20-v1/` holds seven inspection panels and `prepared-v1/` with the complete inactive `native-import.json`, per-photo rights and per-instance geometry in `evidence.json`, saved-query matches in `scores.json`, summary and checksums. Count only positive envelope entries. Context rows preserve historical annotations including the earlier masked copies. Of 101 retained training-side records, 68 have positive envelopes. No historical file was edited. Original images, contact sheets, raw model outputs and private rights data stay outside Git.

The read-only replay rechecks the pinned sources, image signatures, historical decisions, proposal cache, protected regions, original envelopes, output hashes and disabled state. It reuses the recorded visual observations. The E18 replay independently checked its four outputs, four checkpoints and two inactive room projects. E16 preservation passed. Ten E20, seven E18 and ten E19 CPU tests passed.

```sh
.venv/bin/python -B tools/phase10e20-v1/recover.py
.venv/bin/python -B -m unittest discover -s tools/phase10e20-v1
.venv/bin/python -B tools/phase10e18-v1/verify.py
.venv/bin/python -B tools/phase10e16-v1/verify16.py check
```

## All 63 dispositions

| LVIS | COCO | Class | Status | Evidence |
|---:|---:|---|---|---|
| 156540 | 254745 | desk | A | Angled view resolves twin drawer pedestals, center drawer and knee space. Keep this view for the shared desk group. Lower right clipped. |
| 351748 | 351549 | desk | A | Single shaped return at corner, dedicated knee recess with legs and side storage. Chair cuts across front. Protect separate seat and exclude its pixels. |
| 37748 | 489645 | desk | A | Single wooden writing desk with two visible drawer banks and central knee opening. Mask follows top and visible pedestals to lower edge. |
| 764252 | 110593 | desk | A | Continuous concave workstation in a cubicle with cable routing and visible central support. Mask follows the curved edge around equipment. Ends clipped. |
| 814271 | 139503 | desk | A | Shaped front, integrated pull-out keyboard shelf and left storage define one computer desk. Visible extent cut at sides and bottom. |
| 854743 | 422792 | desk | A | One office unit with paired drawer pedestals and recessed knee space. Mask follows both sides around towers. Outer edges clipped. |
| 952952 | 516834 | lamp | A | Articulated task lamp with dark shade and jointed support reaching desk. Upper shade clipped and mounting foot partly obscured by supplies. |
| 999899 | 306822 | lamp | A | Tall rectangular shade, thin stem and distinct base beside headphones. Shade annotation is a part. Minor obstruction at foot. |
| 999901 | 306822 | lamp | A | Smaller left rectangular shade has its own pull, stem and separate foot to left of 999899. Do not count its shade twice. |
| 146564 | 166565 | cabinet | B | Under-desk drawer unit intersects file cabinet 146590 and desk. Lower unit clipped. Preserve both source records. |
| 146565 | 166565 | cabinet | B | Rear drawer block overlaps file cabinet 146592. Foreground surface hides lower extent. |
| 690786 | 139326 | cabinet | B | Wooden radio console fills frame. Top, right and bottom clipped. Storage versus appliance housing and unit limits unresolved. |
| 1017158 | 481810 | desk | B | Small dark table supporting laptop. Front and side cut away. No desk-specific structure. |
| 10595 | 34196 | desk | B | Glass corner with two wings. Right end and support cropped. One workstation versus joined tables unclear. |
| 1065251 | 527283 | desk | B | Pale computer surface in row of workstations. Legs and chair obscure unit boundaries. |
| 1118636 | 576072 | desk | B | Shaped workstation shelf over printer. Cat and laptop obscure most of the unit. Adjoining shelf extent unclear. |
| 1176904 | 516008 | desk | B | Plain pale surface with computer stand. No clear dedicated furniture form. |
| 118003 | 188631 | desk | B | Rectangular top holds three computers under a separate wall shelf. Dedicated construction unclear. |
| 146574 | 166565 | desk | B | Long worktop with multiple filing units and seats. Adjoining surface and under-counter storage boundaries unresolved. |
| 310169 | 97844 | desk | B | Adjustable folding frame supports computers. Form also fits a multipurpose table. |
| 408863 | 208995 | desk | B | Wooden slab with solid side beside bed. Desk versus general table unclear despite laptop use. |
| 425606 | 514504 | desk | B | L-shaped workstation with lowered keyboard tray and writing return. Mask follows return and recess behind chair. Right edge clipped. Overlapping COCO book crowd reports area 37765 but its RLE sums to 34175 foreground pixels. Preserve ignore. |
| 449078 | 454915 | desk | B | Overhead orange surface behind monitor arm. Same source group as 351748. No additional distinct desk established. |
| 560484 | 15524 | desk | B | Foreground slab behind notebook. Adjoining strip 560483 and side boundaries unresolved. |
| 69805 | 472080 | desk | B | Simple straight slab on legs. Computers alone cannot distinguish desk from general table. |
| 707843 | 333842 | desk | B | Contour visible under two freestanding risers. Support and whole furniture identity unclear. |
| 827446 | 150276 | desk | B | Curved office surface extends across all lower borders. Support and boundaries with neighboring surfaces unclear. |
| 839532 | 375590 | desk | B | Hotel mirror table with drawer. Vanity versus writing desk unclear. Intersects historical exclusions. |
| 849663 | 114729 | desk | B | Glass top and rails intersect protected seating and historical ignore geometry. Lower support lost. |
| 946390 | 37789 | desk | B | Narrow shelf-like keyboard surface. The surrounding stands and the worktop cannot be separated confidently. |
| 984520 | 343225 | desk | B | Cluttered wooden edge above dark opening. Workbench versus desk unresolved. |
| 999906 | 306822 | desk | B | Plain tabletop below laptop spans lower frame. No visible desk-specific structure. |
| 118013 | 188631 | lamp | B | Gooseneck appears attached to shelf above workstation. No reliable standalone base. |
| 408861 | 208995 | lamp | B | Several heads on one vertical pole. Upper head clipped and base hidden behind table. Stand versus fixed strip unclear. |
| 425605 | 514504 | lamp | B | Thin pole with small reading head behind chair. Ends obscured or outside frame. |
| 999900 | 306822 | lamp | B | Bright clipped shade and partial stem behind laptop. Lower stand and base unobservable. |
| 952119 | 302240 | cabinet | C | Single overhead cabinet door partly behind person. No enclosed unit extent. |
| 952120 | 302240 | cabinet | C | Left door over refrigerator. Neighboring door shares surround. |
| 952121 | 302240 | cabinet | C | Right door over refrigerator. Adjacent door and frame excluded. |
| 952122 | 302240 | cabinet | C | Single door panel beside head. Shared cabinet boundary missing. |
| 106449 | 19544 | desk | C | Probable same dark twin-pedestal desk as 156540 and 60644. Matching knob layout, power strip and peripherals. Keep the wider angled view only. |
| 1065252 | 527283 | desk | C | Small rear corner behind chair. No distinct desk supported by this sliver. |
| 1082933 | 159127 | desk | C | Cat covers most of the visible surface. Polygon pieces around equipment cannot identify a whole desk. |
| 112397 | 192834 | desk | C | Left edge of hotel surface cut by frame and chair. Historical ignore intersects. |
| 263048 | 89359 | desk | C | Only the lip and surface around the keyboard remain in frame. |
| 335056 | 493504 | desk | C | Scattered surface around devices. Enclosure or legs not visible. |
| 560483 | 15524 | desk | C | Narrow strip behind the screen. No separate support or reliable second unit. |
| 60644 | 195538 | desk | C | Probable frontal view of pedestal desk 156540 with matching drawers, power strip and peripherals. Avoid counting the same furniture again. |
| 609929 | 127256 | desk | C | Exposed internal development. Integrity checks only. |
| 708231 | 452459 | desk | C | Exposed internal development. Integrity checks only. |
| 737080 | 80853 | desk | C | Mask stops at wooden ledge below dog and monitor. Misses adjoining hutch and casework. |
| 756185 | 339684 | desk | C | Thin surface behind cat and monitor. No coherent unit visible. |
| 954696 | 359931 | desk | C | Visible patches under computers and boxes do not establish worktop limits. |
| 963315 | 136917 | desk | C | Only surface around cat and keyboard. No reliable unit boundary. |
| 993526 | 318906 | desk | C | Top strip around notebook and monitor only. Support outside frame. |
| 1033799 | 305093 | lamp | C | Exposed internal development. Integrity checks only. |
| 1033800 | 305093 | lamp | C | Exposed internal development. Integrity checks only. |
| 146589 | 166565 | lamp | C | Tiny rear dome with support obscured. Insufficient evidence of standalone lamp. |
| 839535 | 375590 | lamp | C | Left sconce on wall bracket. Exclude shade and bracket as standalone lamp. |
| 839536 | 375590 | lamp | C | Right sconce fixed to wall above bed. No freestanding support. |
| 854744 | 422792 | lamp | C | Small blurred green column at upper edge. Neither attachment nor base clear. |
| 954106 | 484123 | lamp | C | Exposed internal development. Integrity checks only. |
| 954107 | 484123 | lamp | C | Exposed internal development. Integrity checks only. |
