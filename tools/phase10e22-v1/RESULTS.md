# Phase 10E.22 · Table and Cabinet recovery

11 December 2026 · parent `4540b57` · CPU only · inactive

**17 source-supported additions, 13 with native polygon masks.** The 16 Tables comprise eight LVIS coffee tables, five COCO dining tables, one Open Images dining table and two Open Images nightstands. The Cabinet is an Open Images wardrobe. This is assistant qualification against existing photographs and publisher geometry. No human confirmation, new annotations drawn, new hard negatives, detector runs or dataset activation.

## Decision ledger

[Manifest and per-record reasons](manifest.json) · [110 new visual observations](inspection.tsv) · [Query traces and decisions](evidence.md)

| Candidate class | Native rows | Newly qualified A | Ambiguous B | Excluded C | Already counted |
|---|---:|---:|---:|---:|---:|
| Table | 78 | 16 | 27 | 34 | 1 |
| Cabinet | 44 | 1 | 15 | 28 | 0 |
| Total | 122 | 17 | 42 | 62 | 1 |

The inventory spans 49 photographs in 47 recorded source groups with 68 masks. Twelve direct E18/E20 decisions were carried forward unchanged in effect, including LVIS 1202542 already in the parent, seven unresolved or withheld and four excluded fronts. The 110 other records had no direct decision in those two inspection ledgers. This does not establish that nobody ever looked at those scenes. The fresh pass yielded 17 A, 35 B and 58 C. Of the 62 total C records, 25 are aliases. The native rows have been retained.

For each new review, compare the whole scene, source extent and enlarged region with native polygons where available. Require a distinct piece of furniture with support or enclosure and a reliable visible extent under the [seven-category specification](../../reports/phase10e15-v1/seven-category-annotation-spec.md). Preserve clipped and occluded visible boxes without guessing hidden geometry. Exclude countertop fragments, bare shelves, ambiguous desk surfaces, individual doors, multi-unit banks and group labels. Keep all uncertain regions protected. The wardrobe's crown, side boundaries, closed doors and base give direct whole-unit evidence. Four overlapping labels on it provide no additional objects. COCO 1965315 and LVIS 438818 also describe one table. The pink table in the same room is distinct.

The 17 additions fall into three prior handling groups.

- Four context-only Open Images boxes now have whole-object evidence.
- Eight LVIS coffee tables were held by conservative overlap checks. Their masks and local context distinguish them from nearby furniture or duplicate representations.
- Five COCO dining tables were historically masked under the broader mapping policy. Each has new object-specific visual and mask evidence, with no earlier E18/E20 individual rejection. All five retain coincident historical restricted boxes. These are additive inactive mappings only. Historical ignore rules still apply. A future loss consumer must explicitly reconcile task-specific restrictions before using them. The other 12 additions have no identical historical restriction, although nearby protected objects can overlap.

## Scope and preservation

The 101 training-side records consist of 59 historical optimization photos and 42 inactive expansion photos. Exclusion checks propagate source IDs, creator aliases, group and content identities before opening a photo. No exposed development, reserved or frozen images contributed. E18 reconstruction verified photo-specific saved CC BY 2.0 evidence, creator records, image SHA-256, identity orientation, dimensions and source grouping. Source annotation attribution remains separate under CC BY 4.0. These are offline preserved grants, with no new external rights or release clearance. Direct comparisons matched 236 Open Images, 868 COCO and 1,168 LVIS rows against their original files. Among candidate photos there were no other-image hits against 324 local screening entries using source identity, bytes, decoded pixels, dHash distance ≤4 or pHash distance ≤6. Shared creators remain grouped. These checks cannot establish distinct physical rooms.

The additions span 16 photos in 15 known groups, all already in the positive pool. Table coverage grows from one photo and group to 15 photos and 14 groups. Cabinet adds one photo and group for that class. No new overall photo or group. Removing just the additive entries reconstructs all parent photo records exactly, including 186 restrictions, 41 scoped Chair-negative regions, completeness unknown for every class, all context masks and historical targets. The 33 inactive overlays stay outside the additions. The 1,344 separate automatic drafts remain inactive. Missing labels imply no negatives.

| Class | Prepared boxes | Masks | Photos | Groups | Original cached targets | Matched IoU ≥.50 | Matched IoU ≥.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sofa | 40 | 38 | 34 | 32 | 40 | 35 | 30 |
| Chair | 115 | 89 | 43 | 41 | 114 | 86 | 66 |
| Table | 17 | 14 | 15 | 14 | 17 | 14 | 11 |
| Bed | 28 | 15 | 25 | 22 | 28 | 26 | 19 |
| Desk | 6 | 6 | 6 | 6 | 6 | 6 | 5 |
| Cabinet | 1 | 0 | 1 | 1 | 1 | 1 | 1 |
| Lamp | 3 | 3 | 2 | 2 | 3 | 3 | 3 |
| Total | 210 | 165 | 68 | 65 | 209 | 171 | 135 |

## CPU replay

Original weights use 59 E1-indexed optimization caches plus eight E21 captures. COCO 109578 on photo 208995 has no compatible original cache. E5 is an adapted state with only the same 59 optimization photos, 200 targets, no recovered Desk or Lamp caches. Never pool states. Reuse all 3,600 saved queries per photo, seven ordered prompts, FP16 capture with FP32 logits/boxes, bottom/right padding reversal and clipped normalized boxes. E1 uses reconstructed preprocessing records with no direct comparison to historical input tensors. Use E21's top class per query, .001 floor, class-aware IoU >.50 NMS, cap 300, score ≥.15, and descending-score one-to-one matching. The original and adapted snapshots are training-side diagnostics. Confidence is uncalibrated. Incomplete annotations prevent estimating precision from unmatched predictions.

For the 17 additions original OWLv2 matched 13/16 Tables and 1/1 Cabinet at IoU .50, with 10 Tables and one Cabinet also passing .75. Desk outranked Table on both nightstands. The glass coffee table scored 0.149904 at IoU .916. No new instance missed at .50 from NMS. E5 matched 12/16 Tables and the wardrobe at .50, 11/17 overall at .75. Its strongest Table queries on four misses lost to Desk three times and Chair once. E5 gained the glass table but lost the dining table with laptop and the pink play table. Higher scores do not demonstrate improved generalization.

On the 17 additions, one-to-one counterfactual assignment with the historical matching cost yielded 17 distinct within-photo assignments at IoU ≥.50 in both states. Original had 15 at ≥.75, 15 with the correct top class and 12 with both correct top class and score ≥.15. Assignment is geometric training feasibility only. The historical loss permits Sofa, Chair and Bed. No loss gate or classifier was changed.

## Ranking versus filtering

An attributed suppression requires a successful pre-NMS one-to-one match at the indicated cutoff, loss of that match after NMS, and a directly identified earlier retained same-class box with mutual IoU >.50 before the cap. The narrower E21 pattern additionally requires that exact suppressor to win the same target at .50 and lose at .75. The score-limited column counts .50 hits where the strongest correctly winning .75 query exists but falls below cutoff. Lower rows are existing E21 diagnostic grid points. They overlap and must never be summed.

| Original score | Direct losses .50 | Direct losses .75 | Same-target pattern | Photos / groups | Score-limited .75 |
|---|---:|---:|---:|---:|---:|
| .15 | 2 | 8 | 6 | 6 / 6 | 21 |
| .10 | 2 | 15 | 13 | 11 / 10 | 14 |
| .05 | 1 | 15 | 14 | 12 / 11 | 16 |

Desk 254745 query 1956 scored .512346 at .745422 IoU. Query 1704 scored .103577 at .777932 IoU. Their mutual IoU was .564452. At .15 the tighter candidate fails even without NMS. At .10 and .05 the direct suppression explains the strict miss. The primary .15 pattern recurs on four Chairs and two Beds. Original pre/post counts were 173/171 at .50 and 143/135 at .75. Two Bed targets lost .50 matches. E5 shows 21 same-target cases at .15, including five also seen in original. E5 has known score inflation and includes optimization images. No independent evidence supports changing production NMS or the threshold.

**Next action.** Prioritize acquisition of source-annotated whole cabinets and bedside tables with dedicated desks as contrasting examples across independent rooms. Require visible enclosure/support, identity separation and explicit completeness before assessing precision. Close this inventory pass. One wardrobe, two nightstands and no new trusted negatives cannot justify broad classifier adaptation. Retain the six original ranking cases as future regression fixtures.

## Reproduction

Local full inactive dataset at `data/licensed-rooms/preparation/phase10e22-v1/prepared-v1/native-import.json`, SHA-256 `4aa261d7cc018efd20cb79eecf98a334c462f09e2f00532b84945cedd170d9aa`. The sibling coverage and decision files are pinned by the public manifest. The compact ledger plus the pinned E20 parent and inspection order reconstruct the private additions. Photographs, attribution files, masks and raw caches stay local. The no-argument command verifies an existing version. Only a fresh destination accepts `--publish`.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src HF_HUB_OFFLINE=1
.venv/bin/python -B tools/phase10e22-v1/prepare22.py
.venv/bin/python -B tools/phase10e18-v1/verify.py
.venv/bin/python -B tools/phase10e21-v1/analyze21.py
for phase in 18 20 21 22; do
  .venv/bin/python -B -m unittest discover -s "tools/phase10e${phase}-v1" || exit 1
done
```

Verified identical private rebuild and digests. E18 replay verified four historical outputs, two inactive intake projects and four checkpoints (original OWLv2, Phase 5C, SigLIP 2 and E5). E20 prepared file checksums and E21 prediction receipts and all nine original grid outcomes matched. Focused CPU tests passed 7 + 10 + 7 + 10 = 34.
