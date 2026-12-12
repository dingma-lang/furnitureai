# Phase 10E.19 • Targeted rights verification

11 December 2026 · E18 parent `b10b6c8` · three approved IDs only

**A supported 0 · B unresolved 3 · C unsuitable 0.** No acquisition request. Ten native boxes with ten polygon masks can be traced to source records. Zero photographs or labels qualify for activation.

| COCO train2017 | Original Flickr photo ID | Pixels | LVIS v1 train class | Target annotation IDs | Boxes / masks | Decision |
|---|---|---|---|---|---:|---|
| 141346 | 5272477146 | 640 × 427 | table_lamp 1051 | 511361–511363 | 3 / 3 | B |
| 28281 | 5187802452 | 480 × 640 | desk 361 | 718875, 718876 | 2 / 2 | B |
| 42492 | 7375922896 | 640 × 480 | cabinet 181 | 253001–253005 | 5 / 5 | B |

## Evidence and access boundary

[Evidence ledger](evidence.json) records the exact unrequested source and object URLs, dimensions, COCO metadata, individual decisions, native boxes, mask digests, overlap pairs, LVIS flags, source hashes and E18 proposal digest. The proposal's identities, restrictions and empty acquisition list matched exactly.

For each ID, COCO records licence 4 (CC BY 2.0). The saved [individual rights records](../../reports/phase10e9-v1/rights-by-ID.json) lack an independently verified photographer, licence evidence URL, retrieval date and commercial training clearance. No alternate photo-specific grant was found in the local project records. The saved [annotation provenance](../../reports/phase10e9-v1/annotation-provenance.json) separately identifies COCO Consortium and LVIS (Gupta, Dollár, Girshick) annotations under CC BY 4.0. This report selects source records and computes overlap and geometry summaries.

The [November 23 access record](../../reports/phase10e9-v1/source-access-evidence.json) closed the Flickr page route. The [November 24 API assessment](../../reports/phase10e10-v1/API-access-assessment.json) documents a key requirement and unresolved authorization for the proposed use. Both saved response hashes matched. These are historical access checks. They establish neither current API permission nor a photograph-specific prohibition. No credentials were sought or inspected. No live checks or retries were made.

Reconsider an ID only with permitted access and authoritative photo-specific documentation, such as a grant from the verified rights holder covering acquisition and intended commercial ML use. An API route also needs provider approval for the intended application and authorized credentials. A key alone cannot establish reuse rights. Retain identity, exact terms, source, evidence URL or grant, date and hash, creator credit, required notices and any changes.

## Annotation and isolation findings

Streaming the original local publisher files verified 28 COCO annotations and all 21 shortlisted LVIS records across these three images. Native XYWH uses top-left origin in original pixels. Polygon XY extents match each of the ten boxes to eight decimal places. They comprise 25 component polygons. IDs, boxes and mask digests are distinct within each photograph. Physical object count, pixel registration and visual suitability remain unverified.

- **Lamp** — Three disjoint table-lamp boxes. Exclude two separate lampshade labels from the count. Whole-lamp suitability remains open.
- **Desk** — 718875 is only 11.53 pixels wide. 718876 has 15 polygon components and overlaps COCO dining table 393480 (class 67) at box IoU 0.953719. Preserve the category conflict and possible truncation.
- **Cabinet** — 253004 and 253005 overlap at IoU 0.101839. Whole cabinets versus fronts or built-ins remain unresolved. LVIS explicitly marks category 181 nonexhaustive. No photograph establishes project-wide completeness or new negatives.

No candidate COCO or Flickr ID matched the 59 optimization, 19 internal-development, 36 other development or 60 originally reserved Phase 5 slots, or the wider historical exclusion registry. No linked creator alias or prior filename match surfaced. Distinct source IDs cannot rule out reposts or shared rooms. Creator and capture groups remain unknown. No candidate pixel or perceptual checks were possible. All three remain unassigned.

## Next action

Use the already acquired **Phase 7 and 8C LVIS pilot** with saved individual photographic licence evidence and native masks. The existing combined readiness summary lists 41 Desk, 15 Lamp and 7 Cabinet mask-backed boxes from those sources before internal-development exclusion. These 63 are a screening ceiling. In a separate CPU-only pass, first exclude exposed and protected groups, then check whole objects, source masks and cross-label conflicts on eligible local training images. Preserve all historical masks and keep uncertain cases inactive. Do not repeat the blocked requests.

## Reproduction and limits

From the project root with existing private evidence, run the following read-only checks.

```sh
.venv/bin/python -B tools/phase10e19-v1/audit.py
.venv/bin/python -B -m unittest discover -s tools/phase10e19-v1 -p test_rights.py
.venv/bin/python -B -m unittest discover -s tools/phase10e18-v1 -p test_native.py
.venv/bin/python -B tools/phase10e18-v1/verify.py
.venv/bin/python -B tools/phase10e16-v1/verify16.py check
```

Ten focused and seven prior tests passed. E19 replay, the E16 preservation seal and E18 replay passed, including four output hashes, four checkpoint hashes and both inactive room projects. The 184-box import, 1,344 draft proposals, 186 restricted entries and 41 prior scoped negative entries remain unchanged. Zero provider evidence requests, zero evidence bytes, zero photo bodies, zero model calls and zero updates. Git publication is separate from evidence traffic. No archives were extracted.

The four-file E19 work directory occupies 53,248 allocated bytes including its directory block, below 8 MiB. This excludes Git bookkeeping.
