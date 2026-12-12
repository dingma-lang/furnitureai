# Modern-room review and private creator intake

Open **http://localhost:8785/** in a Windows browser. If the server has stopped, run this from the WSL project root.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B tools/phase10e17-v1/serve.py
```

## Review the two existing photographs

| Project | What needs a decision |
|---|---|
| [Lake-view](http://localhost:8785/review/195256255) | Inspect the connected sectional, its clipped left edge, the coffee table, the two patio chairs through the glass, and the possible small table between them. Distinguish reflections from physical objects. |
| [Winnipeg](http://localhost:8785/review/178637758) | Inspect the partial foreground table and the entire enclosed TV storage unit. Determine whether the right-edge object is an identifiable standalone lamp. Keep the ottoman-like object unresolved unless its seating function is clear. Review visible personal material before qualification. |

1. Compare the displayed photo, dimensions, source and creator credit. Use **Inspect at original size** to examine clutter or fine boundaries. The source notes are inspection prompts. Both projects start with zero boxes.
2. Select **Draw one optional correction/proposal**. Drag around one physical object's visible extent. Drag inside the box to move it or drag its lower-right square to resize. The four numeric fields allow exact pixel-edge correction. **Undo** reverses the last annotation change. See the definitions linked above the image for all seven categories.
3. Choose a category, enter your reviewer name, date and concrete evidence. In the evidence describe occlusion, truncation, fragmentation, uncertain boundaries or reflections where relevant. Select **Explicitly confirm this object**, **Ignore ambiguous region** or **Reject proposal**. Unfinished boxes can stay proposals. A confirmed box stays in the private draft until dataset qualification.
4. Review Sofa, Chair (including seating stools and bar stools), Table, Bed, Desk, Cabinet and Lamp separately. Record unknown, partial or complete. Partial and complete require reviewer, date and category-specific evidence. To record a reviewed absence, describe the full-image inspection in the complete state's evidence. Complete requires any unresolved proposal or ignore affecting that category to be resolved or the category marked partial. Editing boxes resets class completeness for reinspection.
5. Click **Save private draft**, check the displayed revision, then reopen the same project to continue. Corrections create new revisions. A stale tab must reload. Original source bytes and native annotations remain fixed. The server writes only inactive draft JSON under `data/licensed-rooms/private-intake/phase10e17-v1/<project>/draft-*.json`. Earlier revisions remain readable locally. Marking a region ignored or a class unreviewed creates zero negative targets. No activation or scoring endpoint exists.

## Receive a future creator submission

The eight positions in [slots.json](slots.json) are collection targets. All are vacant. Assign T1–T6 to training and E1–E2 to a separately sourced evaluation pilot **before model exposure**. Hold the creator, room, session and all related views together. Require at least four independent training components and two distinct evaluation components. The two evaluation photographs can test collection quality only. Keep the previously exposed 19-photo panel and all training/development relationships out of evaluation.

1. Obtain appropriate collection approval before accepting new image files. The creator supplies the final file, permission statement and related-view information privately. There is no automatic contact or external upload. Use a still JPEG, PNG or WebP, at most 12 MiB. Photograph a room the creator is authorized to share. Before submission remove GPS metadata and location-revealing details, personal documents, family photos, addresses, readable screen content and reflections where necessary. Collect releases or use a different scene if people can be identified. Hash the exact **final sanitized file**. Record any edits and their relationship to other versions.
2. Keep originals, releases, private contact details and the complete receipt registry in access-controlled local storage. On WSL use a private Linux directory with mode 0700 and files with mode 0600. Avoid cloud-synchronized folders, public Git, browser sync, and shared Downloads. Use opaque room/session IDs. No address is needed. Use the [permission template](CREATOR-PERMISSION.md).
3. Open [Creator photograph intake](http://localhost:8785/creator). Select the file, then the intended slot. Enter truthful identities, source, credit, opaque groups, purpose and exposure. Select the genuine evidence file (up to 2 MiB). Confirm only documented rights and resolved privacy. Choose **Export permission intake before annotation** and save it in private storage. This works for either purpose with zero labels. It does not attest annotation completeness.
4. A custodian verifies the grant contents, authority, scope, privacy and third-party releases against the exact photo and hash. Run the check below using the **complete** private registry directory of prior slot receipts. Use an empty registry directory only for the very first submission. A successful check means metadata and bytes agree. Insufficient permission, unknown groups or mismatched purposes remain pending or excluded.

```bash
.venv/bin/python -B tools/phase10e17-v1/submission.py \
  /private/new/receipt.json /private/new/photo.jpg /private/new/grant.pdf /private/registry
```

5. Compare near-duplicate views, edits/crops, photographer aliases, physical rooms and related sessions against authorized historical references and other submissions. Record reviewer, date, compared IDs/hashes, group connections and match or unresolved disposition privately. The CLI checks exact hashes, documented group connections, the historical exclusion registry, the 19 exposed panel references and the three E16 photographs. It cannot resolve undisclosed aliases or identify the same room visually. Do not accept a slot until the rights and duplicate checks are documented. Keep the permissions receipt for every assigned slot in the registry. Any accepted source groups and partitions require a separately qualified manifest before model use.
6. Independent evaluation additionally requires seven-category completeness, documented ignores and a second annotation check before freezing the set. Keep evaluation material inaccessible to training and tuning. A training-side image cannot move into the independent pilot after model exposure.

## Verification

```bash
.venv/bin/python -B -m unittest discover -s tools/phase10e17-v1 -p test_review.py
.venv/bin/python -B tools/phase10e17-v1/browser_test.py
.venv/bin/python -B tools/phase10e16-v1/verify16.py check
```

The browser integration test uses the existing Windows Chrome renderer with GPU disabled and the existing VS Code Node runtime. It opens the two real projects read-only. All edit/save and creator-export exercises use generated synthetic pixels and a temporary revision store. The production server binds only to loopback. Stop it with Ctrl-C when finished.
