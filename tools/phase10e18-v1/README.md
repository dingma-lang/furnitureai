# Offline annotation preparation

The [results and acquisition scope](RESULTS.md) describe the completed version. The private output is under `data/licensed-rooms/preparation/phase10e18-v1/` and is excluded from Git.

- `native-import.json` contains one entry per historical optimization or inactive training-side photograph. Each entry's `envelopes` are import-compatible positive source records in oriented pixel XYXY; `context` preserves all native annotations, dispositions and original geometry. Keep image permissions, groups, protected regions, completeness and historical cohort with every envelope. The same instance appears in context and in its envelope; count the envelope once. The envelopes never authorize a training update.
- `machine-proposals.json` contains only unverified saved-model proposals. Do not concatenate it with positive envelopes.
- `conditional-acquisition.json` identifies the three evidence-only candidates, native annotation IDs and proposed caps. No acquisition client is included.
- `checksums.json` binds the four prepared outputs. Public fingerprints are stored in `output-hashes.json`.

From the project root, run the following CPU checks.

```bash
.venv/bin/python -B -m unittest discover -s tools/phase10e18-v1 -v
.venv/bin/python -B tools/phase10e18-v1/verify.py
```

`prepare.py` builds a fresh version from the pinned local input records and streams the original local publisher files to verify annotation content before publication. It refuses an existing completed directory. `verify.py` is the read-only command for the existing version. The optional `inspect_candidates.py OUTPUT.jpg [--masked]` recreates private inspection sheets in a new local file. Keep all photographs, derivatives and rights ledgers out of Git.
