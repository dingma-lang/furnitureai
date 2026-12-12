# Phase 11B recovery · 11 December 2026

**Successful on the exposed development panel. Generalization remains uncertain.** All three additional matched Chairs came from a single photograph. This was the one authorized recovery from `d30c2fa`. The [interrupted attempt](RESULTS.md) remains intact.

## Operating point and ranking

The fixed endpoint was saved before the 13 diagnostic and 19 development captures. The same 19 exposed photos have 61 scored objects across Sofa, Chair and Bed. Use 0.15 confidence, class-aware NMS at IoU 0.50, the historical candidate floor of 0.001 and the existing annotation and ignore scopes. AP uses the full saved ranking. Only the applicable scopes contribute scored errors.

| Detector | P | R | TP / FP / FN | AP50 | AP75 | Chair P | Chair R | Chair TP / FP / FN | P at exactly 42/61 | P envelope ≥42/61 |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| Original | 62.69% | 68.85% | 42 / 25 / 19 | 74.99% | 55.28% | 55.81% | 61.54% | 24 / 19 / 15 | 68.85% | 68.85% |
| 11A | 62.69% | 68.85% | 42 / 25 / 19 | 74.99% | 55.27% | 55.81% | 61.54% | 24 / 19 / 15 | 70.00% | 70.00% |
| 11B | 64.29% | 73.77% | 45 / 25 / 16 | 79.31% | 60.67% | 58.70% | 69.23% | 27 / 19 / 12 | 80.77% | 81.13% |

The matched-recall columns describe the PR curve only. The historical envelope allows higher recall and peaks for 11B at 43/61 with 10 FP. At exactly 42/61 there were also 10 FP. No decision threshold was changed.

- All 42 original matches remained. Three competing Sofa votes switched to Chair. Their original Chair scores already exceeded 0.15. Of 12 remaining Chair misses, nine had no geometrically matching Chair score at 0.15 and three lost category competition. Five of those nine cannot cross 0.15 even with +1 logit. Every miss had some box at IoU ≥0.50.
- Four new scored Chair FPs (0.161–0.180) and four removed, using exact photo, category and box identity. One duplicate FP remained in aggregate. After NMS the original, 11A and 11B emitted 284, 282 and 294 detections, including 57, 57 and 70 Chairs. Raw Chair winners increased from 69 to 91 versus original. Unscored Chair detections increased from 14 to 24. These require additional evidence. Unknown predictions are excluded from FP counts.
- Geometry was identical for each query. Two retained matches changed selected boxes and crossed IoU 0.75 upward, none downward. Chair mean matched IoU rose from 0.813 to 0.829 and AP75 from 31.75% to 40.99%. Sofa stayed at 11/1/2 with AP75 rising from 69.31% to 76.24%. Bed stayed at 7/5/2 with AP75 64.78%. Changing Chair votes can alter the chosen boxes for other categories despite unchanged non-Chair logits.
- Training Chair coverage at IoU 0.50 rose from 70 to 74 of 88 (five gains, one loss), and at 0.75 from 53 to 59. On the disjoint 13-photo diagnostic cohort it rose from 17 to 19 of 27 and 14 to 16 respectively. At 0.50, Sofa 10/10, Table 3/3, Bed 3/4, Desk 1/1 and Lamp 1/1 remained stable. No diagnostic Cabinet target was available. These partial annotations support positive coverage only.

## What the adapter learned

All nine fixed descriptions used the same visual queries as the seven original prompts. On the 55 optimization photos, maximum alias score AUC was 0.947 against 16 scoped negative-region maxima and 0.873 against 18 isolated competing objects. Original Chair alone reached 0.897 against competitors. The alias margin over other classes reached 0.993. Alias uplift alone reached only 0.392, but 11 source groups had missed positives with at least +0.25 logit uplift, satisfying the alternative gate.

| Recovered query | Chair score before → after | IoU | Logit change | Visual / native / nine aliases before tanh |
|---|---|---:|---:|---|
| 1349 | 0.270 → 0.448 | 0.846 | +0.789 | +1.060 / −0.005 / +0.014 |
| 1906 | 0.246 → 0.402 | 0.845 | +0.725 | +0.914 / −0.007 / +0.011 |
| 1914 | 0.230 → 0.374 | 0.774 | +0.690 | +0.845 / −0.006 / +0.009 |

The visual coordinates dominated these dot products. The direct alias contribution was small and positive. This decomposition cannot isolate how the aliases influenced learning. Across 68,400 panel queries, mean signed Chair correction was −0.064, mean absolute 0.243 and peak absolute 0.980. None of the 313,200 queries across all splits reached |correction| ≥0.99. Chair prediction volume still rose 22.8% after NMS.

## Training and preservation

- [Configuration](config.json) unchanged. Nine aliases, fresh zero-initialized 528-parameter Chair adapter, ±1 logit, AdamW 0.001, batch four, seed 11161. The 55 training photos from 52 groups provided 84 matched Chair positives, 262 scoped negative queries, 58 competition and six ranking pairs. Unknown background remained ignored.
- Epoch mean weighted loss 0.87354 → 0.80219 → 0.78040 → 0.76787 → 0.75558. Unweighted positive 1.8664 → 1.6102, competition 0.1721 → 0.1291, rank 0.1152 → 0.0983, negative 0.000087 → 0.000101, regularization 0.0279 → 0.1015. Gradient norms 0.180–4.340 before clipping, 42/70 above 1.0, all finite. Median training positive score rose from 0.242 to 0.422. Median scoped negative remained near 0.0001.
- Interrupted attempt verified at zero forwards, epochs and updates. Recovery on RTX 4070 Laptop completed 87 forwards, 70 updates and five epochs in 66.302 GPU-stage seconds. Peak allocated 2.490 GiB, reserved 2.756 GiB. Final combined private allocation 374,116,352 bytes including 53,248 previously used. No second recovery.
- Local checkpoint `data/open-images/experiments/phase11b-recovery-v1/adapter.pt` SHA-256 `aed0112cf7fbacc61dbf45c629a6985e114ed1d1bfb18626ca22f2dcc2aa6897`. Original model SHA-256 `e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7`. 11A adapter SHA-256 `6ac4083887b4dcd136961a8976a53b0aec27a8ba20d7892a9b102fbe20fdcdd5`.
- 10 Phase 11B and 8 Phase 11A CPU tests passed. All 87 contracts, original images, receipts, predictions and saved endpoint tensors verified. Original prompt logit and box error zero. All 418 pretrained parameter tensors and buffers preserved. Largest CPU residual replay discrepancy 0.000003815 within 0.000005. Original and 11A historical panel summaries reproduced exactly. Frozen and independent data remained untouched.
- [Panel results](panel-results.json) and [recovery checks](recovery-results.json) contain compact summaries. With private inputs in place, run the following read-only checks from the project root.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -B tools/phase11b-v1/evaluate_b.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -B tools/phase11b-v1/verify_b.py
```

**Next action** — Keep 11B fixed and prepare a separate, source-disjoint, completely annotated Chair/Sofa room comparison to check the category switches and extra detections before considering deployment. No independent scoring or deployment occurred.
