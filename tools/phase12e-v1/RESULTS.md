# Phase 12E • Spatial agreement and localization quality

**Keep Phase 11B.** Four-fold out-of-fold source-balanced IoU error fell from 0.11945 for a constant to 0.11796 with context, a 1.24% gain against a required 5%. Removing the most favorable group reversed the gain. The experiment stopped before any final fit, checkpoint, new diagnostic scoring or deployment.

## What changed in matched recall

[Exact operating points and audit](RECALL.md) · [Machine-readable cutoffs](recall.json)

The historical comparison changed both the target and the method. Count complete score ties and take the highest observed precision at exactly 42 or 45 of 61 true positives. No interpolation. The compatible envelope instead allows higher recall. At 42/61, 11B's exact precision is 80.77% and its envelope is 81.13% at 43/61. The other five exact points equal their respective envelopes. Original OWLv2 needs a score cutoff of 0.040878151 to reach 45 hits, admitting 120 scored false positives. The 0.15 operating cutoff was unchanged.

| Model | Exact P at 42/61 | Exact P at 45/61 | P / R at 0.15 | AP50 / AP75 | TP / FP / FN |
|---|---:|---:|---|---|---|
| Original | 68.85% | 27.27% | 62.69 / 68.85% | 74.99 / 55.28% | 42 / 25 / 19 |
| 11B | 80.77% | 73.77% | 64.29 / 73.77% | 79.31 / 60.67% | 45 / 25 / 16 |
| 12D | 84.00% | 76.27% | 64.29 / 73.77% | 79.46 / 60.78% | 45 / 25 / 16 |

The 19 photographs are exposed development material. Their cached outcomes were used only to reproduce the requested metrics. No precision claim is made for incomplete diagnostics.

## Frozen design

[Plan](plan.json) · [Grouped measurements, hashes and folds](assessment.json)

- The native mask and box audit reconstructed all 164 selected queries and all 526 individual features exactly. The 12 Chairs and 10 Sofas came from 16 real training source groups. Annotation status, ignored regions, visible-mask support and instance identities match 12D. No unmatched queries received targets.
- From the same photo's 3,600 raw 11B votes, exclude self and zero-area boxes. Search without a score floor for neighbors at IoU ≥0.20. Sort same-class and competing votes independently by confidence then query ID. Within each, collapse duplicates at IoU ≥0.90, retaining at most eight geometrically distinct votes. No target, group, instance, or annotation input enters the feature function.
- Sixteen features cover missing neighbors, same-class vote share, same and competing overlap, overlap with the strongest peer, center offset and spread, width and height agreement, absolute log area difference, both containment directions, relative boundary error, and local score mean and spread. Agreement uses square-root score weights. All selected queries had a same-class neighbor. Repeated boxes are correlated predictions of one image.
- Each fold held out four groups. Query counts were 62, 37, 34 and 31. Both predictors used closed-form FP64 ridge with penalty 0.25 and an unpenalized intercept. The spatial predictor appended 16 features to the same 526 inputs. Training-fold standardization, bounded standardized values and inverse square-root block-width weighting limited feature-scale effects. The reference used a training-fold weighted median, aligned to balanced absolute error. Fold constants were 0.56128, 0.57342, 0.54632 and 0.57765.
- Query MAE gives each prediction equal weight. Instance MAE averages within an object then equally over objects. Group MAE first averages within an object, averages objects within a group and finally averages groups. Fits use the same group weights. Correlations below pool out-of-fold predictions. The fold constant varies across folds, so its pooled correlations do not measure within-fold ranking skill.

## Quality results

| Predictor | Query MAE | Instance MAE | Group MAE | Pearson | Spearman | Moderate MAE | High MAE | High bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant | .14052 | .12725 | .11945 | −.152 | −.182 | .08855 | .25900 | −.25900 |
| Individual | .13947 | .12989 | .12701 | −.075 | −.088 | .09687 | .23662 | −.23662 |
| Spatial | .13062 | .12165 | .11796 | .208 | .298 | .08963 | .22410 | −.22410 |

Moderate means 114 queries with 0.40 ≤ IoU < 0.75. High means 50 at or above 0.75. Bias is prediction minus target. The spatial model improved high-quality MAE against both references and cleared the predeclared 0.01 degradation tolerance. It still predicted 0.597 mean quality for boxes averaging 0.821 true IoU. The individual comparison passed. The 5% and source-dependence checks failed.

For each group, positive gain means the reference had higher error. The paired 95% percentile interval for mean gain over the constant was −0.01584 to +0.01606. Against individual features it was +0.00406 to +0.01439. These 10,000 paired group resamples used fixed out-of-fold errors. They omit variability from refitting and overlapping training folds. Only 16 groups contributed, one with 54 queries. Omitting c53e286edae1a97e from the error average changes the gain over the constant to −0.00208. No folds were refit.

| Group hash | Fold | Objects | Queries | Constant | Individual | Spatial | Gain vs constant | Gain vs individual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00654c938f553ec6 | 1 | 4 | 54 | 0.15176 | 0.14199 | 0.13126 | 0.02051 | 0.01073 |
| 0c13081b61f3778d | 3 | 1 | 2 | 0.06104 | 0.05583 | 0.04726 | 0.01377 | 0.00856 |
| 11314dcf60805ae4 | 1 | 1 | 1 | 0.09682 | 0.10254 | 0.08448 | 0.01233 | 0.01805 |
| 3880504aea6c83d7 | 2 | 1 | 6 | 0.08897 | 0.09212 | 0.09103 | -0.00206 | 0.00109 |
| 3ddb976f3efb0e96 | 4 | 1 | 2 | 0.08874 | 0.06993 | 0.06613 | 0.02261 | 0.00380 |
| 41e31a408a6c20a1 | 1 | 1 | 4 | 0.21050 | 0.20585 | 0.19710 | 0.01340 | 0.00875 |
| 4a9befa0f4e71f4c | 4 | 2 | 18 | 0.13912 | 0.12653 | 0.11900 | 0.02012 | 0.00753 |
| 4c365fe23eceebdd | 4 | 1 | 9 | 0.08672 | 0.10035 | 0.07881 | 0.00791 | 0.02154 |
| 56b002066ccd6f6d | 1 | 1 | 3 | 0.06340 | 0.14996 | 0.15047 | -0.08707 | -0.00051 |
| 68ca9eb1d8457453 | 2 | 1 | 3 | 0.07033 | 0.08050 | 0.08386 | -0.01353 | -0.00336 |
| 7613c9f12f330faf | 3 | 3 | 22 | 0.14693 | 0.13644 | 0.13806 | 0.00887 | -0.00162 |
| a9aae10dba626f9c | 3 | 1 | 8 | 0.13962 | 0.13301 | 0.11334 | 0.02628 | 0.01967 |
| b1a3245ead5a5137 | 2 | 1 | 26 | 0.14458 | 0.14642 | 0.14267 | 0.00191 | 0.00375 |
| b33d6bc9956c5257 | 4 | 1 | 2 | 0.13311 | 0.21281 | 0.19493 | -0.06181 | 0.01789 |
| c53e286edae1a97e | 3 | 1 | 2 | 0.27129 | 0.25131 | 0.21636 | 0.05493 | 0.03495 |
| f65e3efabe42fe69 | 2 | 1 | 2 | 0.01819 | 0.02656 | 0.03262 | -0.01443 | -0.00606 |

Spatial MAE improved in 11 of 16 groups against the constant and 12 of 16 against the individual predictor. Several regressions outweighed most of the gain. Hitting the numerical threshold would have required group MAE ≤0.11347.

## Preservation and stop

One four-fold assessment, eight fold-specific ridge solves and four training-fold constants. No hyperparameter search, full-data fit, new detector forwards, GPU work, rendering or downloads. Private outputs used 122,880 allocated bytes. Verified the original model, 11B, 12D checkpoint and private file fingerprints, historical partitions, cached raw predictions and neutral and disabled scoring. All 13 CPU checks passed. Training-only reconstruction and stored out-of-fold verification require local private records. To check them without rerunning cross-validation:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FURNITURE_11B_RECOVERY=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:tools/phase12e-v1:tools/phase12d-v1:tools/phase12c-v1:tools/phase12b-v1:tools/phase12a-v1 \
.venv/bin/python -B -m unittest -v test_spatial_e test_reconcile_e test_receipts_e
```

The 12D diagnostic records remain sealed, covering nine instances, six groups and 76 queries. No 12E held-out quality, detection, retention, fragment or unscored counts exist. No independent material was scored.

**Recommended next action.** Separately authorize a targeted second-pass feasibility test on real training photographs. Use low spatial agreement among overlapping Chair/Sofa proposals to select one padded region per photo. Reprocess the region at native detector input resolution, map to the original frame and compare same-instance IoU and retained partial seats against 11B. Keep full-frame predictions for the comparison. This concentrates pixels on difficult regions and avoids repeating Phase 9's uniform tiling. No follow-up was started.
