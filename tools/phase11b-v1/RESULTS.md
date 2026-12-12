# Phase 11B · Stopped before detector capture

11 December 2026 · parent `7d8a705` · **Inconclusive, execution blocked**.

The authorized launcher exited with code 1 before processing the first training photograph. The original model was loaded and the nine text-only aliases encoded. There were zero original-detector forwards, zero cache completions, zero optimizer updates, zero epochs and no new checkpoint. No semantic-evidence decision or 11B performance measurement exists. The no-retry instruction prevented a second launch.

## Failure and repair

The original capture code expanded the serialized inference object as keyword arguments to the v2 constructor while replacing the cohort. This raised `TypeError: make_contract() got an unexpected keyword argument 'settings'`. The serialized field is `settings`, while the constructor expects `inference_settings`. The new request builder passes the explicit constructor fields, carries the correct role, and validates the reconstructed identity before capture. The historical v2 library was unchanged.

The first seven tests missed this boundary. Three additional CPU tests now check all 87 request contracts, invalidate changes to aliases or precision, and exercise a synthetic v2 cache write, read and reuse with a fake detector. All 10 Phase 11B and 8 Phase 11A tests passed. Actual GPU capture and training after the fix remain untested. The single-use launcher retains its exclusive destination and original parent guard. The failed attempt must remain intact.

## Evidence preserved

- Training split unchanged at 55 photographs, 52 groups and 158 admitted boxes. Diagnostics retain 13 photos, 13 groups and 46 boxes. No overlap or new annotations. The 186 restrictions, 41 scoped entries and 1,344 inactive drafts remain unchanged.
- 11A query matching on existing caches gave 84 Chair positives, six ranking pairs, 40 isolated Chair-versus-rival terms, 18 isolated other-object-versus-Chair terms and 262 scoped Chair-negative queries. These are available terms, none optimized. The two training-side stool annotations remain context only. Footstools, step stools and ottomans are outside the alias set.
- Offline 11A verification passed for all 68 cache bindings, 55 training masks, 70 historical steps, 32 outputs and checkpoint identities. E18 verified four original/historical checkpoints and E22 reconstruction matched its preserved digests. The original seven-prompt CPU baseline reproduced 42 TP, 25 FP and 19 FN on the exposed panel. No new detector scores or reserved-set results were produced.
- Exit telemetry recorded 2.198 seconds from GPU stage start, 660,623,872 peak allocated bytes and 708,837,376 peak reserved bytes. The complete failed attempt occupies 53,248 allocated bytes locally under `data/open-images/experiments/phase11b-v1/`. See [attempt metadata](attempt.json) for hashes.

## Fixed design, untested on GPU beyond text encoding

The [configuration](config.json) pins the original seven prompts plus nine Chair descriptions. The design scores aliases using the same normalized query embedding and original calibration in the detector output hook. Matching requires exact saved box equality and maximum original logit error of 0.00001. V2 stores the native seven-prompt candidate stream and binds the additional text identities. The associated private arrays would preserve all queries, alias logits and visual features.

A zero-initialized, bias-free vector of 528 parameters combines 512 normalized class features scaled by 16, seven tanh-compressed original logits and nine tanh-compressed alias differences from Chair. Subtract the per-image mean feature vector of the 64 highest original Chair queries. Apply tanh to the dot product and add only to Chair, bounded at ±1 logit. Disable to return original logits. Positive softplus doubles weight on missed Chairs. Same-object ranking and relative competition use margin 0.25. Negative softplus is confined to trusted queries. Add mean squared correction and normalize by source group. The final endpoint would be epoch five.

The predeclared signal gate requires max-alias AUC of at least .65 against scoped regional maxima and .60 against isolated competing objects, with alias margin over other categories reaching .65 AUC against those objects. Also require either a .25 logit gain on missed positives across two training groups or alias-minus-Chair AUC of at least .60. No development scores select aliases or train the residual.

## Recommendation

Request one separately authorized recovery with the same fixed configuration, a fresh private destination and prior usage charged to the original limits. Keep the original and Phase 11A endpoints unchanged. Stop on any safety or signal gate failure.
