# YuE recovery review — 9 November 2026

The retained semantic-conditioned YuE renders remain experimental candidates. The restored production path has not received a new end-to-end verification, and the failed text-only adapter listening result remains unexplained. This review does not establish readiness to send the combined package to Ravi.

Scope: independent inspection of current source and existing artifacts only. No training, generation, model construction, or model loading. The user's compute pause remains in force. The only artifact checks performed were JSON/metadata comparisons, safetensors header inspection, and file/tensor-payload hashing. Source references below are workspace-relative and refer to the code at review time. The initial `ravi/local/yue_backend.py` SHA-256 was `1f9b05e243ade581ddd413238182d942d1cb03766a4ad51547272e66b19b49d3`.

## Confirmed gaps

### 1. YuE training does not enforce its recorded cache integrity

At review time, `ravi/local/yue_backend.py:166` reads the dataset manifest and line 184 loads an array without comparing its recorded SHA, recipe, cache key, expected shape, or completion marker. The encoder writes hashes and a ready record at lines 139–145, but training does not use them. `ravi/local/jobs.py:231–232` skips preparation/encoding solely because `ready.json` exists.

Consequence: a stale, mixed, incomplete, or modified cache can reach training. This is a concrete missing validation, not evidence that the historical cache was corrupt. The parent has authorized a narrow cache-integrity fix and file-only tests after this review; no retraining follows from that authorization.

### 2. The validation report describes the rejected text-only path, not the restored semantic path

`.local-studio/three-model-study-20261109-corrected/yue-production-validation.json` records jobs `473dfb4729f7405082fa184ee8667b8f` and `6afbd7a4630348a3a2730b192e6c86aa`. Its references point into `diagnostics/yue-matched-conditioning/`. Its successful PCM comparison therefore verifies text-only production against text-only diagnostics. The later listener feedback rejects the adapted text-only result.

Current `ravi/local/yue_backend.py:234–242` instead generates semantic tokens and passes them to native NAR synthesis. That route is consistent with the original intended pipeline by inspection. `ravi/tests/test_yue_text_only_backend.py` covers the text-only helper and adapter merge; it does not exercise the restored semantic orchestration. Compilation is not evidence that the restored orchestration reproduces the original render. Do not reuse the text-only report's `passed_listening_pending` status as semantic-path validation.

The existing semantic render reuse receipt is separate and appropriately states `preserved_candidates_not_new_ratings`, with no new generation. Reusing verified existing audio does not require claiming that the restored code has been rerun.

### 3. Historical wrapper implementation is not frozen by the production receipts

`ravi/local/jobs.py:254–256` imports the wrapper from a mutable workspace path. `ravi/local/backends.py:131–139` verifies the external inference/trainer Git checkouts, but not wrapper bytes. Checkpoints record recipe/cache key and adapter hash (`yue_backend.py:205–208`); effective inference records backend paths and settings (`yue_backend.py:251–264`). Neither freezes the executed wrapper/dependencies.

The original 10k job directory contains no wrapper source archive or source receipt. A current source hash cannot retroactively prove historical wrapper contents. The diagnostic script's implementation hashes and the saved recipes provide useful partial provenance; they do not close this gap for every original render. The parent owns receipt improvements.

Related boundary: installed-weight readiness verifies file existence and size (`backends.py:77–84`), not content hashes at use time. This does not demonstrate a changed checkpoint; it limits what the pinned-revision claim alone proves.

### 4. Original numerical training examples cannot now be independently inspected

For full YuE job `44525662e4fb4763a2ae6b68de650b2a`, all **406 latent arrays are absent**, and `ready.json` is absent. Their manifest and `reclaimed-cache.json` remain. Every manifest array hash agrees with the reclamation record. This is preserved evidence of what was removed, not an opportunity to inspect those tensors' values or decode them now.

Therefore prior claims should remain “preprocessing code reviewed; manifest alignment checked,” not “all actual training audio/latents independently validated.” Re-encoding and reconstruction would require a future authorized compute step. Do not reconstruct the old cache in place or overwrite its historical receipts.

### 5. Pause enforcement is not universal

`scripts/run_corrected_listening_recovery.py` and `scripts/local_model_study.py` check `COMPUTE_PAUSED.json`. The direct worker entry (`ravi/local/worker.py:409–436`) and diagnostic entry points do not currently consult that sentinel. The Metal lock prevents simultaneous jobs, not a paused job from starting.

No such job was started during this review. Until every compute entry point enforces the pause, retaining the user's pause also requires not invoking direct compute commands. This is an operational guard gap, not an audible-quality diagnosis.

## Checks that support the recovery

All six full-run checkpoint files (1k/2k/4k/6k/8k/10k) match their saved SHA-256 sidecars. Each has **392 adapter tensors**, all under NAR attention or NAR MLP paths. No saved tensor targets AR attention/MLP, embedding tables, output vocabulary head, shared final norm, or latent projections. Headers consistently declare rank 8, alpha 16, `nar_attn_mlp`, and `yue2`.

The earlier full-corpus pilot's 1k checkpoint and the full run's 1k checkpoint have identical tensor contents. Canonical hashing of each sorted tensor's name, dtype, shape, and raw payload gives `ad574b6995037f2c01b8d46af572fd32593a2eb35c439e56f05a8b4cdd48e05a` for both. Their whole-file hashes differ because container metadata serialization differs. This strengthens the connection between the retained 100/250/500-step pilot checkpoints and the later run; it does not establish their musical quality.

All **406** dataset records pass these metadata-only checks: caption equals the recorded preparation text; source ID belongs to one of the **100 training recordings**; local offset is a multiple of ten seconds; local offset plus latent duration lies within the prepared source interval (50 ms tolerance). No validation recording appears in these training entries.

Caption alignment is preserved by the preparation code: `worker.py:173–193` crops a described region and saves its text/source bounds; `yue_backend.py:128–140` carries that text into latent subchunks. Whole-piece captions are intentionally inherited by short chunks; this does not prove that every caption describes every short tail. The fixed ten-second split also differs from the preparation preview's equal-part/no-short-tail description (`metadata.py:144–170`). Treat this as a sampling/design limitation, not proof of audio misalignment.

## Is the semantic composer really frozen?

The code and checkpoint targets support that claim. The trainer freezes every existing parameter and enables only newly injected LoRA weights (`.local-runtime/YuE2-Trainer/trainer_core/lora.py:94–110`). Its `nar_attn_mlp` preset lists only NAR attention/MLP projections (lines 28–32). Current strict merging requires the complete matching target set (`yue_backend.py:45–67`).

The native architecture creates separate AR and NAR projections (`.local-runtime/YuE2/src/yue2/modeling_yue2.py:262–275`); AR-only generation uses only the AR path (lines 328–333). The shared final norm is not an adapter target. The checkpoint mapper takes the shared norm from the AR branch and skips the duplicate NAR norm (`.local-runtime/YuE2-Trainer/trainer_core/native_ckpt.py:83–93`); prior review checked the actual duplicate values agree.

There is no newly observed path by which these NAR-only adapters modify AR weights. Existing numerical tests support NAR merge equivalence; an all-AR/shared-state invariant and same-prefix AR-logit/token comparison would provide stronger executable coverage after model-level checks are authorized. Do not claim such a complete real-model comparison was performed here.

## What is still a hypothesis

Aggressive adaptation/overfitting, loss of pretrained acoustic behavior, ten-second-to-thirty-second generalization, short-tail weighting, and coarse caption specificity remain plausible explanations for the user's degraded 2k/10k text-only examples. Finite/decreasing loss and larger adapter norms do not distinguish them or establish improved music. Existing CPU parity rules out the tested algebra/merge mistakes; it does not guarantee correct real audio data, MPS behavior, or perceptual quality.

Semantic-conditioned evaluation of a text-only-trained NAR adapter remains a defined transfer experiment. It is not semantic/composer fine-tuning, and its train/inference conditioning differs. That limitation does not automatically invalidate already-generated base-versus-adapter listening pairs.

## Minimal remaining checks

While compute remains paused: finish cache validation and file tests; freeze prospective wrapper/protocol receipts; add a mocked semantic orchestration regression; keep semantic reuse evidence separate from failed text-only validation. Do not replace missing historical evidence with a new receipt bearing an old timestamp or recipe.

After explicit compute resumption: validate a small fresh source→prepared audio→latent→reconstructed audio sample, including a tail and a vocal-containing source; verify restored semantic production on one fixed base/adapter pair with identical semantic tokens and acoustic noise; compare retained early checkpoints before proposing another training budget. Inspect ten-second versus thirty-second behavior only if it resolves the observed failure.

For Ravi: preserve the requested semantic YuE candidates with their original provenance and qualified experimental label. The combined ZIP remains on hold until its defective ACE examples are replaced by a verified, listened-to set and the package manifest matches the actual delivered files. No package should be described as complete merely because audio files, hashes, or numerical tests pass.

## Narrow fixes completed after the review

The parent authorized two implementation fixes while keeping compute paused. `ravi/local/yue_backend.py:24` now provides `validate_training_cache(spec)`: it requires a versioned completion record, matching recipe/source key, a hashed dataset manifest, an exact nonempty set of unique local `.npy` files, matching item counts, and every array's recorded SHA. It rejects symlink/escaping paths and malformed caption/frame metadata. All hashes are verified before items reach model allocation. Encoding writes the new `yue-acoustic-cache-v2` contract and dataset hash; training calls validation before constructing the model. This checks provenance, not the numerical contents or audio quality of the removed historical arrays.

`yue_backend.py:152` now calls the parent's shared pause guard before reading backend configuration or importing the model runtime. This blocks direct YuE diagnostic setup while paused. The parent is separately handling other worker/queue entry points.

`ravi/tests/test_yue_cache.py` passed **28 pure-file tests** under the normal `.venv`, without Torch/model imports or model execution. Compilation also passed. Old receipts and reclaimed caches were not modified. Legacy unversioned caches now fail closed; only a future authorized fresh encode can produce the new completion record. The parent owns recipe-version integration so this cache change does not silently reuse a legacy cache key.
