# First run with no installed models — 2026-11-03

Status: pre-download checks passed; fresh download, training, and generation are pending license confirmation. This is an isolated application-data test on the existing Mac, not a fresh operating-system or unsigned-app installation test.

## Isolation

Local test URL: http://127.0.0.1:8797

Data root: `.local-studio/clean-install-20261103`

Started with zero projects, no model weights, no tagger, and no Hugging Face cache. The test process removes inherited token variables, sets a new HF_HOME/HF_HUB_CACHE, and disables implicit token use. Installed weights and existing native collections were not removed, linked, or copied into the test store. The existing packaged worker and MLX runtime are reused.

Evidence: `clean-start.json` and `pre-download-report.json` in that data root.

## Completed

- Opened the empty studio in Chrome and used Get started without entering a collection name. It created My recordings and showed only the import stage.
- Confirmed both music models and the description helper were unavailable.
- Attempted the actual file chooser with three local MP3 copies. Selection succeeded, but Open stayed disabled, including after changing the picker filter. This remains unresolved; it may be an automation/browser issue. Do not report file-picker import as passed.
- Separately imported the three MP3s through the loopback API. Import and decoding succeeded without models; descriptions were initially unapproved.
- Confirmed install without acceptance, training without a model, and generation without a model were rejected. No model files were implicitly downloaded.
- Applied explicitly labeled engineering caption fixtures and a comparison split to exercise the remaining setup flow. These approvals are not composer listening judgments.
- Reloaded saved progress, reached Training, and opened the missing-model setup screen through its real button.
- Confirmed the download button remains disabled before license review. No license checkbox has been accepted for this test.

Ten API checks passed. Svelte checking and frontend production build passed.

## Fixes made during this test

Guided model setup now shows only the selected model, its approximate download size, license links, and optional access-token help. The optional description helper is shown only when requested from the description stage. The guide title reflects the setup task without duplicate page headings. License references are clickable, including the bundled encoder's Gemma terms. Installed models cannot be redundantly downloaded from the same button. Successful model installation provides a direct Continue to training action. The regular Settings page retains all model/tool options.

## Remaining walkthrough

1. Confirm the model-license checkbox; download Small into the empty test store. Obtain gated-model access only if requested, without exposing tokens in logs.
2. Verify a partial/cancelled download can be retried and never appears ready prematurely.
3. Verify installed status and return to the same guided training step.
4. Run the 20-update local test; record preparation, training, memory, and total times separately.
5. Generate original and adapted takes with the same prompt and seed; audition and export a WAV. Validate the resulting file.
6. Restart and verify model availability, progress, and saved work without another download.
7. Retest the file-picker behavior manually/native-side before calling the full first-run experience validated.

The recorded 100-song demo is a separate pending deliverable. These three-song engineering checks do not establish 100-song training quality or physical 8 GB compatibility.
