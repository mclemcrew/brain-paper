# First-time composer and accessibility audit

Date: November 3, 2026. Scope: local desktop Studio, Python service, metadata preparation, training handoff, audition and export. Three independent GPT-6.1 Sol reviewers examined the composer experience, accessibility, and music-technology implementation. Their findings were checked against source and incorporated where testable in this pass. No cloud processing or model download was used.

## Verdict

The app can organize, audition, describe, train, generate, and export locally, but it was asking a first-time composer to infer the workflow. The largest gaps were recoverability, missing training prerequisites, and unexplained transitions. These are now substantially improved. The app remains an experimental pilot: independent installation, useful personalization, and physical 8 GB operation have not been established by this audit.

The restrained interface passes the product anti-pattern review: ordinary controls, readable typography, and a recording/editor pairing. The more consequential failure was that clean presentation concealed prerequisites. Added guidance is attached to actual actions and can be collapsed.

### Technical assessment

Provisional engineering scores, not certification or user-study results:

| Dimension | Score / 4 | Evidence and limit |
|---|---:|---|
| Accessibility | 3 | Focus/status/shortcuts improved; key contrast pairs calculated; VoiceOver remains untested |
| Performance | 2 | 100 real files imported successfully; text encoding and cache invalidation need experiments |
| Responsive layout | 3 | Existing breakpoints retained, 200% browser zoom inspected; full 320 CSS-pixel/400% matrix pending |
| Theming | 3 | Shared light-theme tokens; no dark mode is claimed |
| Product anti-patterns | 3 | Familiar controls; setup and comparison still require too much knowledge |
| Total | 14 / 20 | Useful engineering progress, not a release-readiness score |

## Findings incorporated

| Severity | Finding and consequence | Change |
|---|---|---|
| P1 | A bad file stopped a corpus import without identifying remaining files | Sequential batch recovery, added/duplicate/failed counts, per-file errors, stop after current file; destination captured once |
| P1 | Concurrent notes save could release the import busy lock | Guarded concurrent actions; disabled collection edits during import; navigation remains locked |
| P1 | Training exposed one late error at a time | Shared backend readiness validates descriptions, approvals, split families, section ranges, and usable source-crop counts; UI links blockers to recordings |
| P1 | Generation version silently affected training continuation | Independent generation and training selections; test-version action explicitly selects its checkpoint |
| P1 | Window-level letter shortcuts could interfere with speech input | Shortcuts are opt-in, with visible controls as the default |
| P1 | Navigation and changing content lacked sufficient assistive feedback | Focus moves to page title, skip link added, named progress/audio controls, save/playback feedback, section-delete/merge focus recovery |
| P2 | Progress messages from preparation and analysis appeared only at stage end | Parse bounded complete worker announcements during execution; stage-based progress retained |
| P2 | Fresh launch required finding a sidebar disclosure | Direct collection creation in the welcome screen; a collapsible workflow uses real import/review/training actions |
| P2 | Users had no reason to write descriptions | Musical example connects description wording to later generation; sections explained as optional; collection notes distinguished from training captions |
| P2 | Corpus search ignored the metadata being edited | Search matches saved description, section labels/descriptions, family, title, and tempo; unaccepted suggestions excluded |
| P2 | A 20-update test could look like proof of useful training | Preparation vs training time explained, completion shown, quality caveat visible; no extrapolated guarantee |
| P2 | Export and Keep were easy to confuse | DAW handoff guidance explains saved WAV/MIDI, placement, lack of bar alignment, and reversible Keep |
| P2 | Empty descriptions could reach approval and fail late | Empty-description warning prevents approval until text or described sections exist |

Positive behavior preserved: original audio remains immutable, suggestions never auto-approve themselves, descriptions are versioned, validation families stay out of training, local workers deny network access, and each generation creates a separate asset.

## Verification

- Backend: 30 tests passed (`test_local_readiness.py` and `test_local_studio.py`), including readiness endpoint/submission parity, invalid/empty crops, family leakage, and incomplete worker announcements.
- Frontend: Svelte check passed with zero errors/warnings; production build passed. Three Node tests cover a 100-file batch containing a failure and duplicate, stopping between files, and saved-metadata search.
- Real corpus: first 100 sorted MP3 files from the local Ravi dataset imported into an isolated store in **12.90 seconds** on the 48 GB M4 Pro. 100 imported, 0 failures, 0 duplicates. This invokes the real Store import/decode path, not a 100-file browser upload. No descriptions were approved and no model was trained. Report: `.local-studio/onboarding-audit-20261103/import-report.json`.
- Fresh browser store: created a collection from the welcome form. The OS file picker did not reliably complete selection through computer automation; the selected audio was subsequently imported through the authenticated loopback API. Excerpt playback, recording navigation, draft-save feedback, saved-description search, actionable training blockers, and title focus were checked in the browser.
- Native delivery: rebuilt the Python sidecar and Mac application, refreshed the final interface bundle, and launched the packaged app successfully with the new guidance and named controls. Existing collections were retained.
- Zoom: inspected the recording workspace at 200%, then restored 100%. This does not substitute for the full reflow/assistive-technology matrix.
- Token contrast, calculated from OKLCH converted to linear sRGB: main text 19.13:1; muted text 7.30:1 on paper and 6.89:1 on secondary paper; selected text 12.28:1; warning 8.59:1; error 5.33:1; focus ring 5.56:1; control border 3.05:1. These checks cover named pairs, not every browser/native-control state. Raw results: `.build/onboarding-contrast.json`.

## Outstanding work before independent distribution

1. **P1: Installability.** Provide a signed/notarized build and test on a clean Mac. Source bootstrap still requires developer tooling. Model licenses and gated downloads remain real friction; the native shell also restricts external navigation, so model pages currently require opening their displayed URL in a browser. Do not imply onboarding is complete until a composer can install without assistance.
2. **P1: Musical usefulness.** Run multiple matched original/personal prompts and seeds, ideally blinded and loudness-matched, with held-out references and composer judgments. A completed training job is not evidence of useful control, retention, or improvement. No new quality evaluation occurred here.
3. **P1: Physical 8 GB machine.** Measure memory pressure, swap, preparation, cancellation, and useful-length training on actual hardware. The 48 GB development Mac is not a substitute.
4. **P2: Training efficiency.** Benchmark bounded T5 prompt caching against the existing `--no-t5-cache` setting. Separate immutable audio/codec caches from caption/training compatibility keys so small wording edits do not needlessly re-encode audio. Measure both time and memory before changing defaults.
5. **P2: Cache recovery.** Ready sentinels currently do not verify every cached latent. Validate a manifest and provide a repair path for missing/corrupt files. Readiness also cannot guarantee audible material; silent clips are removed during preparation and may leave no trainable clips.
6. **P2: Python workflow.** The supported Python entry point launches the local app server. A documented, stable command/client interface for import, metadata query/edit, job monitoring, and export is still missing. Internal Store/Jobs calls are not a substitute for a composer-facing CLI.
7. **P2: Accessible user testing.** Complete VoiceOver + keyboard-only import/review/sections/export, 400%/320 CSS-pixel reflow, and native download-dialog testing. Test failure recovery and stop/restart with 100 recordings. Automated reviewers cannot establish accessibility conformance.

## Next fresh-session acceptance exercise

Use a separate empty store, not a reset of existing work. Give a composer 100 recordings and the app, then observe without explaining the interface. Start with three contrasting pieces, make descriptions and optional sections, reserve comparison pieces, install Small explicitly, run the timing test, make original/personal takes with identical settings, and export a WAV into their DAW. Then add the remaining files and repeat preparation. Record assistance requests, terminology misunderstandings, caption/prompt comprehension, first usable export time, recovery from one bad file, and musical preference. Stop to fix blockers rather than teaching around them.

A successful rehearsal requires the person to explain why descriptions matter, locate their saved audio, recover an unfinished draft, and choose a version through listening. Speed alone is not the acceptance criterion.

## Accessibility references

[W3C status messages](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html) informed save/job announcements. [W3C character-key shortcuts](https://www.w3.org/WAI/WCAG22/Understanding/character-key-shortcuts.html) informed the opt-in shortcut control. [W3C target size](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html) distinguishes the 24 CSS-pixel AA minimum and spacing exceptions from the stronger 44-pixel usability target.

Follow-up: the [full local walkthrough](FULL_WALKTHROUGH_20261103.md) exercised calibration, continuation, generation, editing, MIDI, and exports on a fresh three-piece collection. It also verified native import and fixed the guide-to-editor handoff.
