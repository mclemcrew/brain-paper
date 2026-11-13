# Your first collection in rAvI Studio

rAvI learns from recordings and their written descriptions, then makes short audio passages from a description you supply. A personal version may or may not improve on the original model. Start with a small, representative selection before spending time reviewing all 100 songs.

This is an experimental Apple Silicon macOS pilot (macOS 13.3 or newer). Physical 8 GB compatibility, useful training duration, and musical quality remain unverified. Windows, Linux, and DAW plug-ins are not implemented.

## Open the studio

If you have been given `rAvI Studio.app`, open it. The pilot app is locally signed; public release signing and notarization are still pending. Ask the pilot maintainer for the current build if you do not have one.

For a developer checkout, install Python 3.12, uv, Node/npm, and Git, then run these commands from the repository root:

```sh
python3 scripts/bootstrap_studio.py
.venv/bin/python -m ravi.local.server --root .local-studio
```

Open the local URL printed in Terminal and leave that process running. Bootstrap downloads dependencies; it does not install the music model. Building the native app additionally requires Rust and Xcode command-line tools; see [the developer guide](LOCAL_STUDIO.md). The native app and this browser session use separate storage, so collections created in one will not automatically appear in the other.

Create a collection on the welcome screen (or use New collection in the sidebar). In **Settings**, read the Stable Audio model terms, accept them if appropriate, and download **Stable Audio 3 Small** (about 2.8 GB). A gated download may require accepting the model's terms in your Hugging Face account and supplying an account access token. That token is used for the download only. Return to Settings if installation reports an access error.

After dependencies and models are installed, audio analysis, training, rendering, and transcription run locally. Downloading models requires internet access; your recordings are not uploaded.

## Choose and import recordings

In **Recordings**, use **Add audio** to select WAV, AIFF, FLAC, MP3, or OGG files. Begin with at least three distinct pieces; a manageable first group lets you learn the review process before importing the rest. There is no established minimum corpus size that guarantees useful personalization.

Originals are retained and never edited. Imports create local copies, and compressed audio can also require a decoded working WAV, so leave disk space beyond the original files' size. Exact duplicate files are detected; alternate mixes and takes still need your attention. Check the recording list after an import, especially if an error occurred.

Choose recordings that represent the musical behavior you want to explore. Decide whether a collection represents one ensemble, one period of your work, or a deliberately broad practice; 100 unrelated songs do not automatically make a better starting collection.

## Listen and write descriptions

Select a recording and audition it before approving its description. Descriptions connect the sound the model hears during training to the words you can use later when asking for music. A title such as “Sketch 17” gives little audible information. Collection notes are for you and do not become training descriptions.

For example, describe a recording as:

> Unaccompanied cello, slow sustained tones with audible bow noise, irregular pauses, low register, gradually increasing intensity.

Later, try directions using related audible terms, such as “Low cello tones with long pauses and a restrained intensity” or “A sustained cello passage that gradually becomes more forceful.” These are experiments in control, not promises that each instruction will be followed. Prefer descriptions you can verify by listening; avoid applying an instrument or mood to the whole piece when it appears only briefly.

Use **Save draft** while working and **Approve description** once the saved content fits the recording. Approval permits training; it is not a quality rating. Bulk append/approval can help with shared information, but review the selected recordings first. Changes mark metadata for review again.

The optional local description helper is available in Settings (about 165 MB). It ranks a limited vocabulary and proposes drafts; it can misidentify instruments and unconventional music. You can do the entire workflow manually. Suggestions do not automatically replace your saved descriptions or approve them.

### Sections are optional

If one description fits the whole recording, leave the section map empty. A map is useful when the audible material changes enough to need different descriptions: for example, solo piano followed by a dense ensemble.

Use **Start section map**, audition the recording, seek to a boundary, and split at the playhead. Adjust numeric times and give each section its own description. Check **Description fits this section** after changing boundaries. Section labels alone are not descriptions. When a map exists, section descriptions replace the whole-piece description for training, and gaps are omitted. Listen to the training excerpts to confirm the intended material remains included.

Machine section suggestions are coarse acoustic changes, not reliable formal analysis. They do not recognize recurring A/B sections. You can ignore them, edit them, or discard your unsaved changes.

## Keep comparison pieces separate

Under **Recording details and use**, check **Piece family**: all takes, edits, and mixes of the same composition should share a family. Filename guesses are only suggestions. This prevents one mix from teaching the model while another mix of the same piece is treated as an independent comparison.

In **Collection notes and tools**, **Set aside comparison pieces** reserves about one fifth of eligible families, with at least one held out. It requires at least three families. Inspect **Use for** afterward; you can also choose families manually. All alternates follow the family's assignment. Keep at least one training family and one comparison family. Exclude material you do not want in either group. Repeating the automatic action reassigns the split, so check it again after changing your corpus.

Comparison recordings are never used to train. Their role is to provide independent listening references; the app does not automatically score resemblance or decide which checkpoint is best.

## Check the training material, then run a short test

Open **Personal sound**. In **Model and training settings**, choose **8 GB · lighter workload** and **Stable Audio 3 Small** for the initial pilot. The workload name is a compatibility target, not proof that a physical 8 GB Mac can finish the task.

In **Listen before training**, inspect each recording's role, descriptions, and excerpts. Correct approval warnings, unintended gaps, and missing descriptions in Recordings. Training excerpts in the lighter workload are up to 15 seconds and do not cross section boundaries. Preview playback uses the source recording; preparation subsequently resamples, normalizes loudness, and rejects silence.

Use **Run a short test**. It runs 20 training steps to check the processing path on your actual collection and Mac. Completion establishes that this run executed; it does not demonstrate learned style, good sound, or a useful training budget. Initial preparation and encoding are cached, so the first run's elapsed time is not a reliable per-step estimate for later runs.

To train further, select the saved checkpoint under **Start from** and set **Target training steps** above its existing step count. For example, a target of 100 from step 20 means reaching step 100, not adding 100. The visible run summary shows the target and additional update count. The default 1000 is not a validated recommendation for your corpus. Continuing restores weights and the step count but restarts the optimizer. Changing approved descriptions or sections requires a new compatible run rather than continuing the old checkpoint.

**Start from** controls training continuation independently from the sound version selected in Compose. Check it before starting each run.

Only one processing job runs at a time. Jobs stop at 12 hours. **Stop** requests checkpoint saving, but only completed, valid checkpoints are recoverable; an in-progress write is not guaranteed. Do not interpret fast smoke-test timings as evidence of useful overnight training or strong musical results.

## Compare original and personal versions

Open **Compose**, write a passage description, choose a duration, and make a take with **Original model**. Then select your personal checkpoint and make another take with exactly the same description, duration, and **Variation seed**. Keep the personal-influence setting fixed when comparing personal checkpoints. The lighter workload renders at most 30 seconds.

Listen for the musical qualities that matter to you: whether the requested material appears, whether phrases develop coherently, whether artifacts interrupt the music, and whether the personal version is preferable to the original. Use several directions and seeds before deciding to train longer. Compare against your held-out recordings as independent references. The app's take players do not provide the loudness-matched blinded comparisons used in the developer acceptance test, so differences in level can influence preference.

Each take is saved separately. **Keep take** marks a selection; **Undo keep** reverses that choice. Export works from each take, including takes you have not kept. Open **Take details** for the sound version, variation seed, and duration. Keep notes on your listening judgments; the app does not choose the best version for you.

For a local edit, expand **Rework a recording**, choose a source, enter selection start/end in seconds, and provide a direction above. Only the selection is replaced; crossfades lie inside its boundaries. For the lighter workload, keep the selection at most 28 seconds. Audition the entire result, including the joins, before using it.

## Bring a result into your DAW

Use **Export WAV** on the desired take and choose a destination in the native app (or find the browser download). Import that WAV onto an audio track in your DAW. Generated passages are audio, not separated instrument stems or an editable score. Edit exports retain the source sample rate and channel count and contain the full edited recording. Position the imported recording at the same project origin to preserve its selection timing; trim or extract the passage in your DAW as needed. The studio uses seconds rather than bar/beat positions, so check alignment against your DAW tempo grid yourself.

For notes, select the desired audio under **Rework a recording**, expand **Create a MIDI draft**, and choose tempo, note range, and optional sixteenth-note quantization. MIDI note numbers 60 and 69 correspond to middle C and A440; DAWs differ in octave labels. **Find notes locally** transcribes the selected source audio, rather than composing symbolic music. It works best on a single instrument and can produce incorrect notes on mixtures. The piano roll is a preview; inspect pitches, timing, durations, and unwanted notes in your DAW after **Export MIDI**. Assign a software instrument there to hear it.

Neither exported MIDI nor a successful training run establishes musical usefulness. The next decision should come from listening to your own comparisons.
