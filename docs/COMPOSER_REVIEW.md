# First composer review — five Ravi pieces

The native app is ready with **Start here · five Ravi pieces**. Its local Stable Audio 3 Small and CLAP models are installed; no download is needed. The earlier empty Composer pilot collection remains intact. This review collection has independent audio copies and metadata. Model weights are reused locally through hard links.

## Review one piece at a time

1. Listen before opening the machine draft, so it does not steer your first impression.
2. Write what is actually audible: instruments, texture, rhythmic feel, energy, and changes. Add your own musical vocabulary where useful. Avoid descriptions of events absent from the recording.
3. Compare the machine draft. Keep useful wording, correct wrong claims, and note what it missed. Using a draft is optional.
4. If the piece changes materially, start a section map. Split at the playhead, adjust start/end times, and give each section a description of what happens there. Whole-piece wording is not added to section captions automatically.
5. Save the draft while still working; choose **Save and approve metadata** when satisfied. Approval is your judgment, not a model confidence score.

| Piece | What to check | Dataset role |
|---|---|---|
| Gentle Touch | Existing caption says soft acoustic guitar; machine draft says bass guitar. Which fits what you hear? | Training |
| Beat Onslaught | Does “sparse solo” describe the layers and rhythm accurately? | Training |
| Moonlight on snow | Existing caption mentions bell, piano, and a wind instrument; machine suggests organ. Identify the audible instruments. | Training |
| Always In Love | Existing caption reports a calm opening, energetic guitar, and a drum passage. Locate those changes or correct the description. | Training |
| Quiet Explosions | Check the reported percussion/chimes, buildup, and cadence. This piece stays out of training. | Validation |

These prompts come from existing metadata and machine suggestions, not a new listening assessment. They are questions to resolve, not ground truth. There are roughly 3.3 minutes of source audio across the five pieces; annotation will take longer.

## What happens after review

Once the four training pieces are approved, run a short calibration and inspect it before extending training. Use the held-out piece's reviewed description as one comparison prompt, plus a new direction written in your own words. Keep prompt, duration, and seed identical between base and personalized generations; compare at matched listening levels.

Judge prompt fit, musical usefulness, artifacts, and whether the adapter offers something worth keeping. A four-piece corpus is only a workflow pilot, not evidence of broad composer-style learning. Do not treat reduced training loss as proof of better music.

No new training has been started for this collection. Captions and section boundaries require the composer's review first. Test reports from earlier runs are not evaluations of these reviewed annotations.

Native collection ID: `284804caa550439393c6080ba970bd37`.
Preparation receipt: `.local-studio/composer-review-ready.json`.
Re-running `scripts/prepare_composer_review.py` preserves the already-created collection, including subsequent edits.

## Faster review controls (2026-10-26)

- The waveform/player stays visible as you edit. Play/pause, five-second seek, and **Split at [playhead]** are available as buttons.
- Outside text fields and other native controls, **Space** toggles playback, **Left/Right** seek five seconds, **S** splits the section containing the playhead, and **N** selects the next recording when edits are saved.
- **Undo edit / Redo edit** recover changes within the current editing session, up to 100 edit states. Outside form controls, Cmd/Ctrl-Z and Shift-Cmd/Ctrl-Z do the same; text controls retain their native editing shortcuts. Saving/discarding starts a new editor history; prior saved metadata revisions remain available below.
- Splitting, merging, changing boundaries, or adopting a suggested map marks descriptions for reconsideration. Check **Description fits this section** after listening. Approval is blocked while those checks remain outstanding.
- Inline notices identify overlaps, invalid times, missing captions, and omitted gaps.
- In **Personalize → What the model will learn from**, inspect saved source crops and exact captions. The preview and preparation use the same frame-based crop planner. Training, held-out, and excluded recordings are clearly labeled, and subsecond tails/gaps are accounted for. Preparation still resamples/normalizes audio and can omit silent clips.

Review only **Gentle Touch** first. The untouched five-piece fixture currently previews 12 training crops; these are provisional because the metadata is not approved and you may change its section map.
