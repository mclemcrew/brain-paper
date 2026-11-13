# Metadata construction for a local composer studio

Research review and implementation proposal, 3 November 2026.

## Scope and review method

Question: How should a composer turn recordings into useful, editable training descriptions without a large annotation burden or a cloud dependency?

This is a focused narrative review, not an exhaustive systematic review. Searches covered structured music captions, metadata prediction, temporal captioning, human annotation, controllable generation, and human-AI music interfaces. Sources below are original papers, author project pages, or official dataset documentation. The starting paper's references supplied related work. Full text was inspected for the structured-caption paper, metadata-LLM method and setup, FUTGA, Song Describer platform, and selected temporal-grounding material. Other entries are explicitly limited to their abstracts or official summaries. No pooled effect estimate is appropriate across these different models, datasets, and tasks.

Search phrases included “music captioning FUTGA temporally fine grained,” “Rethinking music captioning music metadata LLMs,” “MusicCaps Song Describer human annotations,” “LP-MusicCaps,” “Mustango,” and “human AI interaction music composer.” This selection is useful for engineering decisions but is not a complete survey of MIR or composition research. Papers released in 2026 are treated as recent evidence, not established consensus.

## Evidence map

| Source and reading depth | Relevant evidence | Limit for this project |
| --- | --- | --- |
| [Wu et al., Structured Captions and Interpretable Evaluation, 2026](https://arxiv.org/html/2611.00685v1), full text | Compares structured caption coverage and temporal scope; proposes attribute-level evaluation. | Internal generator and data; 150k fine-tuning steps on 32 A100s. Does not establish gains for our adapters or small corpora. |
| [Bukey et al., Rethinking Music Captioning with Music Metadata LLMs, 2026](https://arxiv.org/html/2602.03023v1), method and setup | Separates audio-to-metadata prediction from metadata-to-prose conversion; supports filling missing metadata. | Uses about 25k hours of internal instrumental music. Faster captioner training is not evidence of faster composer fine-tuning. |
| [Wu et al., FUTGA, 2024](https://arxiv.org/html/2407.20445v1), full-text inspection | Uses synthetic temporal descriptions to learn segment-aware captioning and evaluates downstream uses. | Generated time boundaries and descriptions still need checking on our recordings. |
| [Kwon et al., MusTBench, 2026](https://arxiv.org/html/2605.29300v2), abstract and selected sections | Evaluates whether music-language answers correspond to the right time regions; reports weaknesses in existing models. | Benchmark success does not guarantee reliable phrase or formal-section boundaries for an individual composer. |
| [Doh et al., LP-MusicCaps, 2023](https://arxiv.org/abs/2307.16372), abstract and proceedings material | Expands tag datasets into synthetic captions at scale. | Caption fluency cannot independently verify the underlying tags. |
| [Google MusicCaps](https://huggingface.co/datasets/google/MusicCaps/blob/main/README.md), official dataset card | Pairs musician-written aspect lists and prose for 5,521 ten-second clips. | Short clips and English descriptions do not cover every compositional practice. |
| [Manco et al., Song Describer dataset, 2023](https://arxiv.org/abs/2311.10057), abstract | Human descriptions of 706 recordings; emphasizes cross-dataset evaluation. | A useful external check, not a substitute for evaluation on the composer's own corpus. |
| [Manco et al., Song Describer platform, 2022](https://archives.ismir.net/ismir2022/latebreaking/000044.pdf), full text | Audio-first annotation, concise descriptions, examples, and a separate evaluation task. Discusses vocabulary priming from hints. | A crowdsourcing platform differs from a personal fine-tuning application. |
| [Melechovsky et al., Mustango, 2024](https://aclanthology.org/2024.naacl-long.459.pdf), abstract | Combines richer descriptions with explicit musical conditioning for controllable generation. | Its architecture also changes. Adding BPM text to another model cannot promise equivalent control. |
| [Srivatsan et al., Retrieval Guided Music Captioning, 2024](https://ijcai.org/proceedings/2024/859), official abstract | Conditions a captioner on audio and retrieved caption information. | Retrieval is a candidate design, not verified accuracy or memory savings for our app. |
| [Amershi et al., Guidelines for Human-AI Interaction, 2019](https://www.microsoft.com/en-us/research/articles/guidelines-for-human-ai-interaction-eighteen-best-practices-for-human-centered-ai-design/), official summary | Supports correction, dismissal, contextual information, and explaining consequences. | General interaction guidance; does not validate our particular editor. |
| [Tchemeube et al., MMM-C evaluation, 2023](https://ijcai.org/proceedings/2023/640), official abstract | Studies a Cubase-integrated composition tool; positive usability accompanies controllability and predictability limitations. | DAW integration and a minimal interface alone do not establish usefulness. |

## Synthesis

### Store observations separately from their wording

The metadata-LLM work gives a direct architectural reason to separate predicted musical information from caption style. For our app, I recommend storing composer prose and structured observations side by side. A deterministic formatter can assemble approved information without another model download. This formatter is our engineering proposal, not a tested result from that paper.

Keep three distinct kinds of information: audible content, administrative information, and generation intent. A filename, composer identity, or wish for a future arrangement should not silently become an audio label. Mood remains a listener interpretation; an instrument suggestion is an acoustic claim. Both can be useful, but neither becomes objective ground truth merely because it occupies a field.

### Preserve time scope

Whole-piece descriptions and passage descriptions answer different questions. FUTGA motivates temporal descriptions; MusTBench cautions against assuming that a fluent answer is correctly localized. Our proposed policy is conservative: a passage uses its own description and details. Whole-piece facts enter it only when the composer explicitly says they apply throughout. Never copy the union of all instruments into every crop.

Changing a boundary should require rechecking the affected metadata. Merging sections with conflicting details should expose the conflict instead of choosing one value. A section label such as “development” belongs to the composer's interpretation and is not automatically a description of audible instrumentation.

### Structure is a hypothesis about conditioning, not a universal prompt format

The starting paper reports a tradeoff: temporal captions perform better on alignment while global captions perform better on FAD in its comparisons. Its aggregate relative improvement averages different metrics; it is not a percentage improvement in perceived musical quality. Formatting, detail coverage, and temporal scope should therefore be tested separately.

Our schema should remain independent of the generator. Each model needs a versioned serializer that respects its text conditioning and token limits. Begin with readable prose plus optional labeled details. Do not assume raw JSON is best for SA3, Stable Audio Open, or ACE-Step. Use the same formatting policy for training and corresponding generation prompts, while preserving the composer's original text.

### Review effort is a product outcome

Song Describer's authors discuss the tension between helpful examples and priming annotation vocabulary. For our interface, show the composer's own description first and make suggestions optional. A composer should be able to listen, write one useful sentence, and continue. Structured fields must not become a compulsory questionnaire.

The human-AI guidelines support accepting, editing, and dismissing individual suggestions, with a clear explanation of what approval does. The MMM-C study motivates testing control and predictability alongside ease of use. We should measure whether composers can correct a wrong suggestion, understand which audio it describes, and recover from edits. A faster click-through is not sufficient if it produces incorrect training labels.

## What the current code already does

Inspected `ravi/local/metadata.py`, `desktop/src/MetadataReview.svelte`, and `desktop/src/TrainingPreview.svelte`.

- Stores whole-piece prose, timed sections, review status, revision history, and a track-level metadata source.
- Keeps suggestions separate until applied; changing caption content invalidates approval.
- Requires descriptions for sections and excludes gaps from training.
- Uses a shared frame-based crop planner for excerpt previews and preparation.
- Displays exact saved excerpt captions and lets the composer audition their source audio.

The gap is not a missing excerpt preview. It is the lack of a consistent structured musical-details representation and field-level provenance connected to that existing preview. Current section normalization retains a fixed set of keys, so adding UI fields alone would lose the new data. Backend validation, history, exports, and training serialization must change together.

## Proposed construction pipeline

`audio + imported tags → observations/suggestions → composer review → approved metadata → versioned training text → crop manifest`

1. **Import:** retain raw tags and their origin. Never turn file tags into reviewed facts automatically.
2. **Analyze locally, optionally:** produce independent candidates for instruments, vocals, tempo, texture, and other supported attributes. Keep model/version and the analyzed time range. A similarity score stays a similarity score unless calibrated against labeled data.
3. **Review:** allow accepting, editing, rejecting, or leaving each candidate unknown. Preserve the submitted suggestion when the composer replaces it.
4. **Assemble:** use only eligible approved values and composer prose. Show conflicting claims for correction. Do not infer missing values simply to fill a form.
5. **Preview:** reuse the existing crop planner, showing the exact assembled text and audible time interval. Surface token-limit omissions rather than silently discarding important instructions.
6. **Freeze for training:** save schema version, formatter version, model identifier, metadata revision, source identity, crop bounds, and final conditioning text. Editing the collection later must not rewrite previous run records.

This pipeline is a proposed implementation contract. It has not been implemented by this review.

### Minimal data design

Keep `caption` for composer prose and add a versioned `musical_details` collection to tracks and sections. Suggested initial fields are instruments, vocal presence/style, tempo, mood, energy, texture, and playing techniques. Key and meter are optional advanced fields. Allow open vocabulary and “not applicable”; do not require tonal keys, regular meters, or conventional song forms.

Each observation needs a value, scope, origin, review state, and revision. Machine-origin observations additionally need analyzer/version, audio interval, and score type where available. Distinguish absent, unknown, and rejected. “No vocals” is an explicit observation; an empty vocals field means unknown. A separate suggestion record avoids turning an edited machine guess into an apparently original human annotation.

A compact example: a section at 0–12 seconds has prose “Sparse bowed strings with long pauses,” approved instruments “strings,” and an unreviewed tempo estimate. Its training text includes the prose and approved instrument information but omits the estimate. If a later section adds percussion, that detail stays local to the later section.

### Composer-facing controls

Keep “Description” visible. Put structured fields inside “Musical details (optional).” Use short help: “Add only what you can hear. Leave anything uncertain blank.” Place each suggestion beside its field with Accept, Edit, and Dismiss. Offer bulk editing only with an explicit scope and a preview of affected recordings. Do not automatically approve an entire collection after analysis.

For generation, inferred additions are creative proposals rather than recording metadata. Keep them separate and editable. A request to invent missing arrangement details must never retroactively label the training corpus.

## Evaluation before changing defaults

Proposed studies, not executed runs:

1. **Metadata correctness and burden:** sample contrasting recordings and passages, including sparse textures, transitions, vocals, free rhythm, and unusual instrumentation. Compare manual prose, editable structured fields, and optional suggestions. Measure unsupported assertions, omitted composer-relevant details, correction time, and unresolved disagreements. Use a second listener on a subset; preserve disagreement rather than forcing one interpretation.
2. **Formatting ablation:** compare prose and structured serialization containing the same facts. Hold audio, crop bounds, train/comparison families, model, steps, and seeds fixed. Otherwise added information would be confused with formatting benefit.
3. **Coverage and scope:** separately compare sparse versus richer verified details, then whole-piece versus passage-specific descriptions. Do not change both at once.
4. **Listening:** blind the original/adapted identities and randomize order. Rate requested attributes, audible defects, and usefulness to the composer separately. Include “unclear.” Cluster analyses by source piece; multiple seeds and crops are not independent compositions.
5. **Local cost:** measure analysis time, review time, training time, peak memory, download size, and offline behavior separately. Test actual 8 GB hardware before claiming support. No cited paper establishes that target for our stack.

Start with a small diverse subset before processing all 100 pieces. Agree on numeric criteria and an affordable run budget before launching training. The review does not authorize new model downloads or cloud jobs, and no experiment was run for it.

## Recommended implementation order

First add schema validation, provenance, revision/history preservation, and a deterministic formatter with backward-compatible handling of existing prose-only projects. Next connect optional editor fields to the existing excerpt preview. Verify save/reload, undo, suggestion rejection, section splits/merges, exports, and identical preview/training text. Then evaluate a local suggestion provider against manual entry. Automated audio judging and large captioning models can wait until they show a benefit worth their memory and review cost.

The immediate deliverable should be a better metadata construction path. Improvements in musical quality, training efficiency, and composer satisfaction remain hypotheses to measure.

## Implementation update, 3 November 2026

The first implementation now connects `musical_details` on tracks and sections to the editor, crop planner, preparation sidecars, and training cache snapshots. Optional fields cover instruments, vocals, mood, texture, playing techniques, and tempo. Existing prose-only projects remain valid. Confirmed details are appended in a stable labeled format; section metadata does not inherit whole-piece details. Unconfirmed and dismissed values are omitted. Content edits invalidate recording approval and preserve prior details in revision history.

The existing local CLAP helper now emits unverified structured candidates for instruments, mood, and texture, including model/revision, score type, and analyzed interval. Suggested sections carry their own candidates. This does not add free-form caption generation or establish improved semantic accuracy. Other fields remain composer-entered. Candidate ranking scores are not calibrated probabilities.

The editor supports accepting or dismissing individual suggestions and editing details while retaining original suggestion evidence. It uses the existing excerpt preview for the assembled training text. Section merges retain confirmed details in prose for re-review; split sections receive independent detail copies.

Validation: the metadata/readiness/studio suite passed 35 tests, followed by a sixth new metadata test covering save/reload and actual audio preparation (6 metadata tests total). Frontend type/accessibility diagnostics and production build passed. A real 30-second excerpt from the copied Ravi demo corpus produced three analyzed windows in about 2.30 seconds on this Mac, without downloading a model. Evidence is in `.local-studio/structured-caption-test/suggestions.json`; semantic quality has not been listener-verified. The new behavior has not been tested on 8 GB hardware or demonstrated to improve generated music. No training run was launched.

Remaining work includes model-specific token-limit checks, explicit whole-piece inheritance controls, richer captioner evaluation, and the controlled listening comparisons proposed above. These are not implemented by this first iteration.
