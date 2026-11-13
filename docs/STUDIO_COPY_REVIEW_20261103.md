# Studio copy and setup links

Applied the avoid-ai-writing skill in edit mode to the composer interface: App, WorkflowGuide, MetadataReview, TrainingPreview, and the new CollectionPicker. The copy uses short instructions and keeps technical detail in the controls that need it. Existing user descriptions, generated captions, and third-party license text were not rewritten.

## Targeted edits

| Location | Before | After |
|---|---|---|
| App: model setup | License checkbox followed by links | Read in the browser, return to Studio to confirm, then download. Opening a link does not accept terms or start a download. |
| App: account help | “Hugging Face read token, if required” | Optional help explains sign-in, model access, a read-only access key, where to create it, and where to paste it. |
| App: helper setup | “Optional CLAP draft descriptions and coarse section suggestions” | “This optional tool suggests descriptions and section boundaries.” |
| App: training | “measures feasibility, not musical quality” | Explains that the short test measures run time and asks the composer to listen before training longer. |
| App: platform support | “first supported inference backend” | States that training and generation currently work on Apple Silicon Macs. |
| WorkflowGuide: import | “whole corpus” | “all your recordings” |
| WorkflowGuide: training | Timing instructions without a definition | “Training adapts a model to your recordings.” |
| MetadataReview: history | “retain their metadata snapshot” | “keep the descriptions they were trained with” |
| MetadataReview: sections | “Crops stop at boundaries; gaps are omitted” | “Training excerpts stop at section boundaries and skip gaps.” |
| TrainingPreview: roles | “Held out” | “Comparison” |

Second pass: reread the edited components, checked repeated instructions and jargon, and removed remaining decorative em dashes. The dash used to display a missing numeric value and code identifiers such as `snapshot` remain intentional. Musical examples and useful plain wording were left alone.

## Behavior checks

The native app now opens only the four named setup destinations in the system browser: the Stable Audio model page, the description-helper model page, Gemma terms, and Hugging Face token settings. Other external navigation stays blocked. A Rust test covers the approved links and rejection of unrelated hosts, HTTP, file URLs, and query-string variants.

Clicked the Stable Audio model link in the rebuilt native app and observed the matching page in Vivaldi. Studio stayed on Settings, and the acceptance checkbox remained unchecked. No agreement was accepted and no download started.

The collection control now wraps long names instead of clipping them in a native select. Its popover lists collections with recording counts and marks the current selection. Search appears above six collections. Unsaved edits continue to disable collection changes.

Svelte checking and the production frontend/native builds passed. This work does not complete the pending fresh model download or recorded training demo.
