# Composer onboarding: one task at a time

The initial checklist duplicated the workspace and asked newcomers to read about five unfamiliar tasks before doing one. The revised flow uses real collection operations in five stages: Recordings, Descriptions, Comparison, Training, Listen & export. The stage count reflects workflow dependencies, not a claimed psychological optimum.

## Evidence and design decisions

- **Reduce unnecessary search.** Sweller (1988), *Cognitive Load During Problem Solving: Effects on Learning*, examines how problem-solving demands can compete with learning. Our application is an inference: composers should not need to discover the order of unfamiliar ML operations. Keep the next action visible and explain terms at the point of use. This paper did not test music software or onboarding steppers. [Paper](https://andymatuschak.org/files/papers/Sweller%20-%201988%20-%20Cognitive%20load%20during%20problem%20solving.pdf).
- **Externalize progress.** Cowan (2010), *The Magical Mystery Four*, reviews working-memory limitations and task-dependent performance. We display current stage and completion counts rather than asking people to remember what remains. The capacity estimates are not a rule limiting interfaces to four controls. [Publication](https://pubmed.ncbi.nlm.nih.gov/20445769/).
- **Disclose complexity when useful.** Nielsen's progressive-disclosure guidance separates common tasks from specialized options. We defer sections, editing shortcuts, detailed memory information, training previews, and longer-run settings. This is practitioner guidance, not a controlled test of this app. [Article](https://www.nngroup.com/articles/progressive-disclosure/).
- **Keep human control and truthful expectations.** Amershi et al. (CHI 2019), *Guidelines for Human-AI Interaction*, evaluated guidelines with 49 practitioners across 20 products. Suggestions remain drafts, approval remains explicit, and short training is described as a timing/feasibility check rather than proof of musical quality. [Paper and study summary](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/).

## Implemented behavior

New collections start in the guide. Naming is optional and defaults to “My recordings.” Existing populated collections are not forced into it. Leaving the guide exposes the regular workspace; Guided setup reopens it. Progress and dismissal are saved in project JSON, independent of the native app's changing localhost port. Actual collection state determines completion; changed prerequisites are checked again on reopening.

Only the active stage's workspace is shown. Step navigation has an accessible current-step marker, keyboard-operable buttons, and focused headings on transitions. Unsaved descriptions prevent navigation. Import does not approve descriptions. Excluded recordings do not block review progress. A checkpoint from another model does not complete training. MIDI alone does not complete the audio-generation stage. Finish is an explicit exit after an audio take exists; it does not claim that export or DAW import occurred.

Description review offers Approve & next recording. Existing section maps remain visible; new section maps are optional. The comparison stage uses the existing family-aware split. The training stage retains server readiness checks and model/license setup. No model is downloaded, license accepted, or training job started automatically.

## Verification and limits

Seven frontend state/import/search tests and twenty backend onboarding/readiness tests pass. Svelte checking reports no errors or warnings. Browser walkthrough covered real local audio import, draft saving, unsaved-change navigation guards, approval-and-next, comparison selection, training prerequisites, and reload/resume. Test approvals are engineering fixtures in `.local-studio/stepper-preview-20261103`; they are not human evaluations of the captions. No new training or musical-quality evaluation was performed for this UI change.

Next composer evaluation: observe a newcomer import three recordings, correct one description, explain why a comparison piece is withheld, run a short test, compare two takes, and export one. Record assistance required, wrong turns, time to first audition, and whether the person understands what approval changes. Success and enjoyment remain hypotheses until composers try the flow. The 100-song recording demo remains pending; recording was paused for this redesign.
