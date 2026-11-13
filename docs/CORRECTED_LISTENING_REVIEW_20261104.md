# Corrected-run listening review — 4 November 2026

The six composer responses do not demonstrate that either corrected adapter improves on the original model. Neither corrected250 nor corrected1000 was singled out as preferred. Both were included in the piano/strings group described as all good. This is qualitative feedback from one listener, not a forced-choice experiment or a six-trial win rate.

| Group | Resolved response |
|---|---|
| Acoustic, seed42 | Previous1000 (C) is by far the clearest. No separate statement about its ending this time. |
| Acoustic, seed173 | Original (C) and previous1000 (D) seem good. Corrected1000 (A) is watery. Previous1000 (D) has ending artifacts. |
| Piano/strings, seed42 | All four are good; no stated preference. |
| Piano/strings, seed173 | Previous1000 (A) and original (D) are best. |
| Electronic, seed42 | Original (C) is the only usable sample. |
| Electronic, seed173 | Original (A) is probably best; everything else is “meh.” |

The previous adapter receives favorable judgments in this round. In the earlier round, the same underlying acoustic seed42 render was criticized for its ending; here it is called clearest. The previous piano/strings seed173 render was criticized for timing; here it shares the preference. These descriptions need not be mutually exclusive: clarity, timing, endings, and overall usefulness are different criteria, and the comparison set changed. Playback copies were loudness-matched separately for each comparison. Do not discard either response or claim a reliable general ranking from this small test.

The electronic seed42 judgment is consistent across rounds: original usable, adapted outputs not useful. The previous acoustic seed173 endpoint artifact was also reported in both rounds. The corrected run therefore has no demonstrated listening advantage despite technically successful training and restored reference exclusions. Conversely, this feedback does not prove the corpus is bad, diagnose undertraining or overtraining, or prove that broad adapter targets are preferable.

Recommended next diagnostic: keep the original as the reference and test whether lower adapter strength preserves its quality while adding a recognizable corpus trait. Before any further expensive training, define the musical trait adaptation should introduce and select reviewed excerpt-level captions that describe that trait. Evaluate usefulness, fidelity to the intended trait, and ending artifacts separately; a single “best” field cannot distinguish them. No new training was launched in response to these notes.

Raw feedback and complete label mappings are preserved under `.local-studio/corrected-training-20261104/listening/composer-feedback*.json`. Source: `/Users/mclemens/Downloads/ravi-corrected-100-listening-notes.json`, timestamp2026-11-04T18:13:48.160Z.
