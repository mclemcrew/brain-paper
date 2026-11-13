"""Caption metadata regressions using the frozen paper-study descriptions."""
import pytest

from ravi.local.vocal_conditioning import lyrics_for_caption


# The twelve vocal-bearing human captions from the frozen 100-recording
# training manifest. These assert caption handling, not independently verified
# audio content or transcript accuracy.
TRAINING_CAPTIONS = [
    "A smooth, melodic audio featuring vocals expressing love with a flowing, effortless delivery, Pop",
    "An electronic guitar solo that has vocals and a nice bass in the audio, Rock",
    "A vibrant sound that contains vocals and feautres the sitar, Indian Classical Fusion",
    "A warm, climatic audio that contains hidden vocals, Classical",
    "A groovy audio that contains vocals and has a fun keyboard feature, Funk",
    "An audio that contained vocals and had a strong bass, Popular",
    "A beautiful audio that contains vocals, has a feeling of a wave forming, and has hints of classical music in it, Contemporary Classical",
    "An audio that contains vocals and has a strong bass guitar, Rock",
    "A spooky audio that contains vocals, Ethereal Wave",
    "An audio featuring an electric guitar, with the intro repeating twice and the verse appearing twice, separated by each other's sections and there are vocals added, too, Rock",
    'An audio with a fast, choppy electronic beat as the bass, featuring an unclear male vocal saying "What\'s up" and electronic sounds throughout, Electropop',
    'A vibrant audio combining an electronic bass and energetic vocals chanting "move, move, move," with contrasting live guitar and percussion, blending electronic and organic sounds for a dynamic, uplifting feel, Organic House',
]

DEVELOPMENT_CAPTIONS = [
    "A soft audio featuring chimes and soothing vocals, creating a calming yet uplifting atmosphere, Ambient",
    "A laid-back audio featuring soulful vocals accompanied by an electric guitar providing a steady bassline, Indie Rock",
]


@pytest.mark.parametrize("caption", TRAINING_CAPTIONS + DEVELOPMENT_CAPTIONS)
def test_actual_study_vocal_descriptions_mean_unknown_transcript(caption):
    assert lyrics_for_caption(caption) == ""
    assert lyrics_for_caption("rvkr, " + caption) == ""


@pytest.mark.parametrize("caption", [
    "A singer over acoustic guitar", "A vocalist over piano", "A melody sung softly", "A woman singing",
    "Fast rap over bass", "A rapper with drums", "Rhythmic rapping",
    "A crowd chant", "Layered chanting", "Expressive lyrics over piano",
    "A quiet human voice", "SOFT VOCALS", "Piano with no drums but clear singing",
    "No vocals in the intro, then singing begins", "Without singing, but a spoken voice remains",
    "No lyrics, with chanting", "Not only vocals, but drums as well",
])
def test_explicit_presence_does_not_invent_words(caption):
    assert lyrics_for_caption(caption) == ""


@pytest.mark.parametrize("caption", [
    "", "Quiet piano and strings", "A trap beat", "A rhapsody for violin",
    "A track without vocals", "No singing", "Without a human voice",
    "No audible female vocals", "No vocals or singing", "Without vocals, singing, or lyrics",
    "An instrumental with neither singing nor rap", "No voice, only piano",
    "Vocals are absent", "Singing omitted", "Vocal-free piano", "Non-vocal electronic music",
    "A singing bowl with a soft drone", "No singer, but warm piano and strings",
    "A song lacking lyrics", "An absence of vocals", "Not vocal music",
    "A high-energy, upbeat audio that's fast-paced, featuring dynamic electronic sounds, Electronic",
])
def test_instrumental_default_and_common_negatives_are_preserved(caption):
    assert lyrics_for_caption(caption) == "[Instrumental]"


def test_partial_quoted_words_are_never_used_as_a_transcript():
    caption = 'A vocalist chanting "move, move, move" over drums'
    # The caption establishes vocal presence; the quoted fragment remains
    # descriptive metadata rather than becoming a fabricated full transcript.
    assert lyrics_for_caption(caption) == ""


def test_missing_caption_is_not_silently_treated_as_audio_evidence():
    with pytest.raises(TypeError):
        lyrics_for_caption(None)
