import numpy as np
import pytest

from phrases import Phrase, PhraseSettings, SilentVoiceError, find_phrases
from voice_audio import MIX_SAMPLE_RATE, MODEL_SAMPLE_RATE, PreparedVoice


def make_voice(*parts):
    """Build aligned mono buffers from (duration in milliseconds, PCM amplitude)."""
    pcm = np.concatenate([
        np.full(ms * MIX_SAMPLE_RATE // 1000, level, dtype=np.int16)
        for ms, level in parts
    ])
    return PreparedVoice(pcm[:, None], pcm[::3].astype(np.float32) / 32768)


def test_long_pause_splits_phrases_on_both_timelines():
    voice = make_voice((100, 0), (200, 4000), (300, 0), (160, 4000), (80, 0))
    phrases = find_phrases(voice, recording_number=1)
    assert phrases == [Phrase(0.10, 0.30), Phrase(0.60, 0.76)]
    for phrase in phrases:
        for signal, rate in ((voice.mix_pcm, MIX_SAMPLE_RATE), (voice.model_audio, MODEL_SAMPLE_RATE)):
            segment = signal[round(phrase.start_seconds * rate) : round(phrase.end_seconds * rate)]
            assert np.all(segment > 0)


@pytest.mark.parametrize("gap_ms", [0, 280])
def test_single_phrase_keeps_short_pauses_and_partial_last_window(gap_ms):
    voice = make_voice((100, 4000), (gap_ms, 0), (105, 4000))
    assert find_phrases(voice, recording_number=1) == [Phrase(0, (205 + gap_ms) / 1000)]


def test_settings_control_threshold_and_pause():
    voice = make_voice((100, 500), (100, 0), (100, 4000))
    assert find_phrases(voice, recording_number=1) == [Phrase(0, 0.30)]
    assert find_phrases(
        voice, recording_number=1, settings=PhraseSettings(min_pause_seconds=0.1)
    ) == [Phrase(0, 0.1), Phrase(0.2, 0.3)]
    assert find_phrases(
        voice, recording_number=1, settings=PhraseSettings(silence_dbfs=-30)
    ) == [Phrase(0.2, 0.3)]


def test_silent_voice_reports_recording_number():
    with pytest.raises(SilentVoiceError, match="№3") as error:
        find_phrases(make_voice((245, 0)), recording_number=3)
    assert error.value.recording_number == 3


def test_tail_starts_at_last_dip_and_short_phrase_is_its_own_tail():
    from phrases import Phrase, find_tail

    time = np.arange(round(0.8 * MIX_SAMPLE_RATE)) / MIX_SAMPLE_RATE
    level = np.where((time >= 0.5) & (time < 0.56), 0.02, 0.5)
    level[(time >= 0.2) & (time < 0.26)] = 0.001  # Too far from the end to count
    pcm = (level * np.sin(2 * np.pi * 300 * time) * 32767).astype(np.int16)[:, None]
    voice = PreparedVoice(pcm, np.empty(0, dtype=np.float32))
    tail = find_tail(voice, Phrase(0.0, 0.8))
    assert 0.49 <= tail.start_seconds <= 0.55
    assert tail.end_seconds == 0.8
    short = Phrase(0.1, 0.2)
    assert find_tail(voice, short) == short
    assert find_tail(voice, Phrase(0.4, 0.8)).start_seconds >= 0.4
