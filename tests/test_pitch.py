import numpy as np
import pytest

from phrases import Phrase
from pitch import MIN_PERIODICITY, analyze_last_phrase, analyze_phrase
from voice_audio import MODEL_SAMPLE_RATE, PreparedVoice


def voice_from_signal(signal):
    mono = signal.astype(np.float32)
    pcm = np.repeat((mono * 32767).astype(np.int16), 3)[:, None]
    return PreparedVoice(pcm, mono)


def tone(hz):
    time = np.arange(MODEL_SAMPLE_RATE // 2) / MODEL_SAMPLE_RATE
    return 0.5 * np.sin(2 * np.pi * hz * time)


def test_analyzes_last_phrase_of_last_recording_with_real_tiny_weights():
    pause = np.zeros(MODEL_SAMPLE_RATE // 2)
    last = voice_from_signal(np.concatenate([tone(440), pause, tone(220), tone(330)]))
    frames = analyze_last_phrase([voice_from_signal(tone(110)), last])

    assert frames
    assert all(
        1.0 <= f.time_seconds < 2.0 and f.periodicity >= MIN_PERIODICITY for f in frames
    )
    for center, expected in [(1.25, 220), (1.75, 330)]:
        middle = [f.frequency_hz for f in frames if abs(f.time_seconds - center) < 0.05]
        assert middle
        assert np.all(np.abs(12 * np.log2(np.array(middle) / expected)) <= 1)


@pytest.mark.parametrize("signal", [np.zeros(8000), tone(220) * 0.001])
def test_silent_and_quiet_phrases_return_no_pitch(signal):
    assert analyze_phrase(voice_from_signal(signal), Phrase(0, 0.5)) == []


def test_discards_aperiodic_noise_inside_phrase():
    noise = np.random.default_rng(42).uniform(-0.2, 0.2, MODEL_SAMPLE_RATE // 2)
    voice = voice_from_signal(np.concatenate([tone(220), noise, tone(220)]))
    frames = analyze_phrase(voice, Phrase(0, 1.5))
    assert any(frame.time_seconds < 0.4 for frame in frames)
    assert not any(0.65 <= frame.time_seconds <= 0.85 for frame in frames)
