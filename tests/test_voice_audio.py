import subprocess

import numpy as np
import pytest

from voice_audio import (
    MIX_SAMPLE_RATE,
    MODEL_SAMPLE_RATE,
    VoiceDecodeError,
    prepare_voice,
)


@pytest.mark.parametrize("channels", [1, 2])
def test_prepares_time_aligned_mix_and_model_audio(tmp_path, channels):
    # A quiet first quarter makes a shift in either output observable.
    time = np.arange(MIX_SAMPLE_RATE) / MIX_SAMPLE_RATE
    tone = np.where(time >= 0.25, 0.5 * np.sin(2 * np.pi * 440 * time), 0)
    signal = tone if channels == 1 else np.column_stack((tone, tone * 0.5))
    source = tmp_path / "voice message.ogg"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(MIX_SAMPLE_RATE),
            "-ac", str(channels), "-i", "pipe:0", "-c:a", "libopus", str(source),
        ],
        input=signal.astype("<f4").tobytes(),
        check=True,
    )

    voice = prepare_voice(source, recording_number=1)
    assert voice.mix_pcm.shape == (48_000, channels)
    assert voice.mix_pcm.dtype == np.int16
    assert voice.model_audio.shape == (16_000,)
    assert voice.model_audio.dtype == np.float32
    mix_onset = np.flatnonzero(np.abs(voice.mix_pcm[:, 0]) > 2000)[0] / MIX_SAMPLE_RATE
    model_onset = np.flatnonzero(np.abs(voice.model_audio) > 0.1)[0] / MODEL_SAMPLE_RATE
    assert mix_onset == pytest.approx(0.25, abs=0.002)
    assert model_onset == pytest.approx(mix_onset, abs=0.001)


def test_damaged_voice_reports_its_position(tmp_path):
    source = tmp_path / "damaged.ogg"
    source.write_bytes(b"broken Ogg/Opus data")

    with pytest.raises(VoiceDecodeError, match="№3") as error:
        prepare_voice(source, recording_number=3)
    assert error.value.recording_number == 3
