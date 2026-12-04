import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from arrangement import TrackEvent
from render import render_mp3
from sound_catalog import load_catalog
from voice_audio import MIX_SAMPLE_RATE, PreparedVoice


def decode(path):
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "pipe:1"]
    )
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def tone_level(signal, start, frequency):
    size = 2400
    i = round(start * MIX_SAMPLE_RATE)
    basis = np.exp(-2j * np.pi * frequency * np.arange(size) / MIX_SAMPLE_RATE)
    return abs(np.dot(signal[i : i + size, 0], basis)) / size


@pytest.mark.parametrize("speed", [0.8, 1.5])
def test_render_cuts_and_stretches_phrase_and_places_note(tmp_path, speed):
    catalog = load_catalog(Path(__file__).resolve().parents[1] / "assets/funny")
    time = np.arange(MIX_SAMPLE_RATE // 2) / MIX_SAMPLE_RATE
    signal = np.concatenate(
        [
            np.zeros_like(time),
            np.sin(2 * np.pi * 440 * time),
            np.sin(2 * np.pi * 880 * time),
        ]
    )
    voice = PreparedVoice(
        (signal * 32000).astype(np.int16)[:, None], np.empty(0, dtype=np.float32)
    )
    speech = TrackEvent(1, 0.5, 1.5, 0.1, speed=speed, gain=2)
    answer = TrackEvent(catalog.notes[0].path, 0, 0.4, speech.end_seconds + 0.2)
    output = render_mp3([speech, answer], [voice], catalog, tmp_path / "track.mp3")
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]
        )
    )
    (stream,) = info["streams"]
    assert stream["codec_name"] == "mp3"
    assert float(stream["duration"]) == pytest.approx(answer.end_seconds, abs=0.05)
    audio = decode(output)
    for offset, hz in [(0.23, 440), (0.73, 880)]:
        assert tone_level(audio, speech.start_seconds + offset / speed, hz) > 0.1
    assert np.max(np.abs(audio)) < 1
    assert (
        np.max(
            np.abs(
                audio[
                    round((speech.end_seconds + 0.05) * MIX_SAMPLE_RATE) : round(
                        (answer.start_seconds - 0.05) * MIX_SAMPLE_RATE
                    )
                ]
            )
        )
        < 0.01
    )
    assert tone_level(audio, answer.start_seconds + 0.05, 261.63) > 0.01


def test_render_ducks_only_backing_during_voice(tmp_path):
    catalog = load_catalog(Path(__file__).resolve().parents[1] / "assets/funny")
    voice = PreparedVoice(
        np.zeros((24000, 1), dtype=np.int16), np.empty(0, dtype=np.float32)
    )
    loop = TrackEvent(catalog.melody.path, 0, 0.4, 0)
    output = tmp_path / "track.mp3"
    plain = decode(render_mp3([loop], [], catalog, output))
    mixed = decode(
        render_mp3([loop, TrackEvent(1, 0, 0.2, 0)], [voice], catalog, output)
    )
    for start, expected in [(0.05, 0.35), (0.25, 1.0)]:
        assert tone_level(mixed, start, 261.63) / tone_level(
            plain, start, 261.63
        ) == pytest.approx(expected, abs=0.05)
