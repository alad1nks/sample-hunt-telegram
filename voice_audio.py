"""Prepare the two time-aligned signals needed for a single voice message."""

import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MIX_SAMPLE_RATE = 48_000
MODEL_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class PreparedVoice:
    """Mix PCM is int16 [frame, channel] at 48 kHz; model audio is float32 mono at 16 kHz."""

    mix_pcm: NDArray[np.int16]
    model_audio: NDArray[np.float32]


class VoiceDecodeError(ValueError):
    def __init__(self, recording_number: int):
        self.recording_number = recording_number
        super().__init__(f"Не удалось декодировать голосовое №{recording_number}.")


def prepare_voice(path: Path, *, recording_number: int) -> PreparedVoice:
    """Decode one downloaded OGG/Opus. The caller supplies its 1-based position."""
    with tempfile.TemporaryDirectory() as directory:
        mix_path = Path(directory) / "mix.wav"
        # Map the same decoded stream to both outputs, preserving leading silence.
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror",
                "-f", "ogg", "-i", str(path.resolve()),
                "-map", "0:a:0", "-ar", str(MIX_SAMPLE_RATE),
                "-c:a", "pcm_s16le", str(mix_path),
                "-map", "0:a:0", "-ac", "1", "-ar", str(MODEL_SAMPLE_RATE),
                "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode or not result.stdout:
            raise VoiceDecodeError(recording_number)

        with wave.open(str(mix_path), "rb") as stream:
            frames = stream.readframes(stream.getnframes())
            mix_pcm = np.frombuffer(frames, dtype="<i2").reshape(-1, stream.getnchannels())

    return PreparedVoice(mix_pcm, np.frombuffer(result.stdout, dtype="<f4"))
