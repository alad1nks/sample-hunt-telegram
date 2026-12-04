"""Find phrase boundaries on the original timeline of a prepared voice."""

import math
from dataclasses import dataclass

import numpy as np

from voice_audio import MIX_SAMPLE_RATE, PreparedVoice

WINDOW_SAMPLES = MIX_SAMPLE_RATE // 50  # 20 ms


@dataclass(frozen=True)
class PhraseSettings:
    silence_dbfs: float = -40.0
    min_pause_seconds: float = 0.30

    def __post_init__(self) -> None:
        if not math.isfinite(self.silence_dbfs) or self.silence_dbfs > 0:
            raise ValueError("silence_dbfs must be finite and at most zero")
        if not math.isfinite(self.min_pause_seconds) or self.min_pause_seconds <= 0:
            raise ValueError("min_pause_seconds must be finite and positive")


@dataclass(frozen=True)
class Phrase:
    """Start inclusive and end exclusive, in seconds from the recording start."""

    start_seconds: float
    end_seconds: float


class SilentVoiceError(ValueError):
    def __init__(self, recording_number: int):
        self.recording_number = recording_number
        super().__init__(f"В голосовом №{recording_number} не найдено звучащих фраз.")


def find_phrases(
    voice: PreparedVoice, *, recording_number: int, settings: PhraseSettings = PhraseSettings()
) -> list[Phrase]:
    """Trim edge silence and split at quiet gaps at least min_pause_seconds long."""
    pcm = voice.mix_pcm
    # Compare mean-square energy directly in int16 units (0 dBFS = 32768).
    power_threshold = 32768.0**2 * 10 ** (settings.silence_dbfs / 10)
    pause_samples = math.ceil(settings.min_pause_seconds * MIX_SAMPLE_RATE)
    phrases = []
    phrase_start = None
    last_sound_end = 0

    for start in range(0, len(pcm), WINDOW_SAMPLES):
        window = pcm[start : start + WINDOW_SAMPLES]
        power = np.square(window, dtype=np.float64).mean()
        if power <= power_threshold:
            continue
        if phrase_start is None:
            phrase_start = start
        elif start - last_sound_end >= pause_samples:
            phrases.append(Phrase(phrase_start / MIX_SAMPLE_RATE, last_sound_end / MIX_SAMPLE_RATE))
            phrase_start = start
        last_sound_end = start + len(window)

    if phrase_start is None:
        raise SilentVoiceError(recording_number)
    phrases.append(Phrase(phrase_start / MIX_SAMPLE_RATE, last_sound_end / MIX_SAMPLE_RATE))
    return phrases
