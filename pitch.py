"""Estimate voiced pitch frames with the process-local CREPE tiny model."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import torch
import torchcrepe

from phrases import Phrase, PhraseSettings, find_phrases
from voice_audio import MODEL_SAMPLE_RATE, PreparedVoice

HOP = MODEL_SAMPLE_RATE // 100  # One estimate every 10 ms
MIN_PERIODICITY = 0.21
DEFAULT_SETTINGS = PhraseSettings()


@dataclass(frozen=True)
class PitchFrame:
    time_seconds: float  # Relative to the start of the selected recording
    frequency_hz: float
    periodicity: float


@cache
def load_pitch_model() -> None:
    torchcrepe.load.model("cpu", "tiny")


@torch.inference_mode()
def analyze_phrase(
    voice: PreparedVoice, phrase: Phrase, *, settings: PhraseSettings = DEFAULT_SETTINGS
) -> list[PitchFrame]:
    start = round(phrase.start_seconds * MODEL_SAMPLE_RATE)
    end = round(phrase.end_seconds * MODEL_SAMPLE_RATE)
    samples = torch.tensor(voice.model_audio[start:end])
    if not samples.numel():
        return []

    # Match the model's centered, zero-padded analysis windows before it normalizes them.
    width = torchcrepe.WINDOW_SIZE
    padded = torch.nn.functional.pad(samples, (width // 2, width // 2))
    frames = padded.unfold(0, width, HOP)
    power = frames.square().mean(dim=1)
    audible = power > 10 ** (settings.silence_dbfs / 10)
    if not audible.any():
        return []

    load_pitch_model()
    hz, periodicity = torchcrepe.predict(
        samples.unsqueeze(0),
        MODEL_SAMPLE_RATE,
        hop_length=HOP,
        model="tiny",
        device="cpu",
        decoder=torchcrepe.decode.argmax,
        return_periodicity=True,
        batch_size=256,
    )
    centers = torch.arange(len(power)) * HOP
    keep = audible & (periodicity[0] >= MIN_PERIODICITY) & (centers < samples.numel())
    return [
        PitchFrame(
            (start + int(center)) / MODEL_SAMPLE_RATE, float(frequency), float(score)
        )
        for center, frequency, score in zip(
            centers[keep], hz[0, keep], periodicity[0, keep], strict=True
        )
    ]


def analyze_last_phrase(
    voices: Sequence[PreparedVoice], *, settings: PhraseSettings = DEFAULT_SETTINGS
) -> list[PitchFrame]:
    """Select the last sounding phrase of the last recording, in receipt order."""
    if not voices:
        raise ValueError("Для анализа требуется хотя бы одно голосовое.")
    voice = voices[-1]
    phrase = find_phrases(voice, recording_number=len(voices), settings=settings)[-1]
    return analyze_phrase(voice, phrase, settings=settings)
