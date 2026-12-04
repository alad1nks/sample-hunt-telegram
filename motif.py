"""Turn the voiced contour of one phrase into a monophonic musical reply."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from pitch import HOP, PitchFrame
from sound_catalog import Note, SoundCatalog
from voice_audio import MODEL_SAMPLE_RATE

FRAME_SECONDS = HOP / MODEL_SAMPLE_RATE
MIN_STABLE_FRAMES = 3
MAX_SPAN_SEMITONES = 1.0


@dataclass(frozen=True)
class MotifNote:
    sample: Note
    start_seconds: float
    duration_seconds: float


@dataclass(frozen=True)
class VoiceRepeat:
    """Repeat the source phrase in rhythm when no stable pitch was found."""


def _stable_runs(times: np.ndarray, pitches: np.ndarray) -> Iterator[slice]:
    start = 0
    low = high = pitches[0]
    for i in range(1, len(times)):
        low = min(low, pitches[i])
        high = max(high, pitches[i])
        # A dropped CREPE frame interrupts the run. Allow timestamp rounding.
        if (
            times[i] - times[i - 1] > 1.5 * FRAME_SECONDS
            or high - low > MAX_SPAN_SEMITONES
        ):
            if i - start >= MIN_STABLE_FRAMES:
                yield slice(start, i)
            start = i
            low = high = pitches[i]
    if len(times) - start >= MIN_STABLE_FRAMES:
        yield slice(start, len(times))


def build_motif(
    frames: Sequence[PitchFrame], catalog: SoundCatalog
) -> tuple[MotifNote, ...] | VoiceRepeat:
    """Return note onsets relative to the first voiced frame, or request a vocal repeat."""
    if not frames:
        return VoiceRepeat()

    times = np.array([frame.time_seconds for frame in frames])
    frequencies = np.array([frame.frequency_hz for frame in frames])
    pitches = 69 + 12 * np.log2(frequencies / 440)
    available = np.array([sample.midi for sample in catalog.notes])
    # Move the whole phrase by whole semitones when its typical pitch falls outside the instrument.
    center = float(np.median(pitches))
    shift = 0
    if not available.min() <= center <= available.max():
        shift = round((available.min() + available.max()) / 2 - center)
    eighth = 30 / catalog.bpm
    slots: dict[int, MotifNote] = {}

    for run in _stable_runs(times, pitches):
        median_pitch = 69 + 12 * np.log2(np.median(frequencies[run]) / 440)
        sample = catalog.notes[int(np.argmin(np.abs(available - (median_pitch + shift))))]
        offset = times[run.start] - times[0]
        slot = round(offset / eighth)
        duration = (run.stop - run.start) * FRAME_SECONDS
        # Keep the longest run when two attacks quantize to the same eighth.
        if slot not in slots or duration > slots[slot].duration_seconds:
            slots[slot] = MotifNote(sample, slot * eighth, duration)

    if not slots:
        return VoiceRepeat()
    notes = list(slots.values())
    for i, following in enumerate(notes[1:]):
        note = notes[i]
        duration = min(
            note.duration_seconds, following.start_seconds - note.start_seconds
        )
        notes[i] = MotifNote(note.sample, note.start_seconds, duration)
    return tuple(notes)
