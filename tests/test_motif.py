from dataclasses import replace
from pathlib import Path

import pytest

from motif import VoiceRepeat, build_motif
from pitch import PitchFrame
from sound_catalog import load_catalog


@pytest.fixture
def catalog():
    return load_catalog(Path(__file__).resolve().parents[1] / "assets" / "funny")


def contour(start, midi_values):
    return [
        PitchFrame(start + i * 0.01, 440 * 2 ** ((midi - 69) / 12), 0.9)
        for i, midi in enumerate(midi_values)
    ]


@pytest.mark.parametrize("direction", [(60, 64, 67), (67, 64, 60)])
@pytest.mark.parametrize("bpm", [90, 120])
def test_direction_and_tempo_grid(catalog, direction, bpm):
    frames = []
    eighth = 30 / bpm
    for i, midi in enumerate(direction):
        frames.extend(contour(5 + round(i * eighth, 2), [midi] * 8))
    notes = build_motif(frames, replace(catalog, bpm=bpm))
    assert tuple(note.sample.midi for note in notes) == direction
    assert [note.start_seconds for note in notes] == pytest.approx(
        [0, eighth, 2 * eighth]
    )
    assert [note.duration_seconds for note in notes] == pytest.approx([0.08] * 3)


def test_selects_catalog_sample_by_median_pitch(catalog):
    notes = build_motif(contour(0, [62.9, 63.6, 63.6]), catalog)
    assert len(notes) == 1
    assert notes[0].sample == next(
        sample for sample in catalog.notes if sample.midi == 64
    )


def test_same_slot_keeps_longer_note_and_clips_overlap(catalog):
    frames = contour(1, [60] * 4 + [64] * 32 + [67] * 8)
    notes = build_motif(frames, catalog)
    assert [note.sample.midi for note in notes] == [64, 67]
    assert [note.duration_seconds for note in notes] == pytest.approx([0.25, 0.08])


@pytest.mark.parametrize(
    "frames",
    [[], contour(0, [60, 67, 62, 69]), contour(0, [60, 60]) + contour(0.1, [60, 60])],
)
def test_no_stable_run_requests_voice_repeat(catalog, frames):
    assert isinstance(build_motif(frames, catalog), VoiceRepeat)


def test_low_voice_retains_direction_in_instrument_register(catalog):
    frames = contour(0, [48] * 8) + contour(0.25, [52] * 8) + contour(0.5, [55] * 8)
    assert [n.sample.midi for n in build_motif(frames, catalog)] == [60, 64, 67]
