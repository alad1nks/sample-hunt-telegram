from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from arrangement import arrange
from motif import MotifNote, VoiceRepeat
from phrases import Phrase, SilentVoiceError
from sound_catalog import load_catalog


@pytest.fixture
def catalog():
    return load_catalog(Path(__file__).resolve().parents[1] / "assets" / "funny")


def test_three_recordings_pause_motif_and_repeat(catalog):
    recordings = [[Phrase(1, 1.5)], [Phrase(0, 0.6)], [Phrase(0, 0.1), Phrase(2, 2.5)]]
    note = catalog.notes[0]
    events = arrange(recordings, (MotifNote(note, 0, 2),), catalog)
    voices = [e for e in events if isinstance(e.source, int)]
    assert [e.source for e in voices] == [1, 2, 3, 3]
    assert [e.start_seconds for e in voices] == [0, 0.5, 1.5, 3]
    assert [(e.source_start, e.source_end) for e in voices] == [
        (1, 1.5),
        (0, 0.6),
        (2, 2.5),
        (2, 2.5),
    ]
    (instrument,) = [e for e in events if e.source == note.path]
    assert instrument.start_seconds == voices[2].end_seconds + 0.5
    assert instrument.source_end == note.duration_seconds
    assert voices[-1].speed == catalog.repeat_speed
    assert voices[-1].end_seconds == pytest.approx(3.4)
    assert all(e.end_seconds <= 2 or e.start_seconds >= 2.5 for e in events)
    for loop in (catalog.beat, catalog.melody):
        backing = [e for e in events if e.source == loop.path]
        assert backing[0].start_seconds == 0
        assert backing[-1].start_seconds == instrument.start_seconds
        assert backing[-1].end_seconds == pytest.approx(voices[-1].end_seconds)
        assert all(0 < e.gain < voices[0].gain for e in backing)


@pytest.mark.parametrize("speed", [0.8, 1.25])
def test_voice_repeat_replaces_instrument_and_loops_cover_long_voice(catalog, speed):
    events = arrange(
        [[Phrase(2, 7)]],
        VoiceRepeat(),
        replace(catalog, pause_beats=0, repeat_speed=speed),
    )
    original, repeat = [e for e in events if e.source == 1]
    assert repeat.start_seconds == original.end_seconds
    assert repeat.end_seconds == pytest.approx(5 + 5 / speed)
    assert all(e.source in (1, catalog.beat.path, catalog.melody.path) for e in events)
    for loop in (catalog.beat, catalog.melody):
        backing = [e for e in events if e.source == loop.path]
        assert backing[0].start_seconds == 0
        assert backing[-1].end_seconds == pytest.approx(repeat.end_seconds)
        assert all(a.end_seconds == b.start_seconds for a, b in pairwise(backing))
        assert all(0 < e.source_end <= loop.bars * 2 for e in backing)


def test_empty_phrase_list_reports_recording(catalog):
    with pytest.raises(SilentVoiceError, match="№2"):
        arrange([[Phrase(0, 1)], []], VoiceRepeat(), catalog)


def test_fallback_starts_after_configured_pause(catalog):
    mode = replace(catalog, pause_beats=2)
    events = arrange([[Phrase(1, 1.75)]], VoiceRepeat(), mode)
    original, repeat = [e for e in events if e.source == 1]
    assert repeat.start_seconds == original.end_seconds + 1
    assert all(
        e.end_seconds <= original.end_seconds or e.start_seconds >= repeat.start_seconds
        for e in events
    )
