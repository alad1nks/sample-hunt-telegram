from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from arrangement import STUTTER, arrange
from motif import MotifNote, VoiceRepeat
from phrases import Phrase, SilentVoiceError
from sound_catalog import load_catalog

ALWAYS = {"stutter", "tape_stop"}
VOICE_GAGS = {"sampler", "chipmunk", "ping_pong"}


@pytest.fixture
def catalog():
    return load_catalog(Path(__file__).resolve().parents[1] / "assets" / "funny")


def by_gag(events, gag):
    return [e for e in events if e.gag == gag]


def test_three_recordings_build_up_drop_and_ending(catalog):
    recordings = [[Phrase(1, 1.5)], [Phrase(0, 0.6)], [Phrase(0, 0.1), Phrase(2, 2.5)]]
    note = catalog.notes[0]
    events = arrange(recordings, (MotifNote(note, 0, 2),), catalog)
    intro = [e for e in events if isinstance(e.source, int) and e.gag is None]
    assert [e.source for e in intro] == [1, 2, 3]
    assert [e.start_seconds for e in intro] == [0, 0.5, 1.5]
    assert [(e.source_start, e.source_end) for e in intro] == [
        (1, 1.5),
        (0, 0.6),
        (2, 2.5),
    ]

    stutter = by_gag(events, "stutter")
    assert len(stutter) == len(STUTTER)
    assert stutter[0].start_seconds == 2
    assert all(a.end_seconds <= b.start_seconds + 1e-9 for a, b in pairwise(stutter))
    assert all(a.pitch_semitones <= b.pitch_semitones for a, b in pairwise(stutter))
    assert all(e.source == 3 and e.source_start == 2.25 for e in stutter)
    # Three beats of stutter and one beat of rest fill a bar before the drop.
    drop = 4
    assert stutter[-1].end_seconds == pytest.approx(drop - 0.5)

    (instrument,) = by_gag(events, "intonation")
    assert instrument.source == note.path
    assert instrument.start_seconds == drop
    assert instrument.source_end == note.duration_seconds
    # With an instrumental reply one voice gag follows it.
    assert len({e.gag for e in events} & VOICE_GAGS) == 1

    (finale,) = by_gag(events, "tape_stop")
    assert finale == max(events, key=lambda e: e.end_seconds)
    assert finale.pitch_end_semitones < 0
    assert finale.end_seconds - finale.start_seconds > 0.25
    for loop in (catalog.beat, catalog.melody):
        backing = [e for e in events if e.source == loop.path]
        assert backing[0].start_seconds == 0
        assert drop in [e.start_seconds for e in backing]
        assert backing[-1].end_seconds == pytest.approx(finale.start_seconds)
        # The build-up and the rest are silent on the backing tracks.
        assert all(e.end_seconds <= 2 or e.start_seconds >= drop for e in backing)
        assert all(0 < e.gain < intro[0].gain for e in backing)


@pytest.mark.parametrize(
    "recordings",
    [
        [[Phrase(0, 0.03)]],
        [[Phrase(1, 1.75)]],
        [[Phrase(2, 11)]],
        [[Phrase(0, 0.4)], [Phrase(0.2, 3)]],
        [[Phrase(0, 1)], [Phrase(0, 1)], [Phrase(0, 1)], [Phrase(0, 0.2), Phrase(1, 2)]],
    ],
)
@pytest.mark.parametrize("pause_beats", [0, 1])
def test_every_track_is_funny_without_any_pitch(catalog, recordings, pause_beats):
    mode = replace(catalog, pause_beats=pause_beats)
    seen = set()
    for seed in range(40):
        events = arrange(recordings, VoiceRepeat(), mode, seed=seed)
        gags = {e.gag for e in events if e.gag}
        assert ALWAYS <= gags
        assert gags & VOICE_GAGS
        assert "intonation" not in gags
        # Two voice gags replace the missing instrument whenever two are possible.
        long_solo = len(recordings) == 1 and recordings[0][0].end_seconds > 6
        assert len(gags & VOICE_GAGS) == (1 if long_solo else 2)
        seen |= gags
        for e in events:
            assert e.end_seconds > e.start_seconds >= 0
            if isinstance(e.source, int):
                chosen = recordings[e.source - 1][-1 if e.source == len(recordings) else 0]
                assert chosen.start_seconds <= e.source_start < e.source_end
                assert e.source_end <= chosen.end_seconds + 1e-9
        assert events == arrange(recordings, VoiceRepeat(), mode, seed=seed)
    assert ("ping_pong" in seen) == (len(recordings) > 1)


def test_long_phrase_is_not_repeated_whole(catalog):
    for seed in range(20):
        events = arrange([[Phrase(2, 11)]], VoiceRepeat(), catalog, seed=seed)
        whole = [e for e in events if e.source == 1 and e.source_end - e.source_start > 1]
        assert len(whole) == 1


def test_sampler_tunes_known_tail_pitch_to_catalog_notes(catalog):
    mode = replace(catalog, pause_beats=0)
    available = {note.midi for note in catalog.notes}
    tail = Phrase(0.7, 1.0)
    for seed in range(20):
        events = arrange(
            [[Phrase(0, 1)]], VoiceRepeat(), mode, tails=[tail], tail_pitch=50.4, seed=seed
        )
        sampler = by_gag(events, "sampler")
        if not sampler:
            continue
        sounding = {e.pitch_semitones + 50.4 for e in sampler}
        assert len(sounding) > 2
        assert all(any(abs(p - midi) % 12 < 1e-6 for midi in available) for p in sounding)
        assert all(abs(e.pitch_semitones) <= 12 for e in sampler)
        assert all(e.source_start == tail.start_seconds for e in sampler)
        assert all(e.source_end <= tail.end_seconds for e in sampler)
        return
    pytest.fail("sampler was never chosen")


def test_ping_pong_alternates_recordings(catalog):
    recordings = [[Phrase(0, 1)], [Phrase(0, 1)]]
    for seed in range(20):
        trade = by_gag(arrange(recordings, VoiceRepeat(), catalog, seed=seed), "ping_pong")
        if trade:
            assert [e.source for e in trade[:4]] == [1, 2, 1, 2]
            return
    pytest.fail("ping_pong was never chosen")


def test_empty_phrase_list_reports_recording(catalog):
    with pytest.raises(SilentVoiceError, match="№2"):
        arrange([[Phrase(0, 1)], []], VoiceRepeat(), catalog)
