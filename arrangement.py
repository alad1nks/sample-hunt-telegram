"""Plan the foreground and backing tracks for a single collection."""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from motif import MotifNote, VoiceRepeat
from phrases import Phrase, SilentVoiceError
from sound_catalog import SoundCatalog

DEFAULT_TAIL_SECONDS = 0.25
# (length in beats, semitones up): eighths, sixteenths, then a rising roll.
STUTTER = (
    *[(0.5, 0)] * 2,
    *[(0.25, step) for step in range(4)],
    *[(0.125, step) for step in range(4, 12)],
)
# Two-bar riffs as (eighth slot, scale step 0..4 across the catalog notes).
RIFF_EIGHTHS = 16
RIFFS = (
    ((0, 0), (1, 0), (2, 2), (3, 3), (4, 2), (6, 0), (8, 0), (9, 0), (10, 2), (11, 3), (12, 4), (14, 3)),
    ((0, 4), (1, 3), (2, 2), (3, 0), (4, 2), (5, 2), (6, 0), (8, 4), (9, 3), (10, 2), (11, 0), (12, 0), (14, 0)),
    ((0, 0), (2, 2), (3, 2), (4, 3), (6, 4), (7, 3), (8, 2), (10, 0), (11, 0), (12, 2), (14, 0)),
)
SAMPLER_MEAN_SHIFT = 3  # Slightly squeaky on average
CHIPMUNK_SEMITONES = 5
CHIPMUNK_MAX_BEATS = 8
TAPE_STOP_SEMITONES = -14
TAPE_STOP_SECONDS = 0.8  # Source length of the ending


@dataclass(frozen=True)
class TrackEvent:
    """Source is a 1-based recording number or a WAV path. Gain is linear.

    Speed changes tempo only. Pitch is a resampling shift that also changes
    tempo; with pitch_end_semitones it glides linearly in playback rate.
    Gag names the comic device that produced the event.
    """

    source: int | Path
    source_start: float
    source_end: float
    start_seconds: float
    speed: float = 1.0
    gain: float = 1.0
    pitch_semitones: float = 0.0
    pitch_end_semitones: float | None = None
    gag: str | None = None

    @property
    def rates(self) -> tuple[float, float]:
        first = 2 ** (self.pitch_semitones / 12)
        if self.pitch_end_semitones is None:
            return first, first
        return first, 2 ** (self.pitch_end_semitones / 12)

    @property
    def end_seconds(self) -> float:
        rate = sum(self.rates) / 2
        return self.start_seconds + (self.source_end - self.source_start) / (
            self.speed * rate
        )


def chosen_phrases(recordings: Sequence[Sequence[Phrase]]) -> list[Phrase]:
    """One phrase per recording: the first, but the final one of the last recording."""
    if not recordings:
        raise ValueError("Для сборки требуется хотя бы одно голосовое.")
    chosen = []
    for number, phrases in enumerate(recordings, start=1):
        if not phrases:
            raise SilentVoiceError(number)
        # Use the final phrase of the last recording, the one CREPE analyzed.
        chosen.append(phrases[-1] if number == len(recordings) else phrases[0])
    return chosen


def _slice(
    source: int, tail: Phrase, start: float, seconds: float, semitones: float, gag: str
) -> TrackEvent:
    """Play the head of a tail for at most `seconds` of track time."""
    length = min(
        tail.end_seconds - tail.start_seconds, seconds * 2 ** (semitones / 12)
    )
    return TrackEvent(
        source,
        tail.start_seconds,
        tail.start_seconds + length,
        start,
        pitch_semitones=semitones,
        gag=gag,
    )


def arrange(
    recordings: Sequence[Sequence[Phrase]],
    reply: tuple[MotifNote, ...] | VoiceRepeat,
    catalog: SoundCatalog,
    *,
    tails: Sequence[Phrase] | None = None,
    tail_pitch: float | None = None,
    seed: int = 0,
) -> list[TrackEvent]:
    """Build a time-ordered schedule; all source and track positions are seconds.

    Every schedule has a stutter build-up, at least one voice gag after the drop
    and a tape-stop ending, none of which need a pitch estimate. Tails are the
    last syllable of each chosen phrase; tail_pitch is the MIDI pitch of the last
    one when known. The seed picks among equally valid gags.
    """
    phrases = chosen_phrases(recordings)
    if tails is None:
        tails = [
            Phrase(max(p.start_seconds, p.end_seconds - DEFAULT_TAIL_SECONDS), p.end_seconds)
            for p in phrases
        ]
    if len(tails) != len(phrases):
        raise ValueError("Для каждой записи требуется один хвост фразы.")

    rng = random.Random(seed)
    beat = 60 / catalog.bpm
    eighth = beat / 2
    events: list[TrackEvent] = []
    cursor = 0.0
    for number, phrase in enumerate(phrases, start=1):
        start = math.ceil(cursor / beat) * beat
        event = TrackEvent(number, phrase.start_seconds, phrase.end_seconds, start)
        events.append(event)
        cursor = event.end_seconds

    last_voice = events[-1]
    last = len(phrases)
    tail = tails[-1]

    # Build-up: the last syllable stutters faster and higher over silent backing.
    cursor = math.ceil(last_voice.end_seconds / beat) * beat
    for beats, semitones in STUTTER:
        events.append(_slice(last, tail, cursor, beats * beat, semitones, "stutter"))
        cursor += beats * beat
    drop = cursor + catalog.pause_beats * beat
    cursor = drop

    has_motif = not isinstance(reply, VoiceRepeat)
    if has_motif:
        for note in reply:
            duration = min(note.duration_seconds, note.sample.duration_seconds)
            event = TrackEvent(
                note.sample.path,
                0,
                duration,
                drop + note.start_seconds,
                gain=0.8,
                gag="intonation",
            )
            events.append(event)
            cursor = event.end_seconds
        # Keep the next gag on the reply's beat grid after the last note.
        cursor = drop + math.ceil((cursor - drop) / beat) * beat

    options = ["sampler"]
    if last_voice.source_end - last_voice.source_start <= CHIPMUNK_MAX_BEATS * beat:
        options.append("chipmunk")
    if last > 1:
        options.append("ping_pong")
    # Without an instrumental reply the voice has to carry two gags.
    for gag in rng.sample(options, min(1 if has_motif else 2, len(options))):
        if gag == "sampler":
            # Play the syllable as an instrument on the catalog scale.
            count = len(catalog.notes)
            scale = [catalog.notes[round(step * (count - 1) / 4)].midi for step in range(5)]
            base = sum(scale) / len(scale) - SAMPLER_MEAN_SHIFT
            if tail_pitch is not None:
                # Tune to the backing: keep the pitch class, pick the nearest octave.
                base = tail_pitch + 12 * round((base - tail_pitch) / 12)
            riff = rng.choice(RIFFS)
            for (slot, step), following in zip(
                riff, [*riff[1:], (RIFF_EIGHTHS, 0)], strict=True
            ):
                length = min(following[0] - slot, 2) * eighth
                events.append(
                    _slice(last, tail, cursor + slot * eighth, length, scale[step] - base, gag)
                )
            cursor += RIFF_EIGHTHS * eighth
        elif gag == "chipmunk":
            event = TrackEvent(
                last,
                last_voice.source_start,
                last_voice.source_end,
                cursor,
                speed=catalog.repeat_speed,
                pitch_semitones=CHIPMUNK_SEMITONES,
                gag=gag,
            )
            events.append(event)
            cursor = math.ceil(event.end_seconds / beat) * beat
        else:
            # Recordings trade syllables, a step higher on every round.
            for slot in range(RIFF_EIGHTHS):
                number = slot % last + 1
                events.append(
                    _slice(
                        number,
                        tails[number - 1],
                        cursor + slot * eighth,
                        eighth,
                        2 * (slot // last % 4),
                        gag,
                    )
                )
            cursor += RIFF_EIGHTHS * eighth

    # Ending: the backing stops and the end of the phrase winds down like a tape.
    finale = TrackEvent(
        last,
        max(last_voice.source_start, last_voice.source_end - TAPE_STOP_SECONDS),
        last_voice.source_end,
        cursor,
        pitch_end_semitones=TAPE_STOP_SEMITONES,
        gag="tape_stop",
    )
    events.append(finale)

    # The build-up and the ending play over silence. Restart the loops on the drop.
    for loop, gain in ((catalog.beat, 0.45), (catalog.melody, 0.30)):
        length = loop.bars * 4 * beat
        for start, end in ((0.0, last_voice.end_seconds), (drop, finale.start_seconds)):
            for index in range(math.ceil((end - start) / length)):
                onset = start + index * length
                duration = min(length, end - onset)
                if duration > 0:
                    events.append(TrackEvent(loop.path, 0, duration, onset, gain=gain))

    return sorted(events, key=lambda event: event.start_seconds)
