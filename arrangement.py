"""Plan the foreground and backing tracks for a single collection."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from motif import MotifNote, VoiceRepeat
from phrases import Phrase, SilentVoiceError
from sound_catalog import SoundCatalog


@dataclass(frozen=True)
class TrackEvent:
    """Source is a 1-based recording number or a WAV path. Gain is linear."""

    source: int | Path
    source_start: float
    source_end: float
    start_seconds: float
    speed: float = 1.0
    gain: float = 1.0

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + (self.source_end - self.source_start) / self.speed


def arrange(
    recordings: Sequence[Sequence[Phrase]],
    reply: tuple[MotifNote, ...] | VoiceRepeat,
    catalog: SoundCatalog,
) -> list[TrackEvent]:
    """Build a time-ordered schedule; all source and track positions are seconds."""
    if not recordings:
        raise ValueError("Для сборки требуется хотя бы одно голосовое.")

    beat = 60 / catalog.bpm
    events: list[TrackEvent] = []
    cursor = 0.0
    for number, phrases in enumerate(recordings, start=1):
        if not phrases:
            raise SilentVoiceError(number)
        # Use the final phrase of the last recording, the one CREPE analyzed.
        phrase = phrases[-1] if number == len(recordings) else phrases[0]
        start = math.ceil(cursor / beat) * beat
        event = TrackEvent(number, phrase.start_seconds, phrase.end_seconds, start)
        events.append(event)
        cursor = event.end_seconds

    last_voice = events[-1]
    reply_start = last_voice.end_seconds + catalog.pause_beats * beat
    cursor = reply_start
    if not isinstance(reply, VoiceRepeat):
        for note in reply:
            duration = min(note.duration_seconds, note.sample.duration_seconds)
            event = TrackEvent(
                note.sample.path,
                0,
                duration,
                reply_start + note.start_seconds,
                gain=0.8,
            )
            events.append(event)
            cursor = event.end_seconds
        # Keep the repeat on the reply's beat grid after the last note.
        cursor = reply_start + math.ceil((cursor - reply_start) / beat) * beat

    repeat = TrackEvent(
        last_voice.source,
        last_voice.source_start,
        last_voice.source_end,
        cursor,
        speed=catalog.repeat_speed,
    )
    events.append(repeat)

    # The scheduled rest is silent on both backing tracks. Restart them on the reply.
    for loop, gain in ((catalog.beat, 0.45), (catalog.melody, 0.30)):
        length = loop.bars * 4 * beat
        sections = [(0.0, last_voice.end_seconds), (reply_start, repeat.end_seconds)]
        if not catalog.pause_beats:
            sections = [(0.0, repeat.end_seconds)]
        for start, end in sections:
            for index in range(math.ceil((end - start) / length)):
                onset = start + index * length
                duration = min(length, end - onset)
                if duration > 0:
                    events.append(TrackEvent(loop.path, 0, duration, onset, gain=gain))

    return sorted(events, key=lambda event: event.start_seconds)
