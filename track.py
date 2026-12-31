"""Build a track from local voice messages in receipt order."""

import math
import statistics
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from arrangement import TrackEvent, arrange, chosen_phrases
from motif import build_motif
from phrases import find_phrases, find_tail
from pitch import analyze_phrase
from render import render_mp3
from sound_catalog import SoundCatalog
from voice_audio import prepare_voice


@dataclass(frozen=True)
class BuiltTrack:
    path: Path
    events: tuple[TrackEvent, ...]

    @property
    def gags(self) -> tuple[str, ...]:
        return tuple(sorted({event.gag for event in self.events if event.gag}))


def build_track(
    recordings: Sequence[Path], catalog: SoundCatalog, output: Path
) -> BuiltTrack:
    if not recordings:
        raise ValueError("Для сборки требуется хотя бы одно голосовое.")

    if output.resolve() in {path.resolve() for path in recordings}:
        raise ValueError("Для MP3 укажите путь, отличный от входных записей.")

    voices = []
    phrases = []
    for number, path in enumerate(recordings, start=1):
        voice = prepare_voice(path, recording_number=number)
        phrases.append(find_phrases(voice, recording_number=number))
        voices.append(voice)

    contour = analyze_phrase(voices[-1], phrases[-1][-1])
    reply = build_motif(contour, catalog)
    tails = [
        find_tail(voice, phrase)
        for voice, phrase in zip(voices, chosen_phrases(phrases), strict=True)
    ]
    voiced = [
        frame.frequency_hz
        for frame in contour
        if tails[-1].start_seconds <= frame.time_seconds < tails[-1].end_seconds
    ]
    tail_pitch = (
        69 + 12 * math.log2(statistics.median(voiced) / 440) if len(voiced) >= 3 else None
    )
    # The same collection always gets the same track.
    seed = 0
    for voice in voices:
        seed = zlib.crc32(voice.mix_pcm.tobytes(), seed)
    events = arrange(
        phrases, reply, catalog, tails=tails, tail_pitch=tail_pitch, seed=seed
    )
    return BuiltTrack(render_mp3(events, voices, catalog, output), tuple(events))
