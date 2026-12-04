"""Build a track from local voice messages in receipt order."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from arrangement import TrackEvent, arrange
from motif import build_motif
from phrases import find_phrases
from pitch import analyze_phrase
from render import render_mp3
from sound_catalog import SoundCatalog
from voice_audio import prepare_voice


@dataclass(frozen=True)
class BuiltTrack:
    path: Path
    events: tuple[TrackEvent, ...]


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
    events = arrange(phrases, reply, catalog)
    return BuiltTrack(render_mp3(events, voices, catalog, output), tuple(events))
