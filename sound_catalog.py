"""Load a reusable sound catalog from a mode directory."""

import math
import tomllib
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Loop:
    path: Path
    bars: int


@dataclass(frozen=True)
class Note:
    midi: int
    path: Path


@dataclass(frozen=True)
class SoundCatalog:
    bpm: float
    pause_beats: float
    repeat_speed: float
    beat: Loop
    melody: Loop
    notes: tuple[Note, ...]


def load_catalog(directory: Path) -> SoundCatalog:
    directory = directory.resolve()
    with (directory / "mode.toml").open("rb") as stream:
        config = tomllib.load(stream)

    def number(key: str, *, allow_zero: bool = False) -> float:
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key}: expected a finite number")
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError(f"{key}: value out of range")
        return value

    def audio(filename: str) -> Path:
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"Sound outside catalog: {path}")
        try:
            with wave.open(str(path), "rb") as stream:
                if stream.getnframes() == 0:
                    raise ValueError(f"Empty WAV file: {path}")
        except (wave.Error, EOFError) as error:
            raise ValueError(f"Invalid WAV file: {path}") from error
        return path

    def loop(key: str) -> Loop:
        entry = config[key]
        bars = entry["bars"]
        if type(bars) is not int or bars < 1:
            raise ValueError(f"{key}.bars: expected a positive integer")
        return Loop(audio(entry["file"]), bars)

    notes = []
    for key, filename in config["notes"].items():
        midi = int(key)
        if str(midi) != key or not 0 <= midi <= 127:
            raise ValueError(f"Invalid MIDI note: {key}")
        notes.append(Note(midi, audio(filename)))
    if not notes:
        raise ValueError("Expected at least one instrument note")

    return SoundCatalog(
        bpm=number("bpm"),
        pause_beats=number("pause_beats", allow_zero=True),
        repeat_speed=number("repeat_speed"),
        beat=loop("beat"),
        melody=loop("melody"),
        notes=tuple(sorted(notes, key=lambda note: note.midi)),
    )
