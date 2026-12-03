import shutil
import wave
from pathlib import Path

import pytest

from sound_catalog import load_catalog

FUNNY = Path(__file__).resolve().parents[1] / "assets" / "funny"


def test_loads_settings_and_playable_sounds(tmp_path):
    directory = shutil.copytree(FUNNY, tmp_path / "mode")
    catalog = load_catalog(directory)

    assert catalog.bpm == 120
    assert catalog.pause_beats == 1
    assert catalog.repeat_speed == 1.25
    assert catalog.beat.path == directory / "beat.wav"
    assert catalog.melody.path == directory / "melody.wav"
    assert (catalog.beat.bars, catalog.melody.bars) == (1, 2)
    assert [note.midi for note in catalog.notes] == [60, 62, 64, 67, 69]
    for loop in (catalog.beat, catalog.melody):
        with wave.open(str(loop.path), "rb") as stream:
            assert stream.getnframes() / stream.getframerate() == pytest.approx(
                loop.bars * 4 * 60 / catalog.bpm
            )
    for note in catalog.notes:
        assert note.path.parent == directory / "notes"
        with wave.open(str(note.path), "rb") as stream:
            assert any(stream.readframes(stream.getnframes()))


@pytest.mark.parametrize("filename", ["beat.wav", "melody.wav", "notes/C4.wav"])
def test_missing_sound_reports_its_path(tmp_path, filename):
    directory = shutil.copytree(FUNNY, tmp_path / "mode")
    missing = directory / filename
    missing.unlink()

    with pytest.raises(FileNotFoundError) as error:
        load_catalog(directory)
    assert Path(error.value.filename) == missing
