import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from main import main


def write_ogg(path, frequencies):
    rate = 16000
    time = np.arange(rate // 2) / rate
    audio = np.concatenate([0.5 * np.sin(2 * np.pi * hz * time) for hz in frequencies])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            str(path),
        ],
        input=audio.astype("<f4").tobytes(),
        check=True,
    )


def test_build_command_with_real_crepe_and_ffmpeg(tmp_path):
    first, last = tmp_path / "first.ogg", tmp_path / "last.ogg"
    write_ogg(first, [110])
    write_ogg(last, [261.63, 392])
    assets = Path(__file__).resolve().parents[1] / "assets"
    output = tmp_path / "track.mp3"
    result = main(
        [
            "build",
            str(first),
            str(last),
            "--mode",
            "funny",
            "--assets",
            str(assets),
            "--output",
            str(output),
        ]
    )
    assert result.path == output
    voices = [e for e in result.events if isinstance(e.source, int)]
    assert [e.source for e in voices if e.gag is None] == [1, 2]
    assert {"stutter", "intonation", "tape_stop"} <= set(result.gags)
    assert set(result.gags) & {"sampler", "chipmunk", "ping_pong"}
    notes = [
        e.source.stem
        for e in result.events
        if isinstance(e.source, Path) and e.source.parent == assets / "funny" / "notes"
    ]
    assert notes[0] == "C4"
    assert notes[-1] == "G4"
    metadata = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]
        )
    )
    (stream,) = metadata["streams"]
    assert stream["codec_name"] == "mp3"
    assert float(stream["duration"]) == pytest.approx(
        max(e.end_seconds for e in result.events), abs=0.05
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(output), "-f", "null", "-"],
        check=True,
    )


def test_script_builds_one_recording_from_another_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "main.py"
    write_ogg(tmp_path / "voice.ogg", [330])
    subprocess.run(
        [sys.executable, str(script), "build", "voice.ogg", "--output", "result.mp3"],
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "result.mp3").stat().st_size > 0
