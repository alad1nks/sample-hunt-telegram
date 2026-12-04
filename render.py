"""Render one arrangement to a stereo MP3."""

import math
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from arrangement import TrackEvent
from sound_catalog import SoundCatalog
from voice_audio import MIX_SAMPLE_RATE, PreparedVoice

RAW_STEREO = ["-f", "f32le", "-ar", str(MIX_SAMPLE_RATE), "-ac", "2"]
DUCK_GAIN = 0.35
PEAK_LIMIT = 0.85


def _ffmpeg(args: list[str], data: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args],
        input=data,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def _change_speed(clip: np.ndarray, speed: float, length: int) -> np.ndarray:
    # Chain factors in [0.5, 2] so extreme tempos also use overlap-add.
    stages = max(1, math.ceil(abs(math.log2(speed))))
    factor = speed ** (1 / stages)
    filters = [
        "apad",
        *([f"atempo={factor:.17g}"] * stages),
        f"atrim=end_sample={length}",
    ]
    raw = _ffmpeg(
        [*RAW_STEREO, "-i", "pipe:0", "-af", ",".join(filters), *RAW_STEREO, "pipe:1"],
        clip.astype("<f4", copy=False).tobytes(),
    )
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def render_mp3(
    events: Sequence[TrackEvent],
    voices: Sequence[PreparedVoice],
    catalog: SoundCatalog,
    output: Path,
) -> Path:
    """Render a schedule from arrange(). Replace the destination only on success."""
    if not events:
        raise ValueError("Для сведения требуется хотя бы одно событие.")
    length = round(max(event.end_seconds for event in events) * MIX_SAMPLE_RATE)
    mix = np.zeros((length, 2), dtype=np.float32)
    backing = np.zeros_like(mix)
    duck = np.ones(length, dtype=np.float32)
    sources = {}
    loop_paths = {catalog.beat.path, catalog.melody.path}
    for event in events:
        source = event.source
        if source not in sources:
            if isinstance(source, int):
                if not 1 <= source <= len(voices):
                    raise ValueError(f"Нет голосового №{source}.")
                pcm = voices[source - 1].mix_pcm
                if pcm.shape[1] in (1, 2):
                    signal = pcm.astype(np.float32) / 32768
                    sources[source] = np.broadcast_to(signal, (len(signal), 2))
                else:
                    raw = _ffmpeg(
                        [
                            "-f",
                            "s16le",
                            "-ar",
                            str(MIX_SAMPLE_RATE),
                            "-ac",
                            str(pcm.shape[1]),
                            "-i",
                            "pipe:0",
                            *RAW_STEREO,
                            "pipe:1",
                        ],
                        pcm.astype("<i2", copy=False).tobytes(),
                    )
                    sources[source] = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
            else:
                raw = _ffmpeg(["-i", str(source), *RAW_STEREO, "pipe:1"])
                sources[source] = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)

        start = round(event.start_seconds * MIX_SAMPLE_RATE)
        end = round(event.end_seconds * MIX_SAMPLE_RATE)
        clip = sources[source][
            round(event.source_start * MIX_SAMPLE_RATE) : round(
                event.source_end * MIX_SAMPLE_RATE
            )
        ]
        if end <= start or not len(clip):
            continue
        if event.speed != 1:
            clip = _change_speed(clip, event.speed, end - start)
        count = min(len(clip), end - start)
        target = backing if source in loop_paths else mix
        target[start : start + count] += clip[:count] * event.gain
        if isinstance(source, int):
            duck[start:end] = DUCK_GAIN

    mix += backing * duck[:, None]
    peak = np.max(np.abs(mix), initial=0)
    if peak > PEAK_LIMIT:
        mix *= PEAK_LIMIT / peak
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "track.mp3"
        _ffmpeg(
            [
                *RAW_STEREO,
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(temporary),
            ],
            mix.astype("<f4", copy=False).tobytes(),
        )
        temporary.replace(output)
    return output
