"""One measured render for the listening experiment. Run each variant in a fresh process."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

from arrangement import arrange
from motif import MotifNote, VoiceRepeat, build_motif
from phrases import find_phrases
from pitch import analyze_phrase, load_pitch_model
from render import render_mp3
from sound_catalog import load_catalog
from voice_audio import MIX_SAMPLE_RATE, prepare_voice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("fixed", "intonation"))
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp3":
        parser.error("--output must be an MP3 path")
    catalog = load_catalog(Path(__file__).resolve().parents[1] / "assets" / "funny")
    load_pitch_model()
    start = perf_counter()
    voices = []
    phrases = []
    for number, path in enumerate(args.recordings, start=1):
        voice = prepare_voice(path, recording_number=number)
        voices.append(voice)
        phrases.append(find_phrases(voice, recording_number=number))

    analysis_seconds = 0.0
    if args.variant == "fixed":
        eighth = 30 / catalog.bpm
        samples = {note.midi: note for note in catalog.notes}
        reply = tuple(
            MotifNote(samples[key], i * eighth, eighth)
            for i, key in enumerate((60, 64, 67))
        )
    else:
        analysis_start = perf_counter()
        contour = analyze_phrase(voices[-1], phrases[-1][-1])
        analysis_seconds = perf_counter() - analysis_start
        reply = build_motif(contour, catalog)

    events = arrange(phrases, reply, catalog)
    render_mp3(events, voices, catalog, args.output)
    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "variant": args.variant,
                "input_seconds": [len(v.mix_pcm) / MIX_SAMPLE_RATE for v in voices],
                "analysis_seconds": analysis_seconds,
                "build_seconds": elapsed,
                "python_peak_rss_mib": rss
                / (1024**2 if sys.platform == "darwin" else 1024),
                "reply": "voice_repeat"
                if isinstance(reply, VoiceRepeat)
                else [n.sample.midi for n in reply],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
