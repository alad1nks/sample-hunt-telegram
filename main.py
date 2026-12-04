from pathlib import Path

from pitch import load_pitch_model
from sound_catalog import load_catalog


def main() -> None:
    mode_dir = Path(__file__).resolve().parent / "assets" / "funny"
    catalog = load_catalog(mode_dir)
    load_pitch_model()
    print(f"Режим «Смешной» готов: {catalog.bpm} BPM, нот: {len(catalog.notes)}")


if __name__ == "__main__":
    main()
