from pathlib import Path

from sound_catalog import load_catalog


def main() -> None:
    mode_dir = Path(__file__).resolve().parent / "assets" / "funny"
    catalog = load_catalog(mode_dir)
    print(f"Режим «Смешной» готов: {catalog.bpm} BPM, нот: {len(catalog.notes)}")


if __name__ == "__main__":
    main()
