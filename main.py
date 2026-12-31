import argparse
from collections.abc import Sequence
from pathlib import Path

from pitch import load_pitch_model
from sound_catalog import load_catalog
from track import BuiltTrack, build_track

ASSETS = Path(__file__).resolve().parent / "assets"


def main(argv: Sequence[str] | None = None) -> BuiltTrack | None:
    parser = argparse.ArgumentParser(description="Сборка трека из голосовых сообщений.")
    build = parser.add_subparsers(dest="command").add_parser(
        "build", help="Собрать MP3"
    )
    build.add_argument(
        "recordings", type=Path, nargs="+", help="OGG/Opus в порядке получения"
    )
    build.add_argument(
        "--mode", default="funny", help="Имя режима (по умолчанию funny)"
    )
    build.add_argument(
        "--assets", type=Path, default=ASSETS, help="Каталог с папками режимов"
    )
    build.add_argument(
        "--output", type=Path, required=True, help="Путь для готового MP3"
    )
    args = parser.parse_args(argv)
    if args.command is None:
        catalog = load_catalog(ASSETS / "funny")
        load_pitch_model()
        print(f"Режим «Смешной» готов: {catalog.bpm} BPM, нот: {len(catalog.notes)}")
        return None

    try:
        if (
            not args.mode
            or args.mode in {".", ".."}
            or Path(args.mode).name != args.mode
        ):
            raise ValueError("Укажите имя папки режима внутри каталога сэмплов.")
        catalog = load_catalog(args.assets / args.mode)
        result = build_track(args.recordings, catalog, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка сборки: {error}\n")
    print(f"Готовый трек: {result.path}")
    print(f"Приёмы: {', '.join(result.gags)}")
    return result


if __name__ == "__main__":
    main()
