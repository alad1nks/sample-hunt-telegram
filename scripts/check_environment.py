"""Verify the runtime and bundled CREPE tiny model on CPU."""

import hashlib
import sqlite3
import subprocess
from importlib.metadata import version
from importlib.resources import files

import aiogram
import numpy
import torch
import torchcrepe

TINY_SHA256 = "d4993eea36ed1a0ad9ac549c740dae5265b049ce72004f00c2f59e01c0be8432"


def main() -> None:
    weights = files(torchcrepe).joinpath("assets", "tiny.pth")
    with weights.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != TINY_SHA256:
        raise RuntimeError(f"Unexpected CREPE tiny SHA-256: {checksum}")

    torchcrepe.load.model("cpu", "tiny")
    model = torchcrepe.infer.model
    if any(param.device.type != "cpu" for param in model.parameters()):
        raise RuntimeError("CREPE tiny must be loaded on CPU")

    print(f"CREPE tiny on CPU, SHA-256 {checksum}")
    print(f"torch {torch.__version__}, torchcrepe {version('torchcrepe')}")
    print(f"aiogram {aiogram.__version__}, NumPy {numpy.__version__}, SQLite {sqlite3.sqlite_version}")
    for tool in ("ffmpeg", "ffprobe"):
        output = subprocess.check_output([tool, "-version"], text=True)
        print(output.splitlines()[0])


if __name__ == "__main__":
    main()
