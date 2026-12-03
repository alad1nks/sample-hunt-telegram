import subprocess
import sys
from pathlib import Path


def test_environment_loads_crepe_tiny_on_cpu():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_environment.py"
    subprocess.run([sys.executable, str(script)], check=True)
