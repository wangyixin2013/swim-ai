from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"


def new_run(label):
    return ROOT / "results" / datetime.now().strftime(label + "_%Y%m%d_%H%M%S_%f")
