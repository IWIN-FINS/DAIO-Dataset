"""Train, resume, validate or evaluate a DAIO velocity model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))
from rovio_ablation.cli import main

if __name__ == "__main__":
    main()
