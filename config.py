from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

CACHED_DATA_DIR = PROJECT_ROOT / "cached_data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create directories on import
for d in [CACHED_DATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
