"""Config-driven experiment sweep for ablation study."""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Each experiment is a dict of CLI args for train_lstm.py
# XGBoost and SARIMA sweeps are run separately in notebooks
EXPERIMENTS = [
    # === Lookback sweep (direct decoder) ===
    {
        "name": "lstm_24h_direct",
        "args": ["--lookback", "24", "--decoder-type", "direct", "--epochs", "30"],
    },
    {
        "name": "lstm_168h_direct",
        "args": ["--lookback", "168", "--decoder-type", "direct", "--epochs", "30"],
    },
    {
        "name": "lstm_336h_direct",
        "args": ["--lookback", "336", "--decoder-type", "direct", "--epochs", "30"],
    },
    # === Architecture sweep (24h lookback for speed) ===
    # lstm_24h_direct already covered above
    {
        "name": "lstm_24h_recursive",
        "args": ["--lookback", "24", "--decoder-type", "recursive", "--epochs", "30"],
    },
    {
        "name": "lstm_24h_seq2seq",
        "args": ["--lookback", "24", "--decoder-type", "seq2seq", "--epochs", "30"],
    },
    # === Weather ablation (best lookback = 168h, direct decoder) ===
    {
        "name": "lstm_168h_direct_weather",
        "args": ["--lookback", "168", "--decoder-type", "direct", "--epochs", "30", "--weather", "--fresh"],
    },
]


def run_experiment(exp):
    """Run a single experiment by calling train_lstm.py as a subprocess."""
    name = exp["name"]
    args = exp["args"]

    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "train_lstm.py"),
        "--experiment-name", name,
    ] + args

    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent))

    if result.returncode != 0:
        print(f"\nWARNING: Experiment '{name}' exited with code {result.returncode}")
    else:
        print(f"\nExperiment '{name}' completed successfully.")

    return result.returncode


def main():
    print(f"Running {len(EXPERIMENTS)} experiments ...\n")

    results = {}
    for exp in EXPERIMENTS:
        rc = run_experiment(exp)
        results[exp["name"]] = "OK" if rc == 0 else f"FAILED (rc={rc})"

    print(f"\n{'='*60}")
    print("SWEEP SUMMARY")
    print(f"{'='*60}")
    for name, status in results.items():
        print(f"  {name:30s} {status}")

    n_ok = sum(1 for s in results.values() if s == "OK")
    print(f"\n{n_ok}/{len(results)} experiments succeeded.")


if __name__ == "__main__":
    main()
