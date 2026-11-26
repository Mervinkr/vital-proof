# VitalProof AI

This package contains the interactive alarm simulator, the fitted model, the benchmark, and all 188 public PhysioNet records shown by the monitor.

## Start on Windows

1. Extract the ZIP and open the VitalProof-AI folder.
2. If needed, [install uv](https://docs.astral.sh/uv/getting-started/installation/).
3. Double-click `Start-VitalProof.cmd`, then open [the monitor](http://127.0.0.1:8765/).
4. Leave the terminal open and select **Run simulation**. If the port is already in use, use the running monitor or start this copy with `uv run --python .venv-vitalproof/Scripts/python.exe python vitalproof_ui.py --port 8766`.

The first launch can download Python 3.12 and dependencies. The simulations use the bundled waveforms after setup. The model must be loaded from a trusted copy of this package.

## Demo and evidence

- `outputs/vitalproof-adaptive-demo.mp4` contains the recorded walkthrough.
- `outputs/vitalproof-adaptive-concept.pdf` contains the concept note.
- `RESULTS.md` explains the measurements and limitations. This is an offline research simulation.

## Data attribution

The bundled waveform subset comes from Clifford et al., *Reducing False Arrhythmia Alarms in the ICU: The PhysioNet/Computing in Cardiology Challenge 2015*, version 1.0.0. The waveform files are unmodified. The project release license is included under `data/alarms`. [PhysioNet dataset and citations](https://physionet.org/content/challenge-2015/1.0.0/)

The original training split manifest is provided as `outputs/vitalproof.json`. Retraining fetches the remaining public records as needed. Git history and development virtual environments are outside the package.
