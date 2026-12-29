"""Run the whole analysis in order: python run_all.py  (add --figures to redraw the figures only)."""
import os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = ["01_data", "02_reproduction", "02b_global", "03_ngm", "04_forecast", "05_system_dynamics", "06_sensitivity"]
FIGURES = ["07_figures_a", "07b_figure2", "08_figures_b"]

steps = FIGURES if "--figures" in sys.argv else ANALYSIS + FIGURES
for s in steps:
    t = time.time(); print(f"\n===== {s}.py =====", flush=True)
    subprocess.run([sys.executable, str(HERE / f"{s}.py")], check=True, cwd=HERE, env={**os.environ, "PYTHONUTF8": "1"})
    print(f"({time.time() - t:.0f} s)", flush=True)
