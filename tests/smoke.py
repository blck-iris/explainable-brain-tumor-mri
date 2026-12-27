"""Exercise training, evaluation and Grad-CAM on random pixels in a temporary directory."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        run = Path(tmp) / "runs" / "cnn"
        rng = np.random.default_rng(42)
        for label in ("yes", "no"):
            (data / label).mkdir(parents=True)
            for i in range(20):
                pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(data / label / f"{i}.png")

        def execute(module, *args):
            subprocess.run([sys.executable, "-m", "src." + module, *args],
                           cwd=ROOT / "content", check=True,
                           env={**os.environ, "TF_NUM_INTRAOP_THREADS": "1",
                                "TF_NUM_INTEROP_THREADS": "1", "MPLBACKEND": "Agg"})

        execute("train", "--set", "model.name=cnn", "--set", "data.image_size=32",
                "--set", "training.epochs=1", "--set", f"data.root={data}",
                "--set", f"output_dir={run.parent}")
        config = str(run / "config.json")
        execute("evaluate", "--config", config)
        execute("gradcam", "--config", config, "--image", str(data / "yes" / "1.png"))
        if not (run / "gradcam" / "1_gradcam.png").is_file():
            raise RuntimeError("Missing attribution plot")
        result = subprocess.check_output([sys.executable, str(ROOT / "tools/analyze_scores.py"),
                                          str(run / "scores.json")], text=True)
        scores = json.loads(result)
        report = json.loads((run / "metrics.json").read_text())
        for key in ("accuracy", "roc_auc"):
            if not math.isclose(scores[key], report[key]):
                raise RuntimeError(f"Offline {key} differs from evaluator")


if __name__ == "__main__":
    main()
