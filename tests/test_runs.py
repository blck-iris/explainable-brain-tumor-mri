import json
import tempfile
import unittest
from pathlib import Path

from content.src.config import RunConfig
from content.src.splits import collect_samples


class RunTests(unittest.TestCase):
    def test_fresh_directory_and_metadata(self):
        cfg = RunConfig(experiment_name="cnn")
        self.assertEqual(cfg.out_path(), Path("runs/cnn"))
        with tempfile.TemporaryDirectory() as tmp:
            cfg.output_dir = tmp
            cfg.data.seed = 19
            cfg.start_run()
            config = cfg.out_path("config.json")
            self.assertEqual(json.loads(config.read_text())["data"]["seed"], 19)
            self.assertIn("python", json.loads(cfg.out_path("versions.json").read_text()))
            cfg.data.seed = 42
            with self.assertRaises(FileExistsError):
                cfg.start_run()
            self.assertEqual(json.loads(config.read_text())["data"]["seed"], 19)

    def test_order_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = RunConfig().data
            data.root = tmp
            for name in ("yes/z.jpg", "no/f.jpg", "yes/a.PNG", "no/a.jpeg", "no/info.txt"):
                path = Path(tmp) / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            paths, labels = collect_samples(data)
            self.assertEqual([Path(p).name for p in paths], ["a.PNG", "z.jpg", "a.jpeg", "f.jpg"])
            self.assertEqual(labels, [1, 1, 0, 0])
            legacy_paths, legacy_labels = collect_samples(data, legacy=True)
            self.assertEqual(legacy_paths[0], str(Path(tmp) / "yes/z.jpg"))
            self.assertEqual(legacy_labels[0], 1)
