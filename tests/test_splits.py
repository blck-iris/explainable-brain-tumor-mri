import json
import tempfile
import unittest
from pathlib import Path

from content.src.splits import build_manifest, load_test, shared_test, save_scores


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "data"
        self.paths = ["no/a.jpg", "yes/b.jpg", "no/c.jpg", "yes/d.jpg"]
        self.labels = [0, 1, 0, 1]
        for name in self.paths:
            image = self.root / name
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(name.encode())
        a, b, c, d = self.files()
        self.parts = ([a], [0], [b], [1], [d, c], [1, 0])
        self.saved = build_manifest(self.root, self.parts)
        self.manifest = Path(tmp.name) / "split.json"
        self.manifest.write_text(json.dumps(self.saved))

    def files(self):
        return [str(self.root / name) for name in self.paths]

    def test_portable_order(self):
        self.assertEqual(self.saved["train"][0]["path"], "no/a.jpg")
        self.root = self.root.rename(self.root.with_name("moved"))
        files = self.files()
        result = load_test(self.manifest, self.root, (files, self.labels))
        self.assertEqual(result, ([files[3], files[2]], [1, 0]))

    def test_dataset_changes(self):
        files = self.files()
        for samples in [(files[:-1], self.labels[:-1]), (files, [1, 1, 0, 1])]:
            with self.assertRaises(ValueError):
                load_test(self.manifest, self.root, samples)
        Path(files[0]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            load_test(self.manifest, self.root, (files, self.labels))

    def test_overlap(self):
        with self.assertRaises(ValueError):
            build_manifest(self.root, self.parts[:4] + self.parts[:2])
        self.saved["test"] = self.saved["train"]
        self.manifest.write_text(json.dumps(self.saved))
        with self.assertRaises(ValueError):
            load_test(self.manifest, self.root, (self.files(), self.labels))

    def test_extra_file(self):
        self.saved["test"].pop()
        self.manifest.write_text(json.dumps(self.saved))
        with self.assertRaisesRegex(ValueError, "extra images"):
            load_test(self.manifest, self.root, (self.files(), self.labels))

    def test_ensemble_membership(self):
        second = self.manifest.with_name("other.json")
        self.saved["test"].reverse()
        second.write_text(json.dumps(self.saved))
        args = ([self.manifest, second], self.root, (self.files(), self.labels))
        self.assertEqual(shared_test(*args)[1], [1, 0])
        self.saved["test"][0], self.saved["train"][0] = self.saved["train"][0], self.saved["test"][0]
        second.write_text(json.dumps(self.saved))
        with self.assertRaisesRegex(ValueError, "membership"):
            shared_test(*args)

    def test_scores(self):
        out = self.manifest.with_name("scores.json")
        save_scores(out, [1, 0], [.51, .18])
        self.assertEqual(json.loads(out.read_text())[1], {"index": 1, "label": 0, "score": .18})
        with self.assertRaises(ValueError):
            save_scores(out, [1], [])
