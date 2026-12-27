"""Run with the experiment dependencies from content/ via python ../tests/efficiency_checks.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
from src.efficiency import SEEDS, families, folds, fit_head, paired_delta, temperature


class EfficiencyTests(unittest.TestCase):
    def test_saved_input_layers_and_gradcam(self):
        import tensorflow as tf
        from unittest.mock import patch
        from src.config import ModelConfig
        from src.models import build_model, unfreeze_backbone
        from src.gradcam import make_gradcam
        from tempfile import TemporaryDirectory
        shape = (32, 32, 3)
        sample = np.full(shape, .75, dtype=np.float32)
        for name, constructor, expected in [("efficientnetb0", "EfficientNetB0", 191.25),
                                             ("mobilenetv2", "MobileNetV2", .5),
                                             ("xception", "Xception", .5)]:
            inputs = tf.keras.Input(shape=shape)
            conv = tf.keras.layers.Conv2D(4, 3)(inputs)
            tiny = tf.keras.Model(inputs, tf.keras.layers.GlobalAveragePooling2D()(conv))
            with patch.object(tf.keras.applications, constructor, return_value=tiny):
                model = build_model(ModelConfig(name=name, native_input=True), shape)
            np.testing.assert_allclose(model.layers[1](sample[None]).numpy(), expected)
            with TemporaryDirectory() as folder:
                path = Path(folder, "test.keras")
                model.save(path)
                restored = tf.keras.models.load_model(path, compile=False)
                mask, probs = make_gradcam(restored, sample)
                np.testing.assert_allclose(probs, restored(sample[None], training=False).numpy()[0], atol=1e-6)
                self.assertTrue(np.isfinite(mask).all())
            unfreeze_backbone(model)
            self.assertTrue(tiny.trainable)

    def test_connected_components(self):
        labels = families([0, 3, 15, 255], radius=2)
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertNotEqual(labels[0], labels[3])

    def test_no_group_crossing_or_repeated_test(self):
        groups = np.repeat(np.arange(50), 2)
        for seed in SEEDS:
            seen = []
            for train, valid, test in folds(groups % 2, groups, seed):
                self.assertTrue(set(groups[train]).isdisjoint(groups[valid]))
                self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
                self.assertTrue(set(groups[valid]).isdisjoint(groups[test]))
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(len(groups))))

    def test_head_and_calibration(self):
        x = np.array([[-1., 3.], [-2., 3.], [1., 3.], [2., 3.]])
        y = np.array([0, 0, 1, 1])
        w, b = fit_head(x, y)
        np.testing.assert_array_equal(x @ w + b > 0, y)
        w2, b2 = fit_head(np.vstack([x, x]), np.tile(y, 2), 2)
        np.testing.assert_allclose(x @ w + b, x @ w2 + b2)
        self.assertEqual(temperature(x @ w + b, y), .5)

    def test_paired_bootstrap(self):
        y = np.array([0, 0, 1, 1])
        wrong = {s: {"clean": 1-y} for s in SEEDS}
        right = {s: {"clean": y} for s in SEEDS}
        self.assertEqual(paired_delta(wrong, right, y, y)["clean"]["interval"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
