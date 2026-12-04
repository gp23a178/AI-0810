import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from pifw_tehai_yosoku import feature_names
from pifw_count_distribution import build_distribution_model
from pifw_probability_calibration import PublicDiscardSignals, frozen_base, weights_digest
from pifw_context_calibration import PublicContextSignals, build_pair, cached_pair_head


class ContextCalibrationTests(unittest.TestCase):
    def rows(self):
        names = feature_names('counts')
        x = np.zeros((3, 390), dtype=np.float32)
        x[:, -35:-1] = 4
        x[:, -1] = [13, 10, 7]
        x[np.arange(3), names.index('target_relative_1')+np.arange(3)] = 1
        for i in range(3):
            x[i, names.index(f'seat{i+1}_river_1')] = i
            x[i, names.index(f'seat{i+1}_riichi')] = i == 0
            x[i, names.index(f'seat{i+1}_meld_count')] = i
        return names, x

    def test_signals_use_target_seat_and_preserve_original(self):
        names, x = self.rows()
        f = PublicContextSignals(names)(x).numpy()
        self.assertEqual(f.shape, (3, 34, 48))
        np.testing.assert_allclose(f[:, :, :6], PublicDiscardSignals(names)(x).numpy())
        np.testing.assert_array_equal(f[:, 0, 6], [1, 0, 0])
        np.testing.assert_allclose(f[:, 0, 7], [0, .25, .5])
        np.testing.assert_allclose(f[:, 0, 8], np.array([13, 10, 7])/14)
        np.testing.assert_allclose(f[:, 0, 9], np.array([0, 1, 2])/24)
        np.testing.assert_allclose(f[:, :, 12:].reshape(3, 34, 6, 6), f[:, :, :6, None]*f[:, :, None, 6:12])

    def test_identity_support_freezing_and_reload(self):
        names, x = self.rows()
        x[:, -35] = 0
        base = build_distribution_model(np.zeros(390), np.ones(390))
        pair = build_pair(base, names)
        before = weights_digest(base)
        for output in pair(x).values():
            np.testing.assert_allclose(output.numpy(), base(x).numpy(), atol=1e-6)
        self.assertEqual(sum(int(np.prod(v.shape)) for v in pair.trainable_variables), 224)
        truth = np.zeros((3, 34), dtype=np.uint8); truth[:, 1] = 1
        pair.train_on_batch(x, dict(control=truth, context=truth))
        self.assertEqual(before, weights_digest(base))
        with tempfile.TemporaryDirectory() as d:
            for kind, parameters in [('control', 28), ('context', 196)]:
                view = tf.keras.Model(pair.input, pair.output[kind])
                self.assertEqual(sum(int(np.prod(v.shape)) for v in view.trainable_variables), parameters)
                view_path = Path(d)/(kind+'.keras'); view.save(view_path)
                restored_view = tf.keras.models.load_model(view_path, compile=False)
                np.testing.assert_allclose(restored_view(x).numpy(), pair(x)[kind].numpy(), atol=1e-6)
            path = Path(d)/'pair.keras'; pair.save(path)
            restored = tf.keras.models.load_model(path)
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 1)
            self.assertEqual(before, weights_digest(frozen_base(restored)))
            for key, value in restored(x).items():
                p = value.numpy(); np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
                self.assertTrue(np.all(p[:, 0, 1:] == 0))
                np.testing.assert_allclose(p, pair(x)[key].numpy(), atol=1e-6)

    def test_cached_update_matches_full_pair_update(self):
        from pifw_probability_calibration import build_calibrated_model
        names, x = self.rows()
        first = build_pair(build_distribution_model(np.zeros(390), np.ones(390)), names)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'pair.keras'; first.save(path)
            second = tf.keras.models.load_model(path)
            p = frozen_base(first)(x, training=False).numpy()
            f = first.get_layer('public_context_signals')(x).numpy()
            y = np.zeros((3, 34), dtype=np.uint8); y[:, 2] = 1
            standalone = build_calibrated_model(frozen_base(first), names)
            cached_pair_head(first).train_on_batch([p, f[:, :, :12]], dict(control=y, context=y))
            second.train_on_batch(x, dict(control=y, context=y))
            standalone.train_on_batch(x, y)
            for a, b in zip(first.get_layer('control_calibration').get_weights(),
                            standalone.get_layer('five_class_calibration').get_weights()):
                np.testing.assert_allclose(a, b, atol=1e-6)
            for a, b in zip(first.get_weights(), second.get_weights()):
                np.testing.assert_allclose(a, b, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
