import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from pifw_tehai_yosoku import feature_names,discard_pattern_features
from pifw_count_distribution import build_distribution_model
from pifw_probability_calibration import PublicDiscardSignals,build_calibrated_model,weights_digest,frozen_base

class CalibrationTests(unittest.TestCase):
    def test_signals_match_existing_numpy_definition(self):
        names=feature_names('counts');rng=np.random.default_rng(42)
        rows=rng.integers(0,4,(10,len(names))).astype(np.float32)
        start=names.index('target_relative_1');rows[:,start:start+3]=0
        rows[np.arange(10),start+np.arange(10)%3]=1
        np.testing.assert_allclose(PublicDiscardSignals(names)(rows).numpy(),discard_pattern_features(rows,names),atol=1e-6)

    def test_zero_initialization_freezing_support_and_serialization(self):
        names=feature_names('counts');base=build_distribution_model(np.zeros(390),np.ones(390))
        rows=np.zeros((3,390),dtype=np.float32);rows[:,-35:-1]=4;rows[:, -35]=0;rows[:,-1]=1
        target=names.index('target_relative_1');rows[np.arange(3),target+np.arange(3)]=1
        model=build_calibrated_model(base,names)
        initial=base(rows,training=False).numpy()
        np.testing.assert_allclose(model(rows,training=True).numpy(),initial,atol=1e-6)
        self.assertEqual(sum(int(np.prod(v.shape)) for v in model.trainable_variables),28)
        before=weights_digest(base)
        labels=np.zeros((3,34),dtype=np.uint8);labels[:,1]=1
        result=model.train_on_batch(rows,labels,return_dict=True)
        self.assertTrue(all(np.isfinite(v) for v in result.values()))
        self.assertEqual(weights_digest(base),before)
        p=model(rows).numpy();np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        self.assertTrue(np.all(p[:,:,2:]==0));self.assertTrue(np.all(p[:,0,1:]==0))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cal.keras';model.save(path);loaded=tf.keras.models.load_model(path)
            np.testing.assert_allclose(p,loaded(rows).numpy(),atol=1e-6)
            self.assertEqual(weights_digest(frozen_base(loaded)),before)

    def test_cached_head_step_matches_full_model_step(self):
        from pifw_calibration_cache import head_training_model
        names=feature_names('counts')
        first=build_calibrated_model(build_distribution_model(np.zeros(390),np.ones(390)),names)
        rows=np.zeros((3,390),dtype=np.float32);rows[:,-35:-1]=4;rows[:,-1]=1
        target=names.index('target_relative_1');rows[np.arange(3),target+np.arange(3)]=1
        labels=np.zeros((3,34),dtype=np.uint8);labels[:,0]=1
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'full.keras';first.save(path);second=tf.keras.models.load_model(path)
            head=head_training_model(first)
            probability=frozen_base(first)(rows,training=False).numpy()
            signals=first.get_layer('public_discard_signals')(rows).numpy()
            a=head.train_on_batch([probability,signals],labels,return_dict=True)
            b=second.train_on_batch(rows,labels,return_dict=True)
            self.assertAlmostEqual(float(a['loss']),float(b['loss']),places=5)
            for x,y in zip(first.get_weights(),second.get_weights()):np.testing.assert_allclose(x,y,atol=1e-6)
            first.save(path);restored=tf.keras.models.load_model(path)
            self.assertEqual(int(restored.optimizer.iterations.numpy()),1)
            np.testing.assert_allclose(first(rows).numpy(),restored(rows).numpy(),atol=1e-6)

if __name__=='__main__':unittest.main()
