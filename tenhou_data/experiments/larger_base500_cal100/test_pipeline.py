"""Check target/label alignment and cached/full calibration gradients."""
import unittest
import numpy as np
import tensorflow as tf
from train import data
from pifw_count_distribution import build_distribution_model
from pifw_context_calibration import PublicContextSignals
from pifw_probability_calibration import FiveClassCalibration
from pifw_tehai_yosoku import feature_names,encode_observation
from test_pifw_discard_sequence import DiscardSequenceTests

class PipelineTests(unittest.TestCase):
    def test_case_shuffle_retains_all_target_labels(self):
        x=np.zeros((9,3,390),np.uint8);y=np.zeros((9,3,34),np.uint8)
        ids=np.arange(27,dtype=np.uint8).reshape(9,3)
        x[:,:,0]=ids;y[:,:,0]=ids
        batches=list(data(x,y).as_numpy_iterator())
        xs=np.concatenate([a for a,b in batches]);ys=np.concatenate([b for a,b in batches])
        np.testing.assert_array_equal(xs[:,0],ys[:,0]);np.testing.assert_array_equal(np.sort(xs[:,0]),np.arange(27))

    def test_cached_probability_training_has_same_calibration_gradient(self):
        fixture=DiscardSequenceTests();fixture.setUp()
        rows=encode_observation(fixture.observation,'counts')[0];x=tf.constant(rows,dtype=tf.float32)
        base=build_distribution_model(np.zeros(390),np.ones(390));base.trainable=False
        signal=PublicContextSignals(feature_names('counts'));cal=FiveClassCalibration(1e-5)
        p=base(x,training=False);s=signal(x);cal([p,s])
        truth=tf.zeros((len(rows),34),tf.int32)
        loss=tf.keras.losses.SparseCategoricalCrossentropy()
        with tf.GradientTape() as tape:
            value=loss(truth,cal([base(x,training=False),signal(x)]))+tf.add_n(cal.losses)
        full=tape.gradient(value,cal.trainable_variables)
        with tf.GradientTape() as tape:
            value=loss(truth,cal([tf.stop_gradient(p),signal(x)]))+tf.add_n(cal.losses)
        cached=tape.gradient(value,cal.trainable_variables)
        self.assertEqual(sum(int(np.prod(v.shape)) for v in cal.trainable_variables),196)
        for a,b in zip(full,cached):np.testing.assert_allclose(a.numpy(),b.numpy(),atol=1e-7,rtol=1e-5)

if __name__=='__main__':unittest.main()
