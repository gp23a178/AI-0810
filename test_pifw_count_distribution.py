import math
import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from pifw_count_distribution import TileCountDistribution, build_distribution_model, expected_counts

class DistributionTests(unittest.TestCase):
    def test_prior_matches_exact_hypergeometric_and_mean(self):
        features=np.zeros((2,390),dtype=np.float32)
        features[:,-35:-1]=4
        features[0,-35:-31]=[0,1,2,3]
        features[:,-1]=13
        p=TileCountDistribution()([tf.constant(features),tf.zeros((2,170))]).numpy()
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        for batch in range(2):
            total=int(features[batch,-35:-1].sum())
            for tile,remaining in enumerate(features[batch,-35:-1].astype(int)):
                truth=[math.comb(remaining,k)*math.comb(total-remaining,13-k)/math.comb(total,13)
                       if k<=remaining else 0 for k in range(5)]
                np.testing.assert_allclose(p[batch,tile],truth,atol=2e-5)
        np.testing.assert_allclose(expected_counts(p),features[:,-35:-1]*13/features[:,-35:-1].sum(1)[:,None],atol=3e-5)
        self.assertEqual(float(p[0,0,0]),1.)

    def test_mask_size_gradient_and_serialization(self):
        f=np.zeros((4,390),dtype=np.float32); f[:,-35:-1]=4; f[:,-1]=1
        model=build_distribution_model(np.zeros(390),np.ones(390))
        p=model(f).numpy()
        self.assertTrue(np.all(p[:,:,2:]==0))
        labels=np.zeros((4,34),dtype=np.uint8); labels[:,0]=1
        metrics=model.train_on_batch(f,labels,return_dict=True)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.keras'; model.save(path)
            loaded=tf.keras.models.load_model(path)
            np.testing.assert_allclose(model(f).numpy(),loaded(f).numpy(),atol=1e-6)

if __name__=='__main__': unittest.main()
