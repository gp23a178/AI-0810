import itertools
import unittest
import numpy as np
from moderu_jikko import allocate_hands
from pifw_overlap_allocation import allocate_max_expected_overlap,model_expected_overlap

class OverlapTests(unittest.TestCase):
    def test_identical_means_do_not_hide_second_copy_value(self):
        p=np.zeros((1,5,5))
        p[0,0,[0,2]]=.5; p[0,1,1]=1
        p[0,2:,0]=2/3; p[0,2:,1]=1/3
        old=allocate_hands(p@np.arange(5),[2,1,1,1,1],[3])
        new,unknown=allocate_max_expected_overlap(p,[2,1,1,1,1],[3])
        np.testing.assert_array_equal(new,[[2,1,0,0,0]])
        self.assertGreater(model_expected_overlap(new,p),model_expected_overlap(old,p))
        self.assertAlmostEqual(model_expected_overlap(new,p),2.)

    def test_matches_exhaustive_optimum_on_small_problems(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            p=np.zeros((2,3,5));p[:,:,:3]=rng.dirichlet(np.ones(3),size=(2,3))
            hands,_=allocate_max_expected_overlap(p,[2,2,2],[2,2])
            choices=[np.array(v) for v in itertools.product(range(3),repeat=3) if sum(v)==2]
            best=max(model_expected_overlap(np.stack([a,b]),p) for a in choices for b in choices if np.all(a+b<=2))
            self.assertAlmostEqual(model_expected_overlap(hands,p),best,places=7)

    def test_preserves_three_player_constraints(self):
        p=np.random.default_rng(3).dirichlet(np.ones(5),size=(3,34))
        hands,unknown=allocate_max_expected_overlap(p,[4]*34,[13,10,7])
        np.testing.assert_array_equal(hands.sum(1),[13,10,7])
        self.assertTrue(np.all(hands.sum(0)<=4));self.assertTrue(np.all(unknown>=0))

    def test_standard_evaluation_uses_allocation_callback(self):
        from unittest.mock import Mock
        from pifw_moderu_seisei import evaluate
        from pifw_tehai_yosoku import encode_observation
        from test_pifw_discard_sequence import DiscardSequenceTests
        fixture=DiscardSequenceTests();fixture.setUp()
        rows,_,remaining,sizes=encode_observation(fixture.observation,'counts')
        truth=allocate_hands(np.zeros((3,34)),remaining,sizes)
        callback=Mock(return_value=(truth,np.asarray(remaining)-truth.sum(0)))
        metrics=evaluate(lambda f:np.zeros((len(f),34),dtype=np.float32),
                         np.asarray([rows]),np.asarray([truth]),42,joint_allocator=callback)
        self.assertEqual(callback.call_count,1)
        self.assertEqual(metrics['mean_matched_tiles_per_opponent']['joint'],13)

    def test_rejects_invalid_and_impossible_probabilities(self):
        p=np.zeros((1,1,5));p[:,:,0]=1
        for invalid in (p*.5,np.full_like(p,np.nan),p-1):
            with self.assertRaises(ValueError): allocate_max_expected_overlap(invalid,[1],[1])
        p[:]=0;p[:,:,2]=1
        with self.assertRaises(ValueError): allocate_max_expected_overlap(p,[1],[1])

if __name__=='__main__':unittest.main()
