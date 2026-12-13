import copy,json,math,tempfile,unittest
from pathlib import Path
import numpy as np
import evaluate as e

class FirstTurnTests(unittest.TestCase):
    def public_fixture(self):
        row={'action':str(e.ACTION_DISCARD)};meta={}
        for s in range(4):
            row[f'p{s}_is_reach']='0';meta[f'p{s}_meld_count']='0'
            for i in range(1,25):row[f'p{s}_disc_{i}']=str(s+1) if i==1 else '0'
        return row,meta

    def test_selection_uses_exact_first_discards_and_excludes_public_calls(self):
        r,m=self.public_fixture();self.assertTrue(e.eligible(r,m))
        for field,value in [('p2_disc_2','1'),('p0_disc_1','0'),('p3_is_reach','1')]:
            x=dict(r);x[field]=value;self.assertFalse(e.eligible(x,m))
        x=dict(m);x['p1_meld_count']='1';self.assertFalse(e.eligible(r,x))
        x=dict(r);x['action']='0';self.assertFalse(e.eligible(x,m))
        r['irrelevant_hidden_hand']='never inspected';self.assertTrue(e.eligible(r,m))

    def test_exact_prior_mean_mask_and_copy_probabilities(self):
        x=np.zeros((2,390));x[:,355:389]=4;x[0,355]=0;x[1,356]=1;x[:,389]=13
        p=e.public_prior(x)
        self.assertEqual(p[0,0,0],1);self.assertFalse(p[0,0,1:].any())
        self.assertFalse(p[1,1,2:].any())
        self.assertAlmostEqual(p[0,1,4],math.comb(4,4)*math.comb(128,9)/math.comb(132,13))
        np.testing.assert_allclose(p@np.arange(5),x[:,355:389]*13/x[:,355:389].sum(1)[:,None])

    def test_tie_randomization_preserves_optimal_utility_and_physics(self):
        x=np.zeros((3,390));x[:,355:389]=4;x[:,355]=0;x[:,356]=1;x[:,389]=13
        p=e.public_prior(x);mean=p@np.arange(5);r=x[0,355:389].astype(int);s=np.full(3,13)
        for strategy in e.BASELINES:
            utility=[]
            for seed in range(4):
                h=e.baseline_hands(p,mean,r,s,strategy,seed)
                np.testing.assert_array_equal(h.sum(1),s);self.assertTrue((h.sum(0)<=r).all())
                utility.append(e.model_expected_overlap(h,p) if strategy=='prior_overlap' else -np.square(h-mean).sum())
            np.testing.assert_allclose(utility,utility[0],atol=1e-8)

    def test_probability_filter_uses_tail_for_each_assigned_copy(self):
        stat=e.empty_stat(True);h=np.array([[2]+[0]*33]);y=np.array([[1]+[0]*33],np.uint8)
        p=np.zeros((1,34,5));p[:,:,0]=1;p[0,0]=[.1,.5,.4,0,0];mean=p@np.arange(5)
        e.add_hands(stat,h,y,mean,p)
        j=e.PROB_THRESHOLDS.index(.5);self.assertEqual(stat['probability_curves'][j,0],1)
        self.assertEqual(stat['probability_curves'][j,1],1)
        self.assertAlmostEqual(stat['probability_curves'][j,3],.9)

    def test_weighted_tie_repetitions_are_not_extra_observations(self):
        a=e.empty_stat(False);b=e.empty_stat(False)
        h=np.zeros((3,34),int);h[:,:13]=1;y=h.astype(np.uint8);mean=h*.5
        e.add_hands(a,h,y,mean,None)
        for _ in range(4):e.add_hands(b,h,y,mean,None,.25)
        for k in a['allocation']:np.testing.assert_array_equal(a['allocation'][k],b['allocation'][k])
        np.testing.assert_array_equal(a['expected_curves'],b['expected_curves'])

    def test_fast_features_match_existing_full_pipeline_on_real_games(self):
        from features import game_arrays
        datasets=json.loads((e.SUITE/'datasets.json').read_text())
        for role in ['development','final']:
            g=datasets[role][0];selected,_=e.selected_game(g);x,y=game_arrays(g)
            self.assertTrue(selected[e.COHORTS[0]])
            for cases in selected.values():
                for case in cases:
                    index=case['state_index']*4+case['observer']
                    np.testing.assert_array_equal(case['x'],x[index]);np.testing.assert_array_equal(case['y'],y[index])

    def test_opponent_hidden_composition_does_not_enter_observer_features(self):
        import csv
        g=json.loads((e.SUITE/'datasets.json').read_text())['final'][0]
        with (e.ROOT/g['csv_path']).open(encoding='utf-8-sig') as f,(e.ROOT/g['meta_path']).open(encoding='utf-8-sig') as mf:
            for row,meta in zip(csv.DictReader(f),csv.DictReader(mf)):
                if e.eligible(row,meta) and int(row['action'])==e.ACTION_DISCARD:break
        original=e.encode_selected(row,meta,[0])[0]
        changed=dict(row)
        for tile in range(1,38):
            changed[f'p1_hand_{tile}'],changed[f'p2_hand_{tile}']=row[f'p2_hand_{tile}'],row[f'p1_hand_{tile}']
        other=e.encode_selected(changed,meta,[0])[0]
        np.testing.assert_array_equal(original[1],other[1])
        np.testing.assert_array_equal(original[2][0],other[2][1])

if __name__=='__main__':unittest.main()
