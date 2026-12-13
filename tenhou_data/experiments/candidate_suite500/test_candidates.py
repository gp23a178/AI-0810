"""Behavioral tests for public summaries, transformations, losses and independent heads."""
import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tensorflow as tf
import features
from features import WIDTH,ROOT,OUT,summaries,COLOR_FEATURE_INDICES,COLOR_TILE_INDICES
from models import build_joint,base_views,build_base,CumulativeAuxiliaryLoss,build_calibration_joint,calibration_head
from prepare import CANDIDATES
import test_pifw_discard_sequence as fixtures
from pifw_tehai_yosoku import encode_observation

class CandidateTests(unittest.TestCase):
    def fixture(self):
        f=fixtures.DiscardSequenceTests();f.setUp()
        counts=np.asarray(encode_observation(f.observation,'counts')[0],np.float32)
        return tf.constant(np.pad(counts,((0,0),(0,WIDTH-390))))

    def test_history_prefix_and_public_timing(self):
        reach=[None]*4;meld=[(0,None)]*4
        first=summaries([[1,-2,-3],[],[],[]],[0]*4,[0]*4,reach,meld)
        self.assertEqual(first[0][0],1);self.assertEqual(first[0][34:39],[1,2,1,1,3])
        frozen=list(first[0])
        second=summaries([[1,-2,-3,4],[],[],[]],[1,0,0,0],[0]*4,reach,meld)
        self.assertEqual(second[0][3],1);self.assertEqual(first[0],frozen)
        self.assertEqual(second[0][34],4);self.assertEqual(second[0][39],4)

    def test_suit_transform_preserves_constraints_and_inverts(self):
        x=self.fixture().numpy()
        for xi,yi in zip(COLOR_FEATURE_INDICES,COLOR_TILE_INDICES):
            transformed=x[:,xi]
            np.testing.assert_array_equal(transformed[:,np.argsort(xi)],x)
            remaining=x[:,-(WIDTH-390)-35:-(WIDTH-390)-1]
            np.testing.assert_array_equal(transformed[:,355:389],remaining[:,yi])
            self.assertEqual(set(yi.tolist()),set(range(34)))

    def test_history_state_resets_at_each_round(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'g.csv';m=Path(td)/'g.meta.csv'
            names=['round','honba']+[f'p{s}_is_reach' for s in range(4)]+[f'p{s}_disc_{i}' for s in range(4) for i in range(1,25)]
            first=dict.fromkeys(names,0);first.update(round=0,honba=0,p0_is_reach=1)
            for i in range(1,13):first[f'p0_disc_{i}']=1
            second=dict.fromkeys(names,0);second['round']=1
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows([first,second])
            with m.open('w',newline='') as f:
                names=[f'p{s}_meld_count' for s in range(4)];w=csv.DictWriter(f,fieldnames=names);w.writeheader()
                w.writerows([dict(zip(names,[1,0,0,0])),dict.fromkeys(names,0)])
            rows=list(features.history_rows((p,m,{})))
            self.assertTrue(np.asarray(rows[:4]).any())
            self.assertFalse(np.asarray(rows[0]).any())
            self.assertEqual(rows[1][2][0],1)
            self.assertEqual(rows[2][1][0],1)
            self.assertEqual(rows[3][0][0],1)
            self.assertFalse(np.asarray(rows[4:]).any())

    def test_auxiliary_loss_uses_count_distance_and_is_finite(self):
        y=tf.zeros((1,34),tf.int32)
        near=np.zeros((1,34,5),np.float32);near[:,:,0]=.2;near[:,:,1]=.8
        far=np.zeros_like(near);far[:,:,0]=.2;far[:,:,4]=.8
        loss=CumulativeAuxiliaryLoss(.2)
        self.assertGreater(float(loss(y,far)),float(loss(y,near)))
        self.assertTrue(np.isfinite(float(loss(y,tf.one_hot(y,5)))))

    def test_multi_model_loss_has_independent_control_gradient(self):
        x=self.fixture();mean=np.zeros(WIDTH);var=np.ones(WIDTH)
        joint=build_joint(mean,var);control=base_views(joint)['control']
        standalone=build_base('control',mean,var)
        for a,b in zip(control.get_weights(),standalone.get_weights()):np.testing.assert_array_equal(a,b)
        y=tf.zeros((len(x),34),tf.int32);truth={n:y for n in CANDIDATES}
        inputs={n:x for n in ['common','rare','suit']}
        with tf.GradientTape() as tape:
            p=joint(inputs,training=False);value=joint.compute_loss(x=inputs,y=truth,y_pred=p)
        g=tape.gradient(value,control.trainable_variables)
        with tf.GradientTape() as tape:
            value=tf.keras.losses.SparseCategoricalCrossentropy()(y,standalone(x,training=False))+tf.add_n(standalone.losses)
        expected=tape.gradient(value,standalone.trainable_variables)
        for a,b in zip(g,expected):np.testing.assert_allclose(a.numpy(),b.numpy(),atol=1e-7,rtol=1e-5)
        joint.train_on_batch(inputs,truth)
        self.assertEqual(int(joint.optimizer.iterations.numpy()),1)

    def test_cached_calibration_matches_full_model(self):
        x=self.fixture();joint=build_joint(np.zeros(WIDTH),np.ones(WIDTH));bases=base_views(joint)
        full=build_calibration_joint(bases);head=calibration_head(full)
        self.assertEqual(sum(int(np.prod(v.shape)) for v in full.trainable_variables),7*196)
        self.assertEqual([id(v) for v in head.trainable_variables],[id(v) for v in full.trainable_variables])
        p=tf.stack([bases[n](x,training=False) for n in CANDIDATES],axis=1)
        cached=head([p,x],training=False);direct=full(x,training=False)
        for n in CANDIDATES:np.testing.assert_allclose(cached[n].numpy(),direct[n].numpy(),atol=1e-6,rtol=1e-5)
        truth={n:tf.zeros((len(x),34),tf.int32) for n in CANDIDATES}
        head.train_on_batch([p,x],truth)
        with tempfile.TemporaryDirectory() as td:
            file=Path(td)/'checkpoint.keras';full.save(file)
            restored=tf.keras.models.load_model(file);restored_head=calibration_head(restored)
            self.assertEqual(len(full.optimizer.variables),len(restored.optimizer.variables))
            for a,b in zip(full.optimizer.variables,restored.optimizer.variables):
                np.testing.assert_array_equal(a.numpy(),b.numpy())
            head.train_on_batch([p,x],truth);restored_head.train_on_batch([p,x],truth)
            for a,b in zip(full.get_weights(),restored.get_weights()):
                np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-5)

    def test_rare_pool_deduplicates_repeated_hands_within_game(self):
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);(tmp/'arrays').mkdir()
            (tmp/'datasets.json').write_text(json.dumps(dict(base=[dict(game_id='g',training_rows=2)])))
            x=np.zeros((8,3,WIDTH),np.uint8);y=np.zeros((8,3,34),np.uint8)
            y[:,0,0]=2;y[:,1,0]=3;y[:,2,0]=4
            with patch.object(features,'OUT',tmp):pools=features.rare_pools(x,y)
            self.assertEqual(list(map(len,pools)),[4,4,4])
            for i,rows in enumerate(pools):
                self.assertTrue(all(y.reshape(-1,34)[row].max()==i+2 for row in rows))

    def test_actual_training_dataset_routes_labels_and_augmentation(self):
        import train
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);(tmp/'arrays').mkdir()
            np.savez(tmp/'arrays/rare_pools.npz',p0=[0,3,6],p1=[1,4,7],p2=[2,5,8])
            x=np.zeros((8,3,WIDTH),np.uint8);y=np.zeros((8,3,34),np.uint8)
            ids=np.arange(24,dtype=np.uint8).reshape(8,3)
            x[:,:,-1]=ids;y[:,:,0]=ids%5
            with patch.object(train,'OUT',tmp):
                dataset=train.base_data(x,y)
                self.assertEqual(int(dataset.cardinality().numpy()),1)
                inputs,truth=next(iter(dataset.take(1)))
            self.assertEqual(set(truth),set(CANDIDATES))
            for n in ['control','rare']:
                key='rare' if n=='rare' else 'common'
                np.testing.assert_array_equal(truth[n].numpy()[:,0],inputs[key].numpy()[:,-1]%5)
            np.testing.assert_array_equal(tf.reduce_sum(truth['suit'],axis=-1).numpy(),inputs['suit'].numpy()[:,-1]%5)

    def test_ordered_backing_keeps_all_training_streams_identical(self):
        import train
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);ordered=tmp/'arrays/base_ordered';ordered.mkdir(parents=True)
            pools=[np.arange(g,192,3,dtype=np.int64) for g in range(3)]
            np.savez(tmp/'arrays/rare_pools.npz',**{f'p{i}':p for i,p in enumerate(pools)})
            x=np.zeros((64,3,WIDTH),np.uint8);y=np.zeros((64,3,34),np.uint8)
            ids=np.arange(192,dtype=np.uint8).reshape(64,3);x[:,:,-1]=ids;y[:,:,0]=ids%5
            rng=np.random.default_rng(2026120623);draws=[]
            for _ in range(4):
                which=rng.integers(0,3,128);ix=np.empty(128,np.int64)
                for g in range(3):
                    mask=which==g;ix[mask]=rng.choice(pools[g],int(mask.sum()))
                draws.extend(ix.tolist())
            np.save(ordered/'rare_x.npy',x.reshape(-1,WIDTH)[draws])
            np.save(ordered/'rare_y.npy',y.reshape(-1,34)[draws])
            order=np.random.default_rng(42).permutation(len(x))
            with patch.object(train,'OUT',tmp):
                tf.keras.utils.set_random_seed(42)
                before=list(train.base_data(x,y).as_numpy_iterator())
                tf.keras.utils.set_random_seed(42)
                after=list(train.base_data(x[order],y[order],ordered=True).as_numpy_iterator())
            self.assertEqual(len(before),len(after))
            for (a,b),(c,d) in zip(before,after):
                for name in a:np.testing.assert_array_equal(a[name],c[name])
                for name in b:np.testing.assert_array_equal(b[name],d[name])

if __name__=='__main__':unittest.main()
