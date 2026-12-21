"""Nine controlled fits; no final data or pretrained model is used."""
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from prepare import OUT,ROOT,START,DEADLINE,SEED,read,save,sha,status,load_role
from model import tf,HDPModel,loss_parts,infer

SEEDS=(2026122001,2026122002,2026122003)
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)


def build(seed,norm):
    tf.keras.utils.set_random_seed(seed)
    m=HDPModel(norm['mean'],norm['scale'])
    m(tf.zeros([1,len(norm['mean'])],tf.float32))
    return m


def variables_hash(model):
    return hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()


def export(model,path):
    module=tf.Module()
    module.variables_for_export=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,len(model.center)],tf.float32,name='public_features')])
    def serve(public_features):
        o=model(public_features,training=False)
        return dict(count_probabilities=tf.nn.softmax(o['count_logits'],-1),
                    shanten_probabilities=tf.nn.softmax(o['shanten_logits'],-1),
                    opponent_ron_probabilities=tf.nn.sigmoid(o['ron_logits']),
                    union_ron_probability=tf.nn.sigmoid(o['union_logits']))
    tf.saved_model.save(module,str(path),signatures={'serving_default':serve.get_concrete_function()})


def main():
    if (OUT/'training_complete.json').exists():
        print('Training already complete; refusing duplicate fits.',flush=True); return
    data=load_role('train')
    x=data['features'].astype(np.float32)
    mean=x.mean(0,dtype=np.float64); variance=x.var(0,dtype=np.float64)
    norm=dict(mean=mean.tolist(),scale=(1/np.sqrt(np.maximum(variance,.01))).tolist(),
              source='100 weight-update games only',features=x.shape[1],positions=len(x))
    save(OUT/'normalization.json',norm)
    protocol=dict(created_timestamp=time.time(),seed=SEED,seeds=list(SEEDS),variants=['H','D','P'],
          update_games=100,development_games=100,final_games=50,points_per_game=32,
          pretrained=False,shared_layers=[128,64],activation='relu',dropout=.1,
          optimizer='Adam',learning_rate=.001,batch_size=128,epochs=25,gradient_clip_norm=1.,
          losses={'H':'hand_CE','D':'shanten_CE + mean(opponent_ron_BCE,union_ron_BCE)',
                  'P':'D + 0.1*hand_CE'},normalization_sha256=sha(OUT/'normalization.json'),
          datasets_sha256=sha(OUT/'datasets.json'),primary_comparison='P-D',
          primary_endpoints=['nonriichi_tenpai_average_precision','legal_ron_union_average_precision'],
          uncertainty='paired whole-match bootstrap 2000 resamples; simultaneous 95% intervals for two primary AP contrasts',
          warning_fpr_budgets=[.005,.01,.02],warning_primary_fpr_budget=.01,
          target_precision=.8,target_warnings=100,
          input='390 public counts + 224 public context + 4x24x36 ordered public discard slots',
          final_labels_opened=False,production_changed=False,
          hand_indirect_ron_reference='not primary; omit before final opening if implementation/time needed for primary comparison',
          selection='fixed epoch25; common initial weights and epoch permutations; no early stopping',
          sources={p.name:sha(p) for p in OUT.glob('*.py')})
    save(OUT/'protocol.json',protocol)
    records={}; initial_by_seed={}
    for seed in SEEDS:
        for variant in ('H','D','P'):
            if DEADLINE-time.time()<900: raise RuntimeError('Less than 15min report/evaluation reserve; incomplete fits not compared.')
            path=OUT/'models'/variant/str(seed); path.mkdir(parents=True,exist_ok=True)
            if (path/'complete.json').exists():
                record=read(path/'complete.json'); records[f'{variant}_{seed}']=record
                initial_by_seed.setdefault(seed,record['initial_weights_sha256'])
                continue
            tf.keras.backend.clear_session()
            model=build(seed,norm)
            initial=variables_hash(model)
            if seed in initial_by_seed: assert initial==initial_by_seed[seed], 'Unmatched initial weights'
            initial_by_seed[seed]=initial
            optimizer=tf.keras.optimizers.Adam(.001)
            optimizer.build(model.trainable_variables)
            @tf.function(reduce_retracing=True)
            def step(features,truth):
                with tf.GradientTape() as tape:
                    parts=loss_parts(model(features,training=True),truth,variant)
                grads=tape.gradient(parts['total'],model.trainable_variables)
                pairs=[(g,v) for g,v in zip(grads,model.trainable_variables) if g is not None]
                gs,_=tf.clip_by_global_norm([g for g,v in pairs],1.)
                optimizer.apply_gradients(zip(gs,[v for g,v in pairs]))
                return parts
            tick=time.monotonic(); history=[]
            for epoch in range(25):
                order=np.random.default_rng(seed+epoch).permutation(len(x)); sums=np.zeros(4); n=0
                for start in range(0,len(x),128):
                    ix=order[start:start+128]
                    result=step(tf.constant(x[ix]),{k:tf.constant(data[k][ix]) for k in ('y','shanten','ron','union','candidates')})
                    values=np.asarray([float(result[k].numpy()) for k in ('total','hand','progress','legal')])
                    assert np.isfinite(values).all()
                    sums+=values*len(ix); n+=len(ix)
                history.append(dict(epoch=epoch+1,**dict(zip(('total','hand','progress','legal'),(sums/n).tolist()))))
                if (epoch+1)%5==0: status('training',variant=variant,seed=seed,epoch=epoch+1,loss=float(sums[0]/n))
                if DEADLINE-time.time()<750: raise RuntimeError('Evaluation reserve reached during training')
            model.save_weights(path/'final.weights.h5')
            check=infer(model,x[:3])
            export(model,path/'saved_model')
            serve=tf.saved_model.load(str(path/'saved_model')).signatures['serving_default']
            loaded=serve(public_features=tf.constant(x[:3]))
            assert np.allclose(loaded['count_probabilities'].numpy(),check['count'],atol=1e-6)
            assert np.allclose(loaded['union_ron_probability'].numpy(),check['union'],atol=1e-6)
            record=dict(variant=variant,seed=seed,parameters=model.count_params(),initial_weights_sha256=initial,
                 weights_sha256=sha(path/'final.weights.h5'),training_seconds=time.monotonic()-tick,
                 update_games=100,positions=len(x),epochs=25,optimizer_steps=int(optimizer.iterations.numpy()),
                 history=history,export_parity=True)
            save(path/'complete.json',record); records[f'{variant}_{seed}']=record
            status('trained',variant=variant,seed=seed,seconds=record['training_seconds'])
    assert len({r['parameters'] for r in records.values()})==1
    save(OUT/'training_complete.json',dict(records=records,final_labels_opened=False,
         total_training_seconds=sum(r['training_seconds'] for r in records.values()),
         initial_weights_matched=True,parameters=next(iter(records.values()))['parameters']))
    status('all_training_complete',fits=len(records))


if __name__=='__main__': main()
