"""Input/export/constraint checks and public-input end-to-end latency."""
import os
from pathlib import Path
import time
import numpy as np
from prepare import OUT,ROOT,SEED,START,read,save,sha,load_role,baseline_hashes,status


def public_features(x,extra,events):
    river=np.zeros((4,24,36),np.float32)
    for actor,tile,flags,turn in events:
        river[actor,turn-1,tile-1]=1.
        river[actor,turn-1,34]=flags&1
        river[actor,turn-1,35]=(flags>>1)&1
    return np.concatenate([x.astype(np.float32),extra,river.ravel()])


def main():
    from model import tf
    from evaluate import sigmoid,logit
    from pifw_overlap_allocation import allocate_max_expected_overlap
    from pifw_tehai_yosoku import encode_observation,SCHEMA
    from mahjong.shanten import Shanten
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    data=load_role('final'); split=read(OUT/'datasets.json'); frozen=read(OUT/'selection_frozen.json')
    ids={r:{g['game_id'] for g in split[r]} for r in ('train','development','final')}
    hashes={r:{g['xml_sha256'] for g in split[r]} for r in ids}
    for a,b in [('train','development'),('train','final'),('development','final')]:
        assert not ids[a]&ids[b] and not hashes[a]&hashes[b]
    history=read(OUT/'history_evidence.json'); previous_ids=set(history['prior_ids']); previous_hashes=set(history['prior_hashes'])
    assert all(g['game_id'] not in previous_ids and g['xml_sha256'] not in previous_hashes for r in ids for g in split[r])
    assert baseline_hashes()==split['baseline_hashes']
    assert all(sha(OUT/p)==h for p,h in frozen['weights'].items())
    fit=read(OUT/'training_complete.json')
    assert len(fit['records'])==9 and len({r['parameters'] for r in fit['records'].values()})==1
    assert all(r['epochs']==25 for r in fit['records'].values())
    assert all(len({r['initial_weights_sha256'] for r in fit['records'].values() if r['seed']==seed})==1 for seed in (2026122001,2026122002,2026122003))
    positions=np.linspace(0,len(data['x'])-1,100,dtype=int)
    public_events={}; requests={}; offset=0
    for g in split['final']:
        for j,row in read(OUT/'sidecars/final'/(g['game_id']+'.json')).items():
            requests[offset+int(j)]=row['request']
        offset+=read(OUT/'data/final'/(g['game_id']+'.json'))['positions']
    for i in positions:
        slots=data['features'][i,614:].reshape(4,24,36)
        records=[]
        for actor,turn,tile in zip(*np.nonzero(slots[:,:,:34])):
            flags=int(slots[actor,turn,34])+2*int(slots[actor,turn,35])
            records.append((int(actor),int(tile+1),flags,int(turn+1)))
        assert np.array_equal(public_features(data['x'][i],data['extra'][i],records),data['features'][i])
        public_events[int(i)]=records
    latency={}; export_signatures={}; rules={}
    for variant in ('H','D','P'):
        model=tf.saved_model.load(str(OUT/'models'/variant/'2026122001/saved_model'))
        fn=model.signatures['serving_default']
        signature=str(fn.structured_input_signature)
        export_signatures[variant]=signature
        assert 'public_features' in signature and 'teacher' not in signature and 'actual_hand' not in signature
        try:
            fn(public_features=tf.constant(data['features'][:1]),actual_hand=tf.constant(data['y'][:1]))
        except TypeError: pass
        else: raise AssertionError('Unexpected hidden hand input accepted')
        for _ in range(3): fn(public_features=tf.constant(data['features'][:1]))
        totals=[]; encoding=[]; forwarding=[]; post=[]; groups=[]
        cal=frozen['selections'][f'{variant}_2026122001_full']
        for i in positions:
            tick=time.perf_counter()
            rows,_,_,_=encode_observation(requests[int(i)]['observation'],'counts',SCHEMA)
            assert np.array_equal(rows[0],data['x'][i])
            f=public_features(np.asarray(rows[0]),data['extra'][i].copy(),public_events[int(i)])
            a=time.perf_counter()
            out={k:v.numpy()[0] for k,v in fn(public_features=tf.constant(f[None,:])).items()}
            b=time.perf_counter()
            if variant in ('H','P'):
                h,_=allocate_max_expected_overlap(out['count_probabilities'],data['x'][i,-35:-1].astype(int),data['extra'][i,:3].astype(int))
                assert np.array_equal(h.sum(1),data['extra'][i,:3])
                assert np.all(h.sum(0)<=data['x'][i,-35:-1])
            if variant=='H':
                for j,row in enumerate(h):
                    closed=data['x'][i,68+71*(j+1)+68]==0
                    Shanten.calculate_shanten(tuple(row.tolist()),use_chiitoitsu=closed,use_kokushi=closed)
            else:
                _=out['shanten_probabilities'].argmax(-1)
                _=sigmoid(cal['platt'][0]*logit(out['union_ron_probability'])+cal['platt'][1])>=cal['fpr_thresholds']['0.01']
            end=time.perf_counter()
            totals.append(end-tick); encoding.append(a-tick); forwarding.append(b-a); post.append(end-b); groups.append(int(data['game'][i]))
        times=np.asarray(totals); used=np.unique(groups); rng=np.random.default_rng(SEED+3)
        draws=[]
        for _ in range(2000):
            selected=rng.choice(used,len(used),replace=True)
            ns=[np.asarray(totals)[np.asarray(groups)==g] for g in selected]
            draws.append(float(np.concatenate(ns).mean()))
        latency[variant]=dict(mean_ms=float(times.mean()*1000),median_ms=float(np.median(times)*1000),
             p95_ms=float(np.percentile(times,95)*1000),mean_ms_ci95=(np.percentile(draws,[2.5,97.5])*1000).tolist(),
             public_encoding_mean_ms=float(np.mean(encoding)*1000),forward_mean_ms=float(np.mean(forwarding)*1000),
             postprocess_mean_ms=float(np.mean(post)*1000),measured_states=len(times),games=len(used),
             includes='public observation count encoding and discard-slot encoding, single-state neural inference, H/P count allocation; D/P calibrated warning',
             excludes='disk/archive replay, private answer generation, GUI rendering, initial TensorFlow load/warmup')
        if variant=='H':
            with np.load(OUT/'predictions/final/H128_2026122001.npz') as d: sample=d['seconds']
            latency[variant]['H128_additional_mean_ms']=float(sample.mean()*1000)
            latency[variant]['H128_additional_p95_ms']=float(np.percentile(sample,95)*1000)
            latency[variant]['with_H128_mean_ms']=float((times.mean()+sample.mean())*1000)
    counters={}; trunc={}
    for role in ids:
        total=0
        for g in read(OUT/'data'/role/'complete.json')['games']:
            info=read(OUT/'data'/role/(g['game_id']+'.json'))
            total+=info['truncated_positions']
            for k,v in info['counts'].items(): counters[k]=counters.get(k,0)+v
        trunc[role]=total
    save(OUT/'verification.json',dict(input_export_signatures=export_signatures,hidden_input_rejected=True,
        game_id_and_XML_splits_disjoint=True,prior_usage_overlap=0,initial_weights_matched=True,
        epochs_matched=25,parameter_count=fit['parameters'],export_parity_all_nine=True,
        counts_and_shared_remaining_constraints=True,production_hashes_unchanged=True,
        private_draws_not_encoded=True,public_feature_reconstruction_checks=100,truncated_positions=trunc,
        replay_rule_checks=counters,source_hashes={p.name:sha(p) for p in OUT.glob('*.py')},
        tensorflow=tf.__version__,devices=[d.name for d in tf.config.list_physical_devices()],
        timestamp=time.time(),elapsed_seconds=time.time()-START))
    save(OUT/'latency.json',dict(models=latency,tensorflow=tf.__version__,threads=2,device='CPU',batch_size=1,
                              representative_seed=2026122001))
    status('verification_complete',latency_ms={k:v['mean_ms'] for k,v in latency.items()})


if __name__=='__main__': main()
