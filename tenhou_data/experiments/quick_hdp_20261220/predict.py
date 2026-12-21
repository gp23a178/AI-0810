"""Development-only calibration, then frozen fresh final evaluation inputs."""
import concurrent.futures
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
import time
import numpy as np
from prepare import OUT,ROOT,OLD,SEED,START,DEADLINE,read,save,sha,status,load_role,prepare_role
from model import tf
from evaluate import fit_platt,logit,sigmoid,score_sets

SEEDS=(2026122001,2026122002,2026122003)
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)


def subset_indices(data,role):
    result=[]
    for gi,g in enumerate(read(OUT/'datasets.json')[role]):
        choices=np.flatnonzero(data['game']==gi)
        seed=int.from_bytes(hashlib.sha256(f'{SEED}:subset:{g["game_id"]}'.encode()).digest()[:8],'big')
        result.extend(np.random.default_rng(seed).choice(choices,min(32,len(choices)),replace=False).tolist())
    return np.asarray(sorted(result),np.int32)


def sidecar_one(role,game):
    path=OUT/'sidecars'/role/(game['game_id']+'.json')
    if path.exists():
        rows=read(path)
        n=read(OUT/'data'/role/(game['game_id']+'.json'))['positions']
        if len(rows)==min(32,n): return rows
    if role=='final': assert (OUT/'selection_frozen.json').exists()
    from data import extract
    a,meta=extract(game,32,True)
    with np.load(OUT/'data'/role/(game['game_id']+'.npz')) as d:
        for k in ('x','extra','y','shanten','ron','union','candidates','state_index'):
            assert np.array_equal(a[k],d[k]),f'Replay differs: {k}'
    seed=int.from_bytes(hashlib.sha256(f'{SEED}:subset:{game["game_id"]}'.encode()).digest()[:8],'big')
    selected=set(np.random.default_rng(seed).choice(len(a['x']),min(32,len(a['x'])),replace=False).tolist())
    rows={str(i):dict(request=p['request'],candidates=p['candidates'],state_index=p['state_index'])
          for i,p in enumerate(meta['records']) if i in selected}
    # Strip the actual legal-ron truth and all private oracle state from sidecars.
    assert all(set(r['request'])=={'observation','public_context'} for r in rows.values())
    save(path,rows); return rows


def sidecars(role):
    games=read(OUT/'datasets.json')[role]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(sidecar_one,role,g) for g in games]
        for i,f in enumerate(futures,1):
            f.result()
            if i%25==0: status('public_sidecars',role=role,games=i,total=len(games))


def predictions(role,data):
    directory=OUT/'predictions'/role; directory.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        for variant in ('H','D','P'):
            path=directory/f'{variant}_{seed}.npz'
            if path.exists(): continue
            if role=='final': assert (OUT/'selection_frozen.json').exists()
            model=tf.saved_model.load(str(OUT/'models'/variant/str(seed)/'saved_model'))
            fn=model.signatures['serving_default']; output={}
            tick=time.monotonic()
            for start in range(0,len(data['features']),128):
                a=fn(public_features=tf.constant(data['features'][start:start+128]))
                for k,v in a.items(): output.setdefault(k,[]).append(v.numpy())
            with path.open('wb') as f:
                np.savez_compressed(f,**{k:np.concatenate(v) for k,v in output.items()}); f.flush(); os.fsync(f.fileno())
            status('predicted',role=role,variant=variant,seed=seed,seconds=time.monotonic()-tick)


def h_samples(role,data):
    from pifw_live import sample_hands
    indices=subset_indices(data,role)
    offset=0; requests={}
    for g in read(OUT/'datasets.json')[role]:
        n=read(OUT/'data'/role/(g['game_id']+'.json'))['positions']
        for ix,row in read(OUT/'sidecars'/role/(g['game_id']+'.json')).items(): requests[offset+int(ix)]=row
        offset+=n
    assert set(indices)==set(requests)
    for seed in SEEDS:
        target=OUT/'predictions'/role/f'H128_{seed}.npz'
        if target.exists(): continue
        with np.load(OUT/'predictions'/role/f'H_{seed}.npz') as d: p=d['count_probabilities']
        unions=[]; ready=[]; secs=[]
        for j,ix in enumerate(indices):
            tick=time.perf_counter(); req=requests[int(ix)]; rng=np.random.default_rng(seed+int(ix)*129)
            expected=(p[ix]*np.arange(5)).sum(-1)
            hands=np.asarray([sample_hands(expected,data['x'][ix,-35:-1].astype(int),data['extra'][ix,:3].astype(int),rng)[0] for _ in range(128)],np.uint8)
            assert np.all(hands.sum(-1)==data['extra'][ix,None,:3])
            assert np.all(hands.sum(1)<=data['x'][ix,None,-35:-1])
            scored=score_sets(hands,req['request'],frozenset(req['candidates']))
            # Joint-sample any-opponent frequency, not a calibrated precision.
            unions.append(scored['hits'].max(1).mean(0)); ready.append(scored['ready'].mean(0)); secs.append(time.perf_counter()-tick)
            if (j+1)%50==0: status('H128_reference',role=role,seed=seed,positions=j+1,total=len(indices))
            if DEADLINE-time.time()<600: raise RuntimeError('Ten-minute report reserve reached')
        with target.open('wb') as f:
            np.savez_compressed(f,indices=indices,union=np.asarray(unions,np.float32),ready=np.asarray(ready,np.float32),seconds=np.asarray(secs)); f.flush(); os.fsync(f.fileno())


def choose_fpr(score,label,budget):
    order=np.argsort(-score,kind='stable'); s=score[order]; y=label[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    fp=np.cumsum(1-y)[ends]; allowed=np.flatnonzero(fp<=budget*max(1,(1-label).sum()))
    return float(s[ends[allowed[-1]]]) if len(allowed) else 1.000001


def choose_goal(score,label):
    order=np.argsort(-score,kind='stable'); s=score[order]; y=label[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(y)[ends]; count=ends+1; precision=tp/count
    good=np.flatnonzero((count>=100)&(precision>=.8))
    diagnostic=np.flatnonzero(count>=100)
    if len(good): ix=good[np.argmax(tp[good])]; eligible=True
    elif len(diagnostic): ix=diagnostic[np.argmax(precision[diagnostic])]; eligible=False
    else: return dict(threshold=1.000001,development_target_met=False,development_warnings=0)
    return dict(threshold=float(s[ends[ix]]),development_target_met=eligible,
                development_precision=float(precision[ix]),development_warnings=int(count[ix]))


def calibrate(data):
    selection={}; mask=data['candidates'].astype(bool); sub=subset_indices(data,'development')
    for seed in SEEDS:
        for variant in ('D','P'):
            with np.load(OUT/'predictions/development'/f'{variant}_{seed}.npz') as d: raw=d['union_ron_probability']
            for group,ix in [('full',np.arange(len(mask))),('subset',sub)]:
                y=data['union'][ix][mask[ix]].astype(float); scores=logit(raw[ix][mask[ix]])
                ab=fit_platt(scores,y); q=sigmoid(ab[0]*scores+ab[1])
                selection[f'{variant}_{seed}_{group}']=dict(platt=ab.tolist(),
                     fpr_thresholds={str(b):choose_fpr(q,y,b) for b in (.005,.01,.02)},goal=choose_goal(q,y),
                     development_candidates=len(y),development_positives=int(y.sum()))
        with np.load(OUT/'predictions/development'/f'H128_{seed}.npz') as d: raw=d['union']
        y=data['union'][sub][mask[sub]].astype(float); s=logit(raw[mask[sub]])
        ab=fit_platt(s,y); q=sigmoid(ab[0]*s+ab[1])
        selection[f'H_{seed}_subset']=dict(platt=ab.tolist(),
                fpr_thresholds={str(b):choose_fpr(q,y,b) for b in (.005,.01,.02)},goal=choose_goal(q,y),
                development_candidates=len(y),development_positives=int(y.sum()))
        selection[f'H_{seed}_full']=selection[f'H_{seed}_subset']
    save(OUT/'selection_frozen.json',dict(timestamp=time.time(),selections=selection,final_labels_opened=False,
         training_sha256=sha(OUT/'training_complete.json'),datasets_sha256=sha(OUT/'datasets.json'),
         weights={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*.weights.h5')},
         source_hashes={p.name:sha(p) for p in OUT.glob('*.py')},
         H128_reference=dict(positions_per_game=32,samples=128,all_three_seeds=True,
              sampling='existing weighted physical-copy sampler from marginal expected counts; raw unconditioned joint candidates',
              comparison='all common states for H,D,P; identical calibration/threshold procedure for each'),
         warning_selection='FPR budgets .5%,1%,2%; dev>=80% and>=100 goal else dev best precision >=100 diagnostic'))
    status('selection_frozen',final_labels_opened=False)


def main(role):
    if role=='final':
        frozen=read(OUT/'selection_frozen.json')
        for p,h in frozen['weights'].items(): assert sha(OUT/p)==h
        assert all(sha(OUT/n)==h for n,h in frozen['source_hashes'].items()),'Source changed after final freeze'
        prepare_role('final',read(OUT/'datasets.json')['final'])
    data=load_role(role)
    predictions(role,data)
    sidecars(role)
    h_samples(role,data)
    if role=='development': calibrate(data)
    else:
        save(OUT/'final_predictions_complete.json',dict(timestamp=time.time(),positions=len(data['x']),games=50,
            source_selection_sha256=sha(OUT/'selection_frozen.json')))
        status('final_predictions_complete',positions=len(data['x']))


if __name__=='__main__': main(sys.argv[1])
