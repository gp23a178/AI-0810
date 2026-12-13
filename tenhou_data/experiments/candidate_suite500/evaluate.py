"""Paired evaluation of isolated research models on identical observer cases."""
import argparse,hashlib,importlib.util,json,os,random
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from features import ROOT,OUT,WIDTH,game_arrays,save,sha
from prepare import CANDIDATES,NAMES,model_hashes,PREVIOUS
from artifacts import path,completed
from pifw_tehai_yosoku import HandPredictor,model_path,assign_hands
from pifw_overlap_allocation import allocate_max_expected_overlap
spec=importlib.util.spec_from_file_location('archive_metrics',ROOT/'tenhou_data/experiments/archive_holdout_100/compare.py')
metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
REFERENCES=dict(mse39=NAMES[0],mse200=NAMES[1],previous200=NAMES[2],previous500=NAMES[3])
RESEARCH=list(CANDIDATES)+['ensemble']

def artifact_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for name in RESEARCH for p in path('calibrated',name).rglob('*') if p.is_file()}

def run_game(game,role,predictors,references,config_hash):
    x,y=game_arrays(game);counts=x[:,:,:390];flat=x.reshape(-1,WIDTH)
    masks=metrics.slice_masks(counts)
    indices=sorted(random.Random('4242:'+game['game_id']).sample(range(len(x)),128))
    point={};native={};allocated={}
    if role=='development':
        old=json.loads((PREVIOUS/'final/per_game'/(game['game_id']+'.json')).read_text())
        assert old['config_hash']==json.loads((PREVIOUS/'final/evaluation_config.json').read_text())['hash']
        assert old['positions']==game['training_rows'] and old['evaluation_case_indices']==indices
        for n,k in [('mse39','mse39'),('mse200','mse200'),('previous200','context200'),('previous500','context500')]:
            point[n]=old['point'][k];allocated[n]=old['allocated'][k]
            if k in old['native']:native[n]=old['native'][k]
        np.testing.assert_array_equal(np.bincount(y[indices].ravel(),minlength=5),
            np.asarray(old['allocated']['context500']['all']['matrix']).sum(1))
        np.testing.assert_array_equal(np.bincount(y.ravel(),minlength=5),old['native']['context500']['actual_counts'])
    for name,predictor in {**predictors,**references}.items():
        categorical=name not in ['mse39','mse200'];means=[];probabilities=[]
        for start in range(0,len(flat),1024):
            a=np.asarray(flat[start:start+1024],np.float32)
            if name in REFERENCES:a=a[:,:390]
            if categorical:
                output=predictor(features=a) if name in predictors else predictor.serving(features=a)
                means.append(output['expected_counts'].numpy());probabilities.append(output['count_probabilities'].numpy())
            else:means.append(predictor.predict_features(a))
        mean=np.concatenate(means).reshape(y.shape)
        assert np.isfinite(mean).all() and np.all(mean>=0) and np.all(mean<=counts[:,0,None,-35:-1]+1e-6)
        point[name]={s:metrics.point_stats(mean[masks[s]],y[masks[s]]) for s in metrics.SLICES}
        p=None
        if categorical:
            p=np.concatenate(probabilities).reshape((*y.shape,5));np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            np.testing.assert_allclose(p@np.arange(5),mean,atol=1e-6,rtol=1e-5)
            native[name]=metrics.probability_stats(p,y)
        allocated[name]={s:metrics.allocation_stat() for s in metrics.SLICES}
        for index in indices:
            r=counts[index,0,-35:-1].astype(int).tolist();sizes=counts[index,:,-1].astype(int).tolist()
            if p is None:h,_=assign_hands(mean[index],r,sizes,'joint')
            else:h,_=allocate_max_expected_overlap(p[index],r,sizes)
            assert np.array_equal(h.sum(1),sizes) and np.all(h.sum(0)<=r) and np.all(h>=0) and np.all(h<=4)
            for s in metrics.SLICES:metrics.add_allocation(allocated[name][s],h,y[index],mean[index],masks[s][index])
        del p,mean,means,probabilities
    return metrics.jsonable(dict(game_id=game['game_id'],role=role,config_hash=config_hash,
        positions=game['training_rows'],evaluation_case_indices=indices,point=point,native=native,allocated=allocated))

def main():
    a=argparse.ArgumentParser();a.add_argument('--role',choices=['development','final'],default='final')
    a.add_argument('--start',type=int,default=0);a.add_argument('--end',type=int,default=100);args=a.parse_args()
    assert 0<=args.start<args.end<=100
    selection=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selection['reference_hashes']
    assert all(completed('calibrated',n) for n in RESEARCH)
    hashes=artifact_hashes()
    config=dict(role=args.role,research_model_hashes=hashes,reference_hashes=selection['reference_hashes'],
        selection_sha256=sha(OUT/'selection.json'),evaluator_sha256=sha(__file__),features_sha256=sha(OUT/'features.py'),
        helper_sha256=sha(ROOT/'tenhou_data/experiments/archive_holdout_100/compare.py'),
        cases_per_game=128,case_seed=4242,display_threshold=.35,presence_threshold=.5,
        cached_reference_config=sha(PREVIOUS/'final/evaluation_config.json') if args.role=='development' else None)
    config['hash']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    directory=OUT/args.role;records=directory/'per_game';records.mkdir(parents=True,exist_ok=True)
    target=directory/'evaluation_config.json'
    if target.exists():assert json.loads(target.read_text())==config
    else:save(target,config)
    games=sorted(json.loads((OUT/'datasets.json').read_text())[args.role],key=lambda g:g['game_id'])
    assert len(games)==100
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    modules={n:tf.saved_model.load(str(path('calibrated',n)/'saved_model')) for n in RESEARCH}
    predictors={n:m.signatures['serving_default'] for n,m in modules.items()}
    references={n:HandPredictor(model_path(m)) for n,m in REFERENCES.items()} if args.role=='final' else {}
    for i in range(args.start,args.end):
        game=games[i];target=records/(game['game_id']+'.json')
        if target.exists():
            try:
                record=json.loads(target.read_text());assert record['config_hash']==config['hash']
                assert record['positions']==game['training_rows'] and len(record['evaluation_case_indices'])==128
            except (ValueError,AssertionError):
                target.replace(target.with_suffix('.json.invalid'))
                record=run_game(game,args.role,predictors,references,config['hash']);save(target,record)
        else:
            record=run_game(game,args.role,predictors,references,config['hash']);save(target,record)
        print(args.role,i+1,'/100',game['game_id'],flush=True)
    assert artifact_hashes()==hashes and model_hashes()==selection['reference_hashes']
    save(directory/f'completed_{args.start}_{args.end}.json',dict(config_hash=config['hash'],start=args.start,end=args.end))

if __name__=='__main__':main()
