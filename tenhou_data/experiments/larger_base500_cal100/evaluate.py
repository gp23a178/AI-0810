"""Paired untouched100 and previous100 evaluation; no fitting or threshold changes."""
import argparse,hashlib,importlib.util,json,os,random
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from prepare import ROOT,OUT,OLD,NAME,RAW_NAME,REFERENCE,atomic_json,model_hashes,inventory
import numpy as np
import tensorflow as tf
from pifw_moderu_seisei import load_dataset
from pifw_tehai_yosoku import HandPredictor,model_path,assign_hands
from pifw_overlap_allocation import allocate_max_expected_overlap
from pifw_research_audit import sha
from pifw_dataset_cache import preprocessing_hash
spec=importlib.util.spec_from_file_location('archive_eval_helper',ROOT/'tenhou_data/experiments/archive_holdout_100/compare.py')
metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
MODEL_NAMES=dict(context500=NAME,raw500=RAW_NAME,context200=REFERENCE,mse200='pifw_mse_high_dan_200',mse39='pifw_mse_achievement_day')

def artifact_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for name in MODEL_NAMES.values() for p in model_path(name).rglob('*')
            if p.is_file() and (p.name=='model.json' or p.suffix=='.keras' or 'saved_model' in p.parts)}

def run_game(game,role,predictors,config_hash):
    gid=game['game_id'];item=(ROOT/game['csv_path'],ROOT/game['meta_path'],game)
    x,y,events=load_dataset([item],{gid},'counts');assert len(x)==game['training_rows']*4
    ix=sorted(random.Random('4242:'+gid).sample(range(len(x)),128))
    masks=metrics.slice_masks(x);point={};native={};allocated={}
    if role=='development':
        previous=json.loads((OLD/'final/per_game'/f'{gid}.json').read_text())
        assert previous['config_hash']==json.loads((OLD/'final/evaluation_config.json').read_text())['hash']
        assert previous['positions']==len(x)//4 and previous['evaluation_case_indices']==ix
        for name,pk,ak in [('context200','context','context_overlap'),('mse200','mse200','mse200'),('mse39','mse39','mse39')]:
            point[name]=previous['point'][pk];allocated[name]=previous['allocated'][ak]
        native['context200']=previous['native']['context']
        actual=np.asarray(previous['allocated']['context_overlap']['all']['matrix']).sum(1)
        np.testing.assert_array_equal(actual,np.bincount(y[ix].ravel(),minlength=5))
    flat=x.reshape(-1,390)
    for name,predictor in predictors.items():
        outputs=[];probs=[]
        for start in range(0,len(flat),1024):
            batch=np.asarray(flat[start:start+1024],dtype=np.float32)
            if name.startswith('mse'):outputs.append(predictor.predict_features(batch))
            else:
                raw=predictor.serving(features=batch)
                outputs.append(raw['expected_counts'].numpy());probs.append(raw['count_probabilities'].numpy())
        mean=np.concatenate(outputs).reshape(y.shape)
        assert np.isfinite(mean).all() and np.all(mean>=0) and np.all(mean<=x[:,0,None,-35:-1]+1e-6)
        point[name]={s:metrics.point_stats(mean[masks[s]],y[masks[s]]) for s in metrics.SLICES}
        p=None
        if probs:
            p=np.concatenate(probs).reshape((*y.shape,5));np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            np.testing.assert_allclose(p@np.arange(5),mean,atol=1e-6,rtol=1e-5)
            native[name]=metrics.probability_stats(p,y)
        allocated[name]={s:metrics.allocation_stat() for s in metrics.SLICES}
        for j,index in enumerate(ix):
            r=x[index,0,-35:-1].astype(int).tolist();sizes=x[index,:,-1].astype(int).tolist()
            if p is None:h,_=assign_hands(mean[index],r,sizes,'joint')
            else:h,_=allocate_max_expected_overlap(p[index],r,sizes)
            assert np.array_equal(h.sum(1),sizes) and np.all(h.sum(0)<=r) and np.all(h>=0) and np.all(h<=4)
            for s in metrics.SLICES:metrics.add_allocation(allocated[name][s],h,y[index],mean[index],masks[s][index])
            if j==0:np.testing.assert_array_equal(h,predictor.allocate_features(x[index])[0])
        del mean,p,outputs,probs
    return metrics.jsonable(dict(game_id=gid,config_hash=config_hash,role=role,positions=len(x)//4,
        evaluation_case_indices=ix,point=point,native=native,allocated=allocated))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['final','development'],default='final')
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--end',type=int,default=100);a=parser.parse_args()
    assert 0<=a.start<a.end<=100 and (OUT/'calibration_completed.json').exists()
    selected=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selected['frozen_reference_hashes']
    hashes=artifact_hashes();config=dict(role=a.role,model_hashes=hashes,evaluator_sha256=sha(Path(__file__)),
        metrics_sha256=sha(ROOT/'tenhou_data/experiments/archive_holdout_100/compare.py'),
        preprocessing_hash=preprocessing_hash(),selection_sha256=sha(OUT/'selection.json'),
        cases_per_game=128,case_seed=4242,display_threshold=.35,presence_threshold=.5,
        previous_records_config_sha256=sha(OLD/'final/evaluation_config.json') if a.role=='development' else None)
    config['hash']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    directory=OUT/a.role;records=directory/'per_game';records.mkdir(parents=True,exist_ok=True)
    config_path=directory/'evaluation_config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==config
    else:atomic_json(config_path,config)
    if a.role=='final':games=json.loads((OUT/'datasets.json').read_text())['final']
    else:
        known=inventory();games=[known[g['game_id']] for g in json.loads((OLD/'selection.json').read_text())['final_test_games']]
    games=sorted(games,key=lambda g:g['game_id']);assert len(games)==100
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    active=['context500','raw500'] if a.role=='development' else list(MODEL_NAMES)
    predictors={n:HandPredictor(model_path(MODEL_NAMES[n])) for n in active}
    for predictor in predictors.values():assert not set(g['game_id'] for g in games)&set(predictor.manifest['train_game_ids'])
    for i in range(a.start,a.end):
        game=games[i];path=records/(game['game_id']+'.json')
        if path.exists():
            try:
                r=json.loads(path.read_text());assert r['config_hash']==config['hash'] and r['positions']==game['training_rows']
            except (ValueError,AssertionError):
                # Preserve interrupted records, then recompute against the exact frozen configuration.
                path.replace(path.with_suffix('.json.invalid'));r=run_game(game,a.role,predictors,config['hash']);atomic_json(path,r)
        else:r=run_game(game,a.role,predictors,config['hash']);atomic_json(path,r)
        print(a.role,i+1,'/100',game['game_id'],flush=True)
    assert artifact_hashes()==hashes and model_hashes()==selected['frozen_reference_hashes']
    atomic_json(directory/f'completed_{a.start}_{a.end}.json',dict(start=a.start,end=a.end,config_hash=config['hash']))

if __name__=='__main__':main()
