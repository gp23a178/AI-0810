"""Read-only first-discard audit. No fitting, production edits or large caches."""
import argparse,csv,hashlib,json,math,os,sys
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
SUITE=ROOT/'tenhou_data/experiments/candidate_suite500'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(SUITE))
from features import WIDTH,summaries,sha,save,discard_file_cache
from prepare import model_hashes,NAMES
from pifw_moderu_seisei import RED_BASE,tenhou_tiles
from pifw_tehai_yosoku import SCHEMA,encode_observation,tile_counts,model_path,assign_hands
from pifw_overlap_allocation import allocate_max_expected_overlap,tail_probabilities,model_expected_overlap
from paifu_csv_henkan import ACTION_DRAW,ACTION_DISCARD

RESEARCH=['control','history','tail','wide','rare','suit','history_tail','ensemble']
REFERENCES=dict(zip(['mse39','mse200','previous200','previous500'],NAMES))
LEARNED=list(REFERENCES)+RESEARCH
BASELINES=['prior_joint','prior_overlap']
METHODS=BASELINES+LEARNED
COHORTS=['after_first_discards','observer_next_draw']
RAW_THRESHOLDS=[0.,.35,.4,.45,.5,.55,.6,.7,.8,.9,1.,1.5]
PROB_THRESHOLDS=[0.,.35,.4,.45,.5,.55,.6,.7,.8,.9]
WHOLE_THRESHOLDS=[0.,.35,.4,.425,.45,.475,.5,.55,.6,.7]
TIE_REPETITIONS=4

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def write(path,value):save(path,plain(value))

def eligible(row,meta):
    """Only public fields decide eligibility; hand types are never inspected."""
    return (int(row['action']) in (ACTION_DISCARD,ACTION_DRAW)
        and all(int(row[f'p{s}_disc_1'])!=0 and
            all(int(row[f'p{s}_disc_{i}'])==0 for i in range(2,25)) and
            not int(row[f'p{s}_is_reach']) and not int(meta[f'p{s}_meld_count'])
            for s in range(4)))

def encode_selected(row,meta,observers):
    hands=[tenhou_tiles(lambda t:row[f'p{s}_hand_{t}']) for s in range(4)]
    sizes=[len(h) for h in hands]
    histories=[[(1 if (v:=int(row[f'p{s}_disc_{i}']))>0 else -1)*RED_BASE.get(abs(v),abs(v))
                for i in range(1,25) if int(row[f'p{s}_disc_{i}'])] for s in range(4)]
    rivers=[[abs(t) for i,t in enumerate(histories[s],1) if not int(meta[f'p{s}_disc_called_{i}'])] for s in range(4)]
    melds=[int(meta[f'p{s}_meld_count']) for s in range(4)]
    riichi=[int(row[f'p{s}_is_reach']) for s in range(4)]
    public=dict(schema=SCHEMA,rivers=rivers,meld_counts=melds,riichi=riichi,concealed_sizes=sizes,
        meld_tiles=[tenhou_tiles(lambda t:row[f'p{s}_meld_{t}']) for s in range(4)],
        dora_indicators=[RED_BASE.get(t,t) for i in range(1,6) if (t:=int(row[f'dora_{i}']))])
    aux=summaries(histories,riichi,melds,[None]*4,[(0,None)]*4)
    labels=[tile_counts(h) for h in hands];result=[]
    for observer in observers:
        # Only observer's hand and publicly known concealed SIZES enter the encoder.
        observation=dict(public,observer=observer,own_hand=hands[observer])
        x,targets,r,ss=encode_observation(observation,'counts')
        y=np.asarray([labels[s] for s in targets],np.uint8)
        h=[aux[s] for s in targets]
        features=np.concatenate([np.asarray(x,np.uint8),np.asarray(h,np.uint8)],axis=-1)
        assert features.shape==(3,WIDTH) and np.array_equal(y.sum(1),ss)
        assert np.all(y.sum(0)<=r)
        result.append((observer,features,y))
    return result

def selected_game(game):
    chosen={c:[] for c in COHORTS};seen={c:set() for c in COHORTS};rounds=set();rows=0
    cp=ROOT/game['csv_path'];mp=ROOT/game['meta_path']
    with cp.open(encoding='utf-8-sig',newline='') as f,mp.open(encoding='utf-8-sig',newline='') as mf:
        for index,pair in enumerate(zip_longest(csv.DictReader(f),csv.DictReader(mf))):
            row,meta=pair;assert row is not None and meta is not None
            assert int(meta['state_index'])==index
            rows+=1;key=(int(row['round']),int(row['honba']));rounds.add(key)
            if not eligible(row,meta):continue
            action=int(row['action']);actor=int(row['actor'])
            cohort=COHORTS[0] if action==ACTION_DISCARD else COHORTS[1]
            if key in seen[cohort]:continue
            if cohort==COHORTS[1] and key not in seen[COHORTS[0]]:continue
            observers=range(4) if action==ACTION_DISCARD else [actor]
            encoded=encode_selected(row,meta,observers)
            for observer,x,y in encoded:
                assert np.all(x[:,389]==13)
                assert int(x[0,:34].sum())==(13 if action==ACTION_DISCARD else 14)
                chosen[cohort].append(dict(state_index=index,round=key[0],honba=key[1],observer=observer,
                    actor=actor,x=x,y=y))
            seen[cohort].add(key)
    assert rows==game['training_rows']
    discard_file_cache(cp);discard_file_cache(mp)
    return chosen,dict(total_rounds=len(rounds),selected_rounds={c:len(s) for c,s in seen.items()},source_rows=rows)

@lru_cache(maxsize=128)
def prior_lookup(total,size):
    assert 0<=size<=total
    table=np.zeros((5,5),np.float64);den=math.comb(total,size)
    for r in range(5):
        for k in range(5):
            if k<=r and k<=size and 0<=size-k<=total-r:
                table[r,k]=math.comb(r,k)*math.comb(total-r,size-k)/den
    return table

def public_prior(x):
    """Uniform physical hidden tiles, conditional on visible copies and known hand size."""
    x=np.asarray(x);r=x[:,355:389].astype(int);sizes=x[:,389].astype(int)
    result=np.empty((len(x),34,5),np.float64)
    for i,(rr,h) in enumerate(zip(r,sizes)):
        result[i]=prior_lookup(int(rr.sum()),int(h))[rr]
    np.testing.assert_allclose(result.sum(-1),1,atol=1e-12)
    np.testing.assert_allclose(result@np.arange(5),r*sizes[:,None]/r.sum(1)[:,None],atol=1e-12)
    return result

def baseline_hands(p,mean,r,sizes,strategy,seed):
    rng=np.random.default_rng(seed);seats=rng.permutation(3);tiles=rng.permutation(34)
    if strategy=='prior_overlap':
        a,_=allocate_max_expected_overlap(p[seats][:,tiles],np.asarray(r)[tiles],np.asarray(sizes)[seats])
    else:
        a,_=assign_hands(mean[seats][:,tiles],np.asarray(r)[tiles],np.asarray(sizes)[seats],'joint')
    result=np.zeros((3,34),int);result[np.ix_(seats,tiles)]=a
    return result

def empty_stat(categorical):
    return dict(point=dict(n=0.,absolute=0.,squared=0.,tp=0.,fp=0.,fn=0.),
        allocation=dict(targets=0.,matched=0.,actual_tiles=0.,hits=0.,shown=0.,exact_hands=0.,matrix=np.zeros((5,5))),
        native=(dict(n=0.,nll_sum=0.,brier_sum=0.,actual_counts=np.zeros(5),class_nll_sum=np.zeros(5)) if categorical else None),
        expected_curves=np.zeros((len(RAW_THRESHOLDS),3)),
        probability_curves=(np.zeros((len(PROB_THRESHOLDS),4)) if categorical else None),
        whole_curves=(np.zeros((len(WHOLE_THRESHOLDS),4)) if categorical else None),
        copy_reliability=(np.zeros((20,3)) if categorical else None),tie_matches=np.zeros(TIE_REPETITIONS))

def add_point(stat,mean,p,y):
    a=stat['point'];e=mean-y
    a['n']+=y.size;a['absolute']+=np.abs(e).sum();a['squared']+=(e*e).sum()
    positive=mean>=.5;actual=y>0
    a['tp']+=(positive&actual).sum();a['fp']+=(positive&~actual).sum();a['fn']+=(~positive&actual).sum()
    if p is not None:
        p=p.reshape(-1,5);truth=y.ravel();chosen=p[np.arange(len(p)),truth]
        n=stat['native'];loss=-np.log(np.maximum(chosen,1e-30))
        n['n']+=len(p);n['nll_sum']+=loss.sum();n['brier_sum']+=(np.sum(p*p,-1)-2*chosen+1).sum()
        n['actual_counts']+=np.bincount(truth,minlength=5);n['class_nll_sum']+=np.bincount(truth,weights=loss,minlength=5)

def add_hands(stat,h,y,mean,p,weight=1.):
    a=stat['allocation'];a['targets']+=weight*len(y)
    hits=np.minimum(h,y);a['matched']+=weight*hits.sum();a['actual_tiles']+=weight*y.sum()
    shown=np.where(mean>=.35,h,0)
    a['hits']+=weight*np.minimum(shown,y).sum();a['shown']+=weight*shown.sum()
    a['exact_hands']+=weight*np.all(h==y,axis=1).sum()
    a['matrix']+=weight*np.bincount((y.astype(int)*5+h).ravel(),minlength=25).reshape(5,5)
    for j,threshold in enumerate(RAW_THRESHOLDS):
        display=np.where(mean>=threshold,h,0)
        stat['expected_curves'][j]+=weight*np.asarray([display.sum(),np.minimum(display,y).sum(),(display.sum(1)>0).sum()])
    if p is None:return
    tails=tail_probabilities(p);k=np.arange(1,5)[None,None,:]
    included=k<=h[:,:,None];correct=k<=y[:,:,None]
    q=tails[included];t=correct[included]
    bins=np.minimum((q*20).astype(int),19)
    stat['copy_reliability'][:,0]+=weight*np.bincount(bins,minlength=20)
    stat['copy_reliability'][:,1]+=weight*np.bincount(bins,weights=q,minlength=20)
    stat['copy_reliability'][:,2]+=weight*np.bincount(bins,weights=t,minlength=20)
    for j,threshold in enumerate(PROB_THRESHOLDS):
        selected=included&(tails>=threshold);display=selected.sum(-1)
        stat['probability_curves'][j]+=weight*np.asarray([selected.sum(),(selected&correct).sum(),
            (display.sum(1)>0).sum(),tails[selected].sum()])
    predicted=(tails*included).sum((1,2));size=h.sum(1)
    for j,threshold in enumerate(WHOLE_THRESHOLDS):
        selected=predicted/size>=threshold
        stat['whole_curves'][j]+=weight*np.asarray([selected.sum(),hits[selected].sum(),size[selected].sum(),predicted[selected].sum()])

def research_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for n in RESEARCH
        for p in (SUITE/'models/calibrated'/n).rglob('*') if p.is_file()}

def prepare_protocol():
    datasets=json.loads((SUITE/'datasets.json').read_text());selection=json.loads((SUITE/'selection.json').read_text())
    assert model_hashes()==selection['reference_hashes']
    groups={r:{g['game_id'] for g in datasets[r]} for r in ['base','calibration','development','final']}
    for role in ['development','final']:
        assert len(groups[role])==100 and not groups[role]&(groups['base']|groups['calibration'])
    assert not groups['development']&groups['final']
    for name in REFERENCES.values():
        m=json.loads((model_path(name)/'model.json').read_text())
        assert not (groups['development']|groups['final'])&set(m['train_game_ids'])
    config=dict(purpose='post-hoc first-discard diagnostic; no model fitting or GUI/engine changes',
        datasets_sha256=sha(SUITE/'datasets.json'),selection_sha256=sha(SUITE/'selection.json'),
        evaluator_sha256=sha(__file__),features_sha256=sha(SUITE/'features.py'),
        encoder_sha256=sha(ROOT/'pifw_tehai_yosoku.py'),examples_sha256=sha(ROOT/'pifw_moderu_seisei.py'),
        reference_hashes=selection['reference_hashes'],research_hashes=research_hashes(),
        roles={r:sorted(groups[r]) for r in ['development','final']},
        source_hashes={g[k]:sha(ROOT/g[k]) for role in ['development','final'] for g in datasets[role] for k in ['csv_path','meta_path']},
        models=METHODS,cohorts=COHORTS,seed=20261208,baseline_tie_repetitions=TIE_REPETITIONS,
        baseline='exact hypergeometric prior from public remaining copies and concealed size; no learned coefficients',
        after_first_discards='earliest discard per round/honba with every river length1, no meld/riichi; all4 observers, size13',
        observer_next_draw='first following draw before second discard, same public conditions; drawing observer only, own14/opponents13',
        expected_thresholds=RAW_THRESHOLDS,probability_thresholds=PROB_THRESHOLDS,whole_thresholds=WHOLE_THRESHOLDS,
        reference_display_threshold=.35,presence_expected_count_threshold=.5,
        display_targets=[.5,.6,.7],minimum_development_shown=100,minimum_development_games=10,
        threshold_rule='on development only: maximize displayed copies among thresholds whose game-bootstrap lower95 bound reaches target',
        bootstrap_replicates=20000,primary_comparisons=dict(mse39='prior_joint',control='prior_overlap'),
        other_model_comparisons='exploratory; do not select a model on final results',
        independent_unit='game; four observers, rounds and targets are correlated',
        reused_evaluation_games=True,player_disjoint=False)
    config['hash']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==config
    else:write(p,config)
    return config

def seed_for(game,case,rep):
    text=f"20261208:{game}:{case['state_index']}:{case['observer']}:{rep}"
    return int.from_bytes(hashlib.blake2b(text.encode(),digest_size=8).digest(),'big')

def evaluate_game(game,predictors,references,protocol):
    for key in ['csv_path','meta_path']:assert sha(ROOT/game[key])==protocol['source_hashes'][game[key]]
    samples,selection=selected_game(game);groups={};indices={}
    for cohort,cases in samples.items():
        indices[cohort]=[{k:v for k,v in c.items() if k not in ['x','y']} for c in cases]
        stats={n:empty_stat(n not in ['mse39','mse200']) for n in METHODS}
        if cases:
            x=np.asarray([c['x'] for c in cases]);y=np.asarray([c['y'] for c in cases]);flat=x.reshape(-1,WIDTH)
            outputs={}
            prior=public_prior(flat).reshape((*y.shape,5));prior_mean=prior@np.arange(5)
            for n in BASELINES:outputs[n]=(prior_mean,prior)
            for n in LEARNED:
                argument=np.asarray(flat[:,:390] if n in REFERENCES else flat,np.float32)
                if n in ['mse39','mse200']:
                    mean=references[n].predict_features(argument);p=None
                else:
                    result=(references[n].serving if n in REFERENCES else predictors[n])(features=argument)
                    mean=result['expected_counts'].numpy();p=result['count_probabilities'].numpy().reshape((*y.shape,5))
                mean=np.asarray(mean,np.float64).reshape(y.shape)
                assert np.isfinite(mean).all() and np.all(mean>=0) and np.all(mean<=x[:,:,355:389]+1e-6)
                if p is not None:
                    assert np.isfinite(p).all() and np.all(p>=0)
                    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
                    np.testing.assert_allclose(p@np.arange(5),mean,atol=1e-6,rtol=1e-5)
                outputs[n]=(mean,p)
            for n,(mean,p) in outputs.items():
                add_point(stats[n],mean,p,y)
                for i,case in enumerate(cases):
                    r=x[i,0,355:389].astype(int);sizes=x[i,:,389].astype(int)
                    if n in BASELINES:
                        utility=None
                        for rep in range(TIE_REPETITIONS):
                            h=baseline_hands(p[i],mean[i],r,sizes,n,seed_for(game['game_id'],case,rep))
                            u=(model_expected_overlap(h,p[i]) if n=='prior_overlap' else -np.square(h-mean[i]).sum())
                            if utility is None:utility=u
                            else:assert abs(u-utility)<1e-6,'Tie randomization changed baseline objective'
                            stats[n]['tie_matches'][rep]+=np.minimum(h,y[i]).sum()
                            add_hands(stats[n],h,y[i],mean[i],p[i],1/TIE_REPETITIONS)
                    else:
                        h,_=(assign_hands(mean[i],r,sizes,'joint') if p is None else allocate_max_expected_overlap(p[i],r,sizes))
                        assert np.array_equal(h.sum(1),sizes) and np.all(h.sum(0)<=r) and np.all(h>=0) and np.all(h<=4)
                        add_hands(stats[n],h,y[i],mean[i],None if p is None else p[i])
        groups[cohort]=stats
    return dict(game_id=game['game_id'],config_hash=protocol['hash'],selection=selection,indices=indices,groups=groups)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['development','final']);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    protocol=prepare_protocol()
    if args.prepare:print('Frozen first-turn protocol',protocol['hash'],flush=True);return
    assert args.role
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
    import tensorflow as tf
    from pifw_tehai_yosoku import HandPredictor
    tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(2)
    modules={n:tf.saved_model.load(str(SUITE/'models/calibrated'/n/'saved_model')) for n in RESEARCH}
    predictors={n:m.signatures['serving_default'] for n,m in modules.items()}
    references={n:HandPredictor(model_path(m)) for n,m in REFERENCES.items()}
    games=sorted(json.loads((SUITE/'datasets.json').read_text())[args.role],key=lambda g:g['game_id'])
    directory=OUT/args.role/'per_game';directory.mkdir(parents=True,exist_ok=True)
    for i,game in enumerate(games):
        path=directory/(game['game_id']+'.json')
        if path.exists():assert json.loads(path.read_text())['config_hash']==protocol['hash']
        else:write(path,evaluate_game(game,predictors,references,protocol))
        write(OUT/'progress.json',dict(role=args.role,games=i+1,total=100))
        print(args.role,i+1,'/100',game['game_id'],flush=True)
    assert model_hashes()==protocol['reference_hashes'] and research_hashes()==protocol['research_hashes']
    write(OUT/args.role/'complete.json',dict(complete=True,games=100,config_hash=protocol['hash'],models_unchanged=True))

if __name__=='__main__':main()
