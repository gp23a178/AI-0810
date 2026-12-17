"""Create an isolated six-fit runner from the frozen, verified A/B/C runner."""
from pathlib import Path
import os
OUT=Path(__file__).resolve().parent
src=(OUT.parent/'quick_river_neighborhood100/run.py').read_text()
def replace(a,b):
    global src
    assert a in src,a
    src=src.replace(a,b)
replace('"""Predeclared A/B/C local-river ablation and matched two-decoder evaluation."""','"""Global versus query-conditioned public-history weighting with frozen A/B/C references."""')
replace("PREVIOUS=OUT.parent/'quick_visible_ablation100'","PREVIOUS=OUT.parent/'quick_visible_ablation100'\nABC=OUT.parent/'quick_river_neighborhood100'")
replace('SEED=2026121601','SEED=2026121602')
replace('datetime(2026,12,16,2,8,45','datetime(2026,12,16,2,38,30')
replace('datetime(2026,12,16,3,2','datetime(2026,12,16,3,32')
replace("NAMES=dict(A='局所河の追加なし',B='対象牌の河枚数のみ',C='対象牌＋同色周辺4牌の河枚数')","NAMES=dict(D='牌種共通の履歴重み',E='対象牌に応じた履歴重み')")
replace("CONTRASTS=dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap'),decoder=('C_overlap','C_squared'))", "CONTRASTS=dict(shared_history=('D_overlap','C_overlap'),query_conditioning=('E_overlap','D_overlap'),query_vs_C=('E_overlap','C_overlap'))")
replace('def features(data):return visible.features(data)',"def features(data):\n    from history import fractions,query_features\n    f=visible.features(data);f['h']=fractions(data['events']);f['q']=query_features(f)\n    return f")
replace("tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])", "tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities'),tf.TensorSpec([None,3,34,5,6],tf.float32,name='history_fractions'),tf.TensorSpec([None,3,34,8],tf.float32,name='query_features')])")
replace("def infer(t,prior,base):return dict(count_probabilities=tf.exp(model(dict(t=t,prior=prior,base=base))))", "def infer(t,prior,base,h,q):return dict(count_probabilities=tf.exp(model(dict(t=t,prior=prior,base=base,h=h,q=q))))")
replace("actual=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])", "actual=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'],history_fractions=sample['h'],query_features=sample['q'])")
replace("history=history,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True)", "history=history,history_kernel=model.history_kernel.numpy().tolist(),query_rows_active=1 if config=='D' else 8,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True)")
replace("OUT/'head.py',OUT/'analysis.py',PREVIOUS/'run.py'", "OUT/'head.py',OUT/'history.py',OUT/'analysis.py',ABC/'run.py',ABC/'head.py',ABC/'model_selection.json',PREVIOUS/'run.py'")
replace("parameters=4677,feature_masks", "parameters=4725,feature_masks")
replace("actual_model_selection='C seed with lowest development NLL before final labels; no final-based reselection'", "actual_model_selection='lowest mean development NLL of D/E then lowest seed development NLL; frozen before final labels'")
replace("seed=min(SEEDS,key=lambda s:fits[f'C_{s}']['development_nll']);chosen=dict(config='C',seed=seed,decoder='overlap')", "config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]));seed=min(SEEDS,key=lambda s:fits[f'{config}_{s}']['development_nll']);chosen=dict(config=config,seed=seed,decoder='overlap')")
replace("cnn_weights=cnn_weights,base_weights_sha256", "cnn_weights=cnn_weights,abc_weights=read(ABC/'model_selection.json')['weights'],base_weights_sha256")
replace("del train,dev,train_f,dev_f", "for c in ('A','B','C'):\n            for s in SEEDS:\n                old=read(ABC/'models'/c/str(s)/'complete.json');fits[f'{c}_{s}']={**old,'training_seconds':0.,'historical_training_seconds':old['training_seconds'],'frozen_reference':True}\n        del train,dev,train_f,dev_f")
replace("cnn_f=cnn.features(data)", "for c in ('A','B','C'):\n            for s in SEEDS:\n                key=f'{c}_{s}';directory=ABC/'models'/c/str(s);fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']\n                tick=time.perf_counter();predictions[key]=np.concatenate([fn(public_features=tf.constant(test_f['t'][i:i+256]),public_log_prior=tf.constant(test_f['prior'][i:i+256]),frozen_probabilities=tf.constant(test_f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])\n                inference_seconds[key]=(time.perf_counter()-tick)/len(data['x'])\n        cnn_f=cnn.features(data)")
replace("status('score_both_decoders',probability_sets=13)", "status('score_both_decoders',probability_sets=19)")
replace("trained_models=9,probability_sets=13,decoded_prediction_sets=26", "trained_models=6,frozen_abc_models=9,probability_sets=19,decoded_prediction_sets=38")
replace("for s,h in cnn_weights.items():assert sha", "for key,h in read(OUT/'model_selection.json')['abc_weights'].items():\n            c,s=key.split('_');assert sha(ABC/'models'/c/s/'best.weights.h5')==h\n        for s,h in cnn_weights.items():assert sha")
replace("configs=NAMES,seeds=SEEDS", "configs=NAMES,seeds=SEEDS,history_categories=['last3_tedashi','last3_tsumogiri','previous3_tedashi','previous3_tsumogiri','older_tedashi','older_tsumogiri'],history_parameter_shape=[8,6],\n            history_definition='reweight existing five current-river counts by public discard category proportions; uniform weights recover C inputs; no new count channel',\n            history_unknown='no category observations in last256 events -> uniform fractions; no future or private events',\n            reference_abc_weights=read(ABC/'model_selection.json')['weights']")
assert not (OUT/'run.py').exists()
with (OUT/'run.py').open('w',encoding='utf-8') as f:f.write(src);f.flush();os.fsync(f.fileno())

src=(OUT.parent/'quick_river_neighborhood100/analysis.py').read_text()
replace('SEED=2026121601','SEED=2026121602')
replace("NAMES=dict(A='局所河の追加なし',B='対象牌の河枚数のみ',C='対象牌＋同色周辺4牌の河枚数')", "NAMES=dict(A='局所河追加なし・固定',B='対象牌の河枚数・固定',C='対象牌＋周辺牌・固定',D='牌種共通の履歴重み',E='対象牌に応じた履歴重み')")
replace("CONTRASTS=dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap'),decoder=('C_overlap','C_squared'))", "CONTRASTS=dict(shared_history=('D_overlap','C_overlap'),query_conditioning=('E_overlap','D_overlap'),query_vs_C=('E_overlap','C_overlap'))")
replace("parameters=4677,selected_epochs", "parameters=fits[f'{c}_{SEEDS[0]}']['parameters'],selected_epochs")
replace("r['secondary_vs_cnn']={c:contrast(c+'_overlap','cnn_overlap',3) for c in NAMES}", "r['secondary_vs_cnn']={c:contrast(c+'_overlap','cnn_overlap',len(NAMES)) for c in NAMES}")
replace("r['exploratory_total_D']=contrast('C_overlap','A_overlap',1)", "r['replication_abc']={k:contrast(a,b,2) for k,(a,b) in dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap')).items()}\n    r['exploratory_decoders']={c:contrast(c+'_overlap',c+'_squared',len(NAMES)) for c in NAMES}")
# Report is authored separately; the former static A/B/C report is not used.
src=src[:src.index('\ndef report(r):')]
with (OUT/'analysis.py').open('w',encoding='utf-8') as f:f.write(src);f.flush();os.fsync(f.fileno())
print('Isolated D/E runner and analysis created')
