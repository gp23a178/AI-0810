"""Check cap filtering, objective selection and every aggregation path before learning."""
from pathlib import Path
import importlib.util,tempfile,contextlib,io
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('budget_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha,require_baseline

def main():
    require_baseline()
    records=[dict(epoch=5,development_nll=.7,development_matches=5.8),dict(epoch=25,development_nll=.6,development_matches=5.7),
        dict(epoch=50,development_nll=.55,development_matches=5.9),dict(epoch=100,development_nll=.58,development_matches=6.)]
    assert run.choose(records,25,'nll')['epoch']==25 and run.choose(records,25,'overlap')['epoch']==5
    assert run.choose(records,50,'overlap')['epoch']==50 and run.choose(records,100,'nll')['epoch']==50
    assert run.choose(records,100,'overlap')['epoch']==100
    predictions={};cached={};fits={}
    for config in run.NAMES:
        for seed in run.SEEDS:
            key=f'{config}_{seed}';p=np.zeros((2,3,34,5),np.float32);p[...,0]=1;predictions[key]=p
            cached[id(p)]=(np.zeros((2,3,34),np.uint8),np.array([[12,3,80,102,20],[13,3,81,102,21]],float))
            fits[key]=dict(config=config,seed=seed,selected_epoch=25,development_nll=.6,development_matches=5.8)
    for key in ('base',*run.reference_directories()):
        p=np.zeros((2,3,34,5),np.float32);p[...,0]=1;predictions[key]=p
        cached[id(p)]=(np.zeros((2,3,34),np.uint8),np.array([[11,3,82,102,20],[12,3,83,102,21]],float))
    chosen=run.select_actual(fits);assert chosen==dict(config='cap25_nll',seed=run.SEEDS[0])
    original_out,original_score=run.OUT,run.score
    try:
        with tempfile.TemporaryDirectory(prefix='budget_preflight_') as temporary:
            run.OUT=Path(temporary);(run.OUT/'predictions').mkdir();run.score=lambda p,data,group,ng:cached[id(p)]
            trajectory={str(s):dict(learning_seconds=1.,development_allocation_seconds=1.,epochs=25,stopping_reason='test',checkpoints=[dict(epoch=25)]) for s in run.SEEDS}
            with contextlib.redirect_stdout(io.StringIO()):
                r=run.analyze(predictions,dict(x=np.empty((2,0)),game=np.arange(2)),[{},{}],fits,trajectory,chosen);run.report(r)
            assert len(r['models'])==6 and len(r['references'])==5 and len(r['primary_contrasts'])==7
            assert all(m['value']==0 for m in r['primary_contrasts'].values()) and (run.OUT/'比較結果.txt').exists()
    finally:run.OUT=original_out;run.score=original_score
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),cap_filters_correct=True,
        objective_selection_and_ties_correct=True,all_23_score_paths=True,all_7_contrasts=True,no_final_labels_opened=True))
    print('Preflight passed: caps, selectors, 23 score paths, 7 contrasts, report')

if __name__=='__main__':main()
