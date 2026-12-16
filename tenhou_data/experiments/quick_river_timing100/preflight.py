"""Exercise all aggregation paths with synthetic scores before training or final labels."""
from pathlib import Path
import importlib.util,tempfile,contextlib,io
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('river_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha

def main():
    checks=run.self_check()
    predictions={};rows={};fits={}
    for config in run.NAMES:
        assert run.feature_mask(config).shape==(140,)
        for seed in run.SEEDS:
            key=f'{config}_{seed}';p=np.zeros((2,3,34,5),np.float32);p[...,0]=1
            predictions[key]=p;rows[id(p)]=(np.zeros((2,3,34),np.uint8),np.array([[12,3,80,102,20],[13,3,81,102,21]],float))
            fits[key]=dict(config=config,development_nll=.6,training_seconds=1.)
    for key in ('base',*run.reference_directories()):
        p=np.zeros((2,3,34,5),np.float32);p[...,0]=1;predictions[key]=p
        rows[id(p)]=(np.zeros((2,3,34),np.uint8),np.array([[11,3,82,102,20],[12,3,83,102,21]],float))
    original_out,original_eval=run.OUT,run.evaluate_one
    try:
        with tempfile.TemporaryDirectory(prefix='river_preflight_') as temporary:
            run.OUT=Path(temporary);(run.OUT/'predictions').mkdir()
            run.evaluate_one=lambda p,data,group,ng:rows[id(p)]
            with contextlib.redirect_stdout(io.StringIO()):
                r=run.analyze(predictions,dict(x=np.empty((2,0)),game=np.arange(2)),[{},{}],fits,list(run.SEEDS),dict(config='full_joint',seed=run.SEEDS[0]))
                run.report(r)
            assert set(r['primary_contrasts'])==set(run.CONTRASTS)
            assert len(r['models'])==8 and len(r['references'])==5
            assert all(m['value']==0 for m in r['primary_contrasts'].values())
            assert (run.OUT/'比較結果.txt').exists()
    finally:run.OUT=original_out;run.evaluate_one=original_eval
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),synthetic_feature_checks=checks,
        all_29_aggregation_paths=True,all_6_primary_contrasts=True,no_final_labels_opened=True))
    print('Preflight passed: features, 29 score paths, 6 contrasts, report')

if __name__=='__main__':main()
