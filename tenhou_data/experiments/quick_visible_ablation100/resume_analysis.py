"""Repair a stale aggregation key; reuse all frozen weights and cached scores."""
from pathlib import Path
import importlib.util,os,time,fcntl
from datetime import datetime,timezone
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('visible_run',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline

def main():
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');failed=read(OUT/'status.json')
        assert failed['stage']=='failed' and failed['error']=="KeyError('PRV_2026121301')"
        assert protocol['source_sha256']==sha(OUT/'run.py')
        assert selection['protocol_sha256']==sha(OUT/'protocol.json')
        require_baseline()
        for path,h in protocol['dependency_hashes'].items():assert sha(Path(path))==h
        run.START=datetime.fromisoformat(failed['utc']).timestamp()-failed['elapsed_seconds']
        source=(OUT/'run.py').read_text();a=source.index('def analyze(');b=source.index('\n\ndef report(',a)
        analysis=source[a:b];old="single[f'PRV_{seed}']";new="single[f'HDM_{seed}']"
        assert analysis.count(old)==1
        fixed=analysis.replace(old,new)
        # Frozen runner, protocol, weights and pre-test selection remain untouched.
        exec(compile(fixed,str(OUT/'resume_analysis.py')+':analyze','exec'),run.__dict__)
        seeds=selection['executed_seeds'];fits={}
        for seed in seeds:
            for config in run.NAMES:
                directory=OUT/'models'/config/str(seed);key=f'{config}_{seed}'
                fits[key]=read(directory/'complete.json')
                assert sha(directory/'best.weights.h5')==fits[key]['weights_sha256']==selection['weights'][key]
        keys=['base','previous_full','previous_v','previous_selected']+list(fits)
        predictions={};cached={}
        for key in keys:
            with np.load(OUT/'predictions'/f'{key}.npz') as d:
                p=d['p'];predictions[key]=p;cached[id(p)]=(d['hands'],d['game_metrics'])
        index=read(OUT/'test_index.json')['games'];group=np.repeat(np.arange(len(index)),[g['positions'] for g in index])
        data={'x':np.empty((len(group),0)),'game':group}
        def cached_evaluate(p,data,group_ids,ng):return cached[id(p)]
        run.evaluate_one=cached_evaluate
        save(OUT/'analysis_recovery.json',dict(reason='stale PRV key in per-seed drop-from-full aggregation',
            replacement=dict(before=old,after=new),original_failure=failed,runner_unchanged_sha256=sha(OUT/'run.py'),
            recovery_source_sha256=sha(Path(__file__)),frozen_selection_sha256=sha(OUT/'model_selection.json'),
            reused_prediction_sets=len(predictions),retrained_models=0,selection_changes=False,
            recovered_utc=datetime.now(timezone.utc).isoformat()))
        run.status('recover_aggregation_only',cached_predictions=len(predictions))
        result=run.analyze(predictions,data,index,fits,seeds,selection['chosen']);run.report(result)
        require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
        for path,h in protocol['dependency_hashes'].items():assert sha(Path(path))==h
        for name,directory in run.reference_directories().items():assert sha(directory/'best.weights.h5')==selection['reference_weights'][name]
        assert sha(OUT/'run.py')==protocol['source_sha256']
        complete=dict(complete=True,within_one_hour=time.time()-run.TASK_START<3600,
            task_elapsed_seconds=time.time()-run.TASK_START,elapsed_seconds=time.time()-run.START,
            training_seconds=sum(i['training_seconds'] for i in fits.values()),trained_models=len(fits),seeds=seeds,
            source_sha256=sha(OUT/'run.py'),report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            production_unchanged=True,previous_studies_unchanged=True,aggregation_recovery_sha256=sha(OUT/'analysis_recovery.json'))
        save(OUT/'completion.json',complete);run.status('complete',**complete)

if __name__=='__main__':main()
