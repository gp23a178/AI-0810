"""Record reproducibility metadata and scores, then prune an explicit workspace allowlist."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
from pifw_research_audit import save,sha
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tenhou_data/maintenance/2026-12-04'
CACHES=[
 'tenhou_data/experiments/high_dan_200/converted_extra/feature_cache',
 'tenhou_data/experiments/calibrated_max_overlap_200/fixed_inputs',
 'tenhou_data/experiments/context_calibration_base200_cal100/calibration_cache',
 'tenhou_data/experiments/context_calibration_base200_cal100/final_feature_cache',
 'tenhou_data/experiments/context_calibration_base200_cal100/development_feature_cache',
 'tenhou_data/experiments/context_calibration_base200_cal100/fixed_probabilities.npy',
 'tenhou_data/experiments/context_calibration_base200_cal100/fixed_signals.npy',
 'tenhou_data/experiments/context_calibration_base200_cal100/fixed_inputs_complete.json']
MODELS=[
 'tenhou_data/models/78_games/pifw_mse_high_dan_78',
 'tenhou_data/models/39_games/pifw_mse_discard_order_tedashi_tsumogiri_39']

def safe(relative):
    p=(ROOT/relative).resolve()
    if relative not in CACHES+MODELS or not p.is_relative_to(ROOT) or p==ROOT:
        raise ValueError('Target outside cleanup allowlist: '+relative)
    return p

def files(p):return [q for q in p.rglob('*') if q.is_file()] if p.is_dir() else [p]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'cleanup_plan.json'
    if plan.exists():return json.loads(plan.read_text())
    targets=[]
    for relative in CACHES+MODELS:
        p=safe(relative)
        if not p.exists():continue
        contents=files(p)
        if p.is_symlink() or any(q.is_symlink() for q in contents):raise ValueError('Symlink target rejected')
        kind='model' if relative in MODELS else 'cache'
        entry=dict(path=relative,kind=kind,bytes=sum(q.stat().st_size for q in contents),files=len(contents),
            inventory=[dict(path=str(q.relative_to(ROOT)),bytes=q.stat().st_size) for q in contents])
        # Keep every JSON sidecar and numeric score before removal; never copy large arrays.
        sidecars={str(q.relative_to(p)) if p.is_dir() else q.name:json.loads(q.read_text())
                  for q in contents if q.suffix=='.json'}
        if kind=='model':
            name=p.name
            scores={}
            for report in (ROOT/'tenhou_data/experiments').rglob('comparison.json'):
                d=json.loads(report.read_text())
                if name in d.get('models',{}):scores[str(report.relative_to(ROOT))]=d['models'][name]
            if not scores:raise ValueError('No recorded comparison for retired model '+name)
            record=dict(name=name,original_path=relative,sidecars=sidecars,comparison_scores=scores,
                artifact_sha256={str(q.relative_to(p)):sha(q) for q in contents},
                reason='Undeployed historical model; replaced by better retained models in the same fixed 8-game comparison')
            save(OUT/'retired_models'/name/'record.json',record)
            entry['record']=str((OUT/'retired_models'/name/'record.json').relative_to(ROOT))
        else:save(OUT/'cache_metadata'/(hashlib.sha256(relative.encode()).hexdigest()[:12]+'.json'),dict(path=relative,sidecars=sidecars))
        targets.append(entry)
    protected={}
    for p in (ROOT/'tenhou_data/models').rglob('*'):
        if p.is_file() and not any(p.is_relative_to(ROOT/r) for r in MODELS):
            protected[str(p.relative_to(ROOT))]=sha(p)
    v=os.statvfs('/mnt/d');guest=os.statvfs(ROOT)
    result=dict(date_jst='2026-12-04',targets=targets,total_bytes=sum(x['bytes'] for x in targets),
        d_free_before=v.f_bavail*v.f_frsize,guest_free_before=guest.f_bavail*guest.f_frsize,
        protected_model_hashes=protected,
        preserved=['raw archives','converted CSVs','formal evaluation results','training configs','latest checkpoints','current GUI default model','frozen base200','best contextual model','matched control','active comparison baselines'])
    save(plan,result)
    # Round-trip the durable plan before any destructive operation.
    assert json.loads(plan.read_text())==result
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');a=parser.parse_args()
    plan=prepare();print('Recorded cleanup plan:',len(plan['targets']),'targets',plan['total_bytes'],'bytes',flush=True)
    if not a.apply:return
    removed=[]
    for entry in plan['targets']:
        p=safe(entry['path'])
        if not p.exists():removed.append(dict(path=entry['path'],already_removed=True));continue
        current=files(p)
        expected={x['path']:x['bytes'] for x in entry['inventory']}
        actual={str(x.relative_to(ROOT)):x.stat().st_size for x in current}
        if actual!=expected:raise ValueError('Target changed after recording: '+entry['path'])
        if p.is_dir():shutil.rmtree(p)
        else:p.unlink()
        removed.append(dict(path=entry['path'],bytes=entry['bytes']))
        save(OUT/'cleanup_progress.json',dict(removed=removed,complete=False))
        print('Removed',entry['path'],entry['bytes'],flush=True)
    for relative,digest in plan['protected_model_hashes'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('Protected model changed: '+relative)
    v=os.statvfs('/mnt/d');g=os.statvfs(ROOT)
    result=dict(removed=removed,complete=True,logical_bytes_removed=plan['total_bytes'],
        protected_models_unchanged=True,d_free_after_delete=v.f_bavail*v.f_frsize,
        guest_free_after_delete=g.f_bavail*g.f_frsize)
    save(OUT/'cleanup_completed.json',result);save(OUT/'cleanup_progress.json',result)
    print('Cleanup completed; retained models unchanged',flush=True)

if __name__=='__main__':main()
