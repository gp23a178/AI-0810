"""Record cache provenance before pruning an explicit experiment-only allowlist."""
import argparse,json,shutil,os,subprocess,sys
from features import ROOT,OUT,save,sha
from prepare import CANDIDATES

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',action='store_true');a=p.parse_args()
    if a.base:
        assert json.loads((OUT/'base_completed.json').read_text())['complete']
        check=OUT/'calibration_resume_checked.json'
        if not check.exists():
            with (OUT/'calibration_resume_test.log').open('ab',buffering=0) as log:
                result=subprocess.run([sys.executable,'-B',str(OUT/'test_candidates.py'),
                    'CandidateTests.test_cached_calibration_matches_full_model'],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                os.fsync(log.fileno())
            assert result.returncode==0,'Calibration checkpoint continuation preflight failed'
            save(check,dict(complete=True,test='cached and full calibration variable order, optimizer restore and next update parity',
                test_source_sha256=sha(OUT/'test_candidates.py')))
        targets=[OUT/'arrays/base',OUT/'arrays/base_ordered',OUT/'arrays/rare_pools.npz'];marker=OUT/'base_cache_archive.json'
        stages=['raw']
    else:
        assert json.loads((OUT/'verification.json').read_text())['complete']
        targets=[OUT/'arrays'];marker=OUT/'array_cleanup.json';stages=['raw','calibrated']
    existing=[t for t in targets if t.exists()]
    if not existing:
        assert marker.exists() and json.loads(marker.read_text())['complete'];print('Caches already pruned');return
    allowed={(OUT/'arrays').resolve(),(OUT/'arrays/base').resolve(),(OUT/'arrays/base_ordered').resolve(),(OUT/'arrays/rare_pools.npz').resolve()}
    inventory=[];metadata={}
    for target in existing:
        resolved=target.resolve()
        assert resolved in allowed and resolved.is_relative_to(OUT.resolve()) and resolved.is_relative_to(ROOT.resolve())
        assert not target.is_symlink()
        files=[p for p in target.rglob('*') if p.is_file()] if target.is_dir() else [target]
        assert not any(p.is_symlink() for p in target.rglob('*')) if target.is_dir() else not target.is_symlink()
        for f in files:
            inventory.append(dict(path=str(f.relative_to(OUT)),bytes=f.stat().st_size,sha256=sha(f)))
            if f.suffix=='.json':metadata[str(f.relative_to(OUT))]=json.loads(f.read_text())
    protected={}
    for stage in stages:
        for n in list(CANDIDATES)+(['ensemble'] if stage=='calibrated' else []):
            model=OUT/'models'/stage/n
            assert (model/'complete.json').exists()
            for f in model.rglob('*'):
                if f.is_file():protected[str(f.relative_to(OUT))]=sha(f)
    record=dict(complete=False,bytes=sum(f['bytes'] for f in inventory),files=inventory,metadata=metadata,protected_models=protected)
    save(marker,record)
    for target in existing:
        if target.is_dir():shutil.rmtree(target)
        else:target.unlink()
    for f,h in protected.items():assert sha(OUT/f)==h
    record['complete']=True;save(marker,record);print('Pruned',record['bytes'],'regenerable bytes',flush=True)

if __name__=='__main__':main()
