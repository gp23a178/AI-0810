"""After successful verification, archive metadata and prune only this run's arrays."""
import json,os,shutil
from pathlib import Path
from prepare import ROOT,OUT,NAME,RAW_NAME,atomic_json
from pifw_research_audit import sha
from pifw_tehai_yosoku import model_path

def main():
    assert json.loads((OUT/'pipeline_status.json').read_text())['complete']
    assert json.loads((OUT/'verification.json').read_text())['complete']
    target=(OUT/'arrays').resolve()
    assert target.parent==OUT.resolve() and target.is_relative_to(ROOT.resolve()) and target!=ROOT.resolve()
    if not target.exists():print('Arrays already pruned');return
    assert not target.is_symlink()
    paths=list(target.rglob('*'));assert not any(p.is_symlink() for p in paths)
    files=[p for p in paths if p.is_file()]
    protected={str(p.relative_to(ROOT)):sha(p) for n in [NAME,RAW_NAME] for p in model_path(n).rglob('*') if p.is_file()}
    record=dict(target=str(target.relative_to(ROOT)),bytes=sum(p.stat().st_size for p in files),
        files=[dict(path=str(p.relative_to(target)),bytes=p.stat().st_size,sha256=sha(p)) for p in files],
        metadata={str(p.relative_to(target)):json.loads(p.read_text()) for p in files if p.suffix=='.json'},
        protected_model_hashes=protected,complete=False)
    atomic_json(OUT/'array_cleanup.json',record)
    shutil.rmtree(target)
    for p,h in protected.items():assert sha(ROOT/p)==h
    record.update(complete=True,models_unchanged=True)
    atomic_json(OUT/'array_cleanup.json',record)
    print('Pruned regenerable arrays:',record['bytes'],'bytes; models and numerical results retained',flush=True)

if __name__=='__main__':main()
