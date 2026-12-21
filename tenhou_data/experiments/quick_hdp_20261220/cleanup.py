"""Remove only reproducible caches/scratch text; keep all research evidence."""
import os
from pathlib import Path
import time
from prepare import ROOT,OUT,read,save,sha


def main():
    assert (OUT/'results.json').exists() and (OUT/'verification.json').exists()
    protected={p:sha(p) for p in OUT.glob('*.json') if p.name!='cleanup.json'}
    targets=[]; skipped=[]
    for current,dirs,files in os.walk(ROOT,followlinks=False):
        dirs[:]=[x for x in dirs if x not in {'.git','archives','converted','data','models','saved_model'}]
        if Path(current).name=='__pycache__':
            targets.extend(Path(current)/f for f in files if f.endswith('.pyc'))
            skipped.extend(str(Path(current)/f) for f in files if not f.endswith('.pyc'))
            dirs[:]=[]
    scratch=ROOT/'tmp/pdfs/literature_texts'
    sources=[Path('/mnt/c/Users/p-user/Downloads')/name for name in (
        'Transformerを用いた麻雀における山牌予測.pdf',
        '麻雀における他家の手牌と待ちの予測に基づく放銃確率推定.pdf',
        '麻雀における他家の待ち牌推測.pdf')]
    if scratch.exists() and all(p.exists() for p in sources): targets.extend(scratch.glob('*.txt'))
    records=[]
    for path in targets:
        resolved=path.resolve()
        assert resolved.is_relative_to(ROOT.resolve()) and not path.is_symlink()
        records.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),
              reason='reproducible Python bytecode' if path.suffix=='.pyc' else 'temporary PDF text extraction; source PDFs retained'))
    # Persist the inventory before deletion, then append completion evidence.
    result=dict(timestamp=time.time(),targets=records,deleted_bytes=0,deleted_files=0,
         original_PDFs_retained=[str(p) for p in sources],research_results_and_source_preserved=True,
         model_weights_deleted=False,skipped=skipped)
    save(OUT/'cleanup.json',result)
    for path,record in zip(targets,records):
        path.unlink(); result['deleted_files']+=1; result['deleted_bytes']+=record['bytes']
    for parent in sorted({p.parent for p in targets},key=lambda p:len(p.parts),reverse=True):
        if parent.exists() and not any(parent.iterdir()): parent.rmdir()
    assert all(sha(p)==h for p,h in protected.items())
    result['all_recorded_results_unchanged']=True
    save(OUT/'cleanup.json',result)
    print({k:v for k,v in result.items() if k not in ('targets','original_PDFs_retained','skipped')},flush=True)


if __name__=='__main__': main()
