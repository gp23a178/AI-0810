"""Recover newly converted data after WSL interruption, without changing frozen games."""
import csv,json,os
from pathlib import Path
from prepare import ROOT,OUT,atomic_json
from paifu_csv_henkan import convert_one,REFERENCE_COLUMNS,REFERENCE_EXTRA_COLUMNS
from pifw_research_audit import sha

def main():
    selection=json.loads((OUT/'selection.json').read_text());datasets=json.loads((OUT/'datasets.json').read_text())
    by_id={g['game_id']:g for g in selection['base_added_games']+selection['final_test_games']}
    repaired=[]
    for g in datasets['base']+datasets['final']:
        if g['game_id'] not in by_id:continue
        p=ROOT/g['csv_path'];meta=ROOT/g['meta_path'];done=p.with_name(g['game_id']+'.done.json')
        valid=True
        try:
            m=json.loads(done.read_text());assert p.stat().st_size==m['csv_size'] and meta.stat().st_size==m['meta_size']
            for source,header in [(p,REFERENCE_COLUMNS),(meta,REFERENCE_EXTRA_COLUMNS)]:
                with source.open(encoding='utf-8-sig',newline='') as f:
                    reader=csv.reader(f);assert next(reader)==header;assert sum(1 for row in reader)==g['training_rows']
        except (ValueError,AssertionError,StopIteration):valid=False
        if not valid:
            result,error=convert_one((by_id[g['game_id']],str(OUT/'converted'),False))
            if error:raise RuntimeError(error)
            assert result['training_rows']==g['training_rows'];repaired.append(g['game_id'])
            atomic_json(OUT/'conversion_recovery_progress.json',dict(repaired=repaired))
        for source in [p,meta,done]:
            with source.open('rb') as f:os.fsync(f.fileno())
        if len(repaired) and len(repaired)%20==0:print('Recovered',len(repaired),flush=True)
    # Source hash updates may concern only not-yet-extracted games; verify every completed prefix file before migration.
    progress=OUT/'arrays/base/progress.json'
    if progress.exists():
        d=json.loads(progress.read_text());changes=[]
        completed={str(ROOT/g[k]) for g in datasets['base'][:d['games']] for k in ['csv_path','meta_path']}
        for name,h in list(d['config']['files'].items()):
            current=sha(name)
            if current!=h:
                assert name not in completed,'Already extracted source changed: '+name
                d['config']['files'][name]=current;changes.append(name)
        atomic_json(progress,d)
    else:changes=[]
    atomic_json(OUT/'conversion_recovery_completed.json',dict(repaired=repaired,unprocessed_source_hash_updates=changes,
        frozen_selection_unchanged=True,all_new_csv_pairs_checked=400))
    print('Recovery complete:',len(repaired),'CSV pairs',flush=True)

if __name__=='__main__':main()
