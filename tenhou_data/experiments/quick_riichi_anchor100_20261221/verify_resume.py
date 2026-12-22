"""Resume only validation/reporting; do not retrain or reopen new holdouts."""
from pathlib import Path
import sys,json,time,hashlib,gzip,re,os
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,'tenhou_data/experiments/quick_riichi_anchor100_20261221')
from common_new import OUT,ROOT,OLD,START,SEED,read,save,sha,baseline_hashes
from anchor_features import self_test,aggregate,groups_for_seat
RESUME=1797855349.861977
def public_round_map(xml,wanted):
    root=ET.fromstring(xml);active=False;state=0;serial=-1;mapping={}
    for event in root:
        tag=event.tag
        if tag=='INIT':active=True;serial+=1
        elif not active:continue
        elif tag in ('AGARI','RYUUKYOKU'):active=False;continue
        elif tag not in ('N','REACH','DORA') and not re.fullmatch(r'[TUVWDEFGtuvwdefg]\d+',tag):continue
        if state in wanted:mapping[state]=serial
        state+=1
    return mapping,serial+1
def main():
    if (OUT/'completion.json').exists():
        c=read(OUT/'completion.json')
        assert sha(OUT/'training_analysis.json')==c['analysis_sha256']
        assert sha(OUT/'分析結果.md')==c['report_sha256']
        assert sha(OUT/'verification.json')==c['verification_sha256']
        print('Already complete; artifact hashes verified, no repeated analysis')
        return
    baseline=baseline_hashes();result=read(OUT/'training_analysis.json');policy=read(OUT/'analysis_policy.json')
    assert result['policy']==policy and result['analysis_only_training'] and not result['teacher_inputs_used']
    assert not result['go'] and not result['passed']
    assert not (OUT/'models').exists() and not (OUT/'final_data').exists() and not (OUT/'datasets.json').exists()
    with np.load(OUT/'train_public.npz') as z:d={k:z[k] for k in z.files}
    with np.load(OUT/'training_reference_predictions.npz') as z:p=z['p']
    assert p.shape==(3200,3,34,5) and np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
    assert sha(OUT/'train_public.npz')==sha(OUT.parent/'quick_local_global100_20261220/train_public.npz')
    assert sha(OUT/'train_features.npz')==sha(OUT.parent/'quick_local_global100_20261220/train_features.npz')
    assert np.all(d['events'][:,:,2][(d['events'][:,:,1]==2)&(d['events'][:,:,0]!=0)]==0)
    assert self_test()==read(OUT/'anchor_checks.json')
    original=OUT/'training_analysis_before_round_id_fix.json'
    if not original.exists():save(original,result)
    games=read(OLD/'datasets.json')['calibration'];unit_by_game={i:[] for i in range(100)}
    for unit in result['units']:unit_by_game[unit['game']].append(unit)
    maps={};round_counts=[]
    for gi,game in enumerate(games):
        selected=unit_by_game[gi]
        with ZipFile(game['source_zip']) as z:raw=z.read(game['member'])
        xml=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
        assert hashlib.sha256(xml).hexdigest()==game['xml_sha256']
        mapping,nrounds=public_round_map(xml,{u['state_index'] for u in selected})
        assert set(mapping)=={u['state_index'] for u in selected}
        maps[gi]=mapping;round_counts.append(nrounds)
    old_keys=set();new_keys=set()
    for unit in result['units']:
        gi=unit['game'];serial=maps[gi][unit['state_index']];old_round=unit.get('previous_round_identifier',unit['round'])
        assert old_round==12*serial+11,'Expected metadata-only12-view expansion'
        old_keys.add((gi,old_round,unit['relative_seat']));new_keys.add((gi,serial,unit['relative_seat']))
        unit['previous_round_identifier']=old_round;unit['round']=serial
        assert 0<=serial<round_counts[gi]
        i=unit['snapshot_index'];j=unit['relative_seat']-1
        assert d['game'][i]==gi and d['extra'][i,j]==13
        g=groups_for_seat(d['events'][i],j+1);assert g is not None
        values=[]
        for indices in g['indices']:
            rows=[]
            for tile in g['events'][indices,2].astype(int)-1:
                if tile>=27:continue
                for delta in (-1,1):
                    nb=tile+delta
                    if 0<=nb<27 and nb//9==tile//9:rows.append((int(d['y'][i,j,nb]>0),float(1-p[i,j,nb,0])))
            yy=float(np.mean([r[0] for r in rows]));qq=float(np.mean([r[1] for r in rows]));values.append([yy,qq,yy-qq])
        assert np.allclose(values,unit['values'],atol=1e-10)
    assert len(old_keys)==len(new_keys)==len(result['units'])==152
    totals=np.zeros((100,3,4),float)
    for u in result['units']:
        for ci,(yy,qq,res) in enumerate(u['values']):totals[u['game'],ci]+=[yy,qq,res,1]
    w=np.random.default_rng(SEED+55).multinomial(100,np.full(100,1/100),size=10000).astype(float)
    names=['declaration','pre3_tedashi','post3_tsumogiri']
    for a,b in [(0,1),(0,2),(1,2)]:
        old=result['contrasts'][names[a]+'_minus_'+names[b]]
        for col,key in [(0,'actual'),(2,'residual')]:
            diff=totals[:,a,col]-totals[:,b,col];den=w@totals[:,a,3];boot=(w@diff)/den
            assert np.isclose(old[key]['value'],diff.sum()/totals[:,a,3].sum(),atol=1e-12)
            assert np.allclose(old[key]['simultaneous95'],np.percentile(boot,[100*.025/3,100*(1-.025/3)]),atol=1e-12)
    checks=read(OUT/'anchor_checks.json');extra,known=aggregate(d['events'])
    with np.load(OUT/'train_anchor_features.npz') as z:assert np.array_equal(z['t'],extra) and np.array_equal(z['known'],known)
    result['metadata_correction']=dict(reason='converter reference=False emits12 observer-target views per event; repeated INIT rows inflated round serial labels',method='recomputed public-event state indices directly from XML, unique INIT per round',declaration_unit_membership_unchanged=True,all_statistics_unchanged=True,corrected_timestamp=time.time())
    save(OUT/'training_analysis.json',result)
    # Repair future metadata extraction without redoing the completed prediction/analysis.
    source=OUT/'analyze_train.py';text=source.read_text()
    old="        for row in converter.snapshots(ET.fromstring(xml),reference=False):\n            if row['action']==0:rno+=1\n            if row['state_index'] in wanted:mapping[row['state_index']]=rno"
    new="        last_state=None\n        for row in converter.snapshots(ET.fromstring(xml),reference=False):\n            if row['state_index']==last_state:continue\n            last_state=row['state_index']\n            if row['action']==0:rno+=1\n            if row['state_index'] in wanted:mapping[row['state_index']]=rno"
    assert old in text or new in text;source.write_text(text.replace(old,new),encoding='utf-8')
    with source.open('rb') as f:os.fsync(f.fileno())
    verify=dict(training_games=100,positions=3200,declarations=152,contributing_games=72,round_labels_corrected=True,duplicate_declarations=0,all_selected_outcomes_reproduce=True,bootstrap_statistics_reproduce=True,causal_prefix_tests=checks,opponent_hidden_draws_unknown=True,no_development_or_final_labels_used=True,new_model_trained=False,final_holdout_opened=False,baseline_hashes_unchanged=baseline_hashes()==baseline,baseline_hashes_at_resume=baseline,source_hashes={str(q.relative_to(ROOT)):sha(q) for q in [OUT/'anchor_features.py',OUT/'analyze_train.py',ROOT/'paifu_csv_henkan.py']},source_data_hashes={q.name:sha(q) for q in [OUT/'train_public.npz',OUT/'train_features.npz',OUT/'training_reference_predictions.npz',OUT/'training_analysis.json']})
    assert verify['baseline_hashes_unchanged'];save(OUT/'verification.json',verify)
    print(json.dumps(dict(verification='passed',round_labels_fixed=True,statistics_unchanged=True,gate=result['go'],resume_seconds=time.time()-RESUME),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
