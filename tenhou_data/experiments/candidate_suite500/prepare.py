"""Freeze all candidate recipes and a new final100 before fitting."""
import csv,hashlib,importlib.util,json,sys
from pathlib import Path
from features import ROOT,OUT,save,sha
from paifu_csv_henkan import cached_zip,convert_jobs
from pifw_moderu_seisei import high_dan_games
from pifw_tehai_yosoku import model_path
from pifw_maintenance_records import require_free_space
PREVIOUS=ROOT/'tenhou_data/experiments/larger_base500_cal100'
NAMES=['pifw_mse_achievement_day','pifw_mse_high_dan_200',
       'pifw_count_distribution_context_calibrated_max_overlap_base200_cal100',
       'pifw_count_distribution_context_calibrated_max_overlap_base500_cal100']
atomic_json=save
CANDIDATES={
 'control':dict(label='対照・同一処理で再学習',width=64,dropout=.15,l2=.001,tail_weight=0.,history=False),
 'history':dict(label='履歴要約',width=64,dropout=.15,l2=.001,tail_weight=0.,history=True),
 'tail':dict(label='累積確率補助',width=64,dropout=.15,l2=.001,tail_weight=.2,history=False),
 'wide':dict(label='容量128/64＋正則化調整',width=128,dropout=.10,l2=.0003,tail_weight=0.,history=False),
 'rare':dict(label='希少・異なる手牌の重点学習',width=64,dropout=.15,l2=.001,tail_weight=0.,history=False),
 'suit':dict(label='萬筒索入替拡張',width=64,dropout=.15,l2=.001,tail_weight=0.,history=False),
 'history_tail':dict(label='履歴要約＋累積確率補助',width=64,dropout=.15,l2=.001,tail_weight=.2,history=True)}

def model_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'tenhou_data/models').rglob('*') if p.is_file()
            and (p.name=='model.json' or p.suffix=='.keras' or 'saved_model' in p.parts)}

def main():
    OUT.mkdir(exist_ok=True);selection_path=OUT/'selection.json'
    previous=json.loads((PREVIOUS/'datasets.json').read_text())
    if selection_path.exists():
        selected=json.loads(selection_path.read_text());assert selected['reference_hashes']==model_hashes()
    else:
        spec=importlib.util.spec_from_file_location('old_selector',ROOT/'tenhou_data/experiments/archive_holdout_100/prepare.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        excluded={p.name.removesuffix('.done.json') for p in (ROOT/'tenhou_data').rglob('*.done.json') if not p.is_relative_to(OUT)}
        for d in [ROOT/'tenhou_data/models',ROOT/'tenhou_data/experiments']:
            for p in d.rglob('*.json'):
                if not p.is_relative_to(OUT):excluded.update(old.game_strings(json.loads(p.read_text())))
        with (ROOT/'tenhou_data/converted/after/selected_players.csv').open(encoding='utf-8-sig',newline='') as f:players=list(csv.DictReader(f))
        games=high_dan_games(ROOT/'tenhou_data/converted/after',players,excluded,100,2026120622,per_player_limit=4)
        payloads=set()
        for g in games:
            h=hashlib.sha256(cached_zip(g['source_zip']).read(g['member'])).hexdigest()
            assert h not in payloads;payloads.add(h);g['payload_sha256']=h
        # Cross-split payload checks for all previously used archive game IDs.
        checked_ids=set();previous_payloads=set();by_name={p['player']:p for p in players}
        with (ROOT/'tenhou_data/converted/after/logs_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
            for g in csv.DictReader(f):
                if g['game_id'] in excluded and g['game_id'] not in checked_ids and g['source_player'] in by_name:
                    z=ROOT/'tenhou_data/archives'/Path(by_name[g['source_player']]['zip_filename']).name
                    previous_payloads.add(hashlib.sha256(cached_zip(str(z)).read(g['member'])).hexdigest());checked_ids.add(g['game_id'])
        assert not payloads&previous_payloads
        selected=dict(candidates=CANDIDATES,reference_hashes=model_hashes(),base_ids=[g['game_id'] for g in previous['base']],
            calibration_ids=[g['game_id'] for g in previous['calibration']],development_ids=[g['game_id'] for g in previous['final']],
            final_games=games,excluded_previous_ids=sorted(excluded),previous_payload_ids_checked=len(checked_ids),
            epochs=12,batch_size=128,seed=42,learning_rate=.001,calibration_epochs=12,calibration_parameters=196,
            calibration_regularization=1e-5,calibration_data='same independent100 as base500 predecessor',
            primary_comparison='history_tail minus concurrently trained control; all other candidates exploratory',
            model_selection='all fixed final epoch12; do not choose epochs or tune recipes on final100',
            ensemble=dict(label='既存200/500・等重み確率平均',parents=NAMES[2:],weights=[.5,.5],trained=False),
            evaluation=dict(cases_per_game=128,seed=4242,display_threshold=.35,presence_threshold=.5),
            player_disjoint=False,gui_engine_changes=False)
        save(selection_path,selected)
    directory=OUT/'converted';(directory/'games').mkdir(parents=True,exist_ok=True)
    require_free_space(OUT,200*1024**2)
    result=[]
    for g,error in convert_jobs(((g,str(directory),True) for g in selected['final_games']),2):
        if error:raise RuntimeError(error)
        result.append({**g,'csv_path':str((directory/g['csv_file']).relative_to(ROOT)),
            'meta_path':str((directory/g['meta_file']).relative_to(ROOT))})
        if len(result)%20==0:print('converted final',len(result),'/100',flush=True)
    datasets=dict(base=previous['base'],calibration=previous['calibration'],development=previous['final'],
        final=sorted(result,key=lambda g:g['game_id']))
    for a,b in [('base','calibration'),('base','development'),('base','final'),('calibration','development'),('calibration','final'),('development','final')]:
        assert not {g['game_id'] for g in datasets[a]}&{g['game_id'] for g in datasets[b]}
    save(OUT/'datasets.json',datasets)
    assert model_hashes()==selected['reference_hashes']
    print('Frozen 500/100/100/100; seven base recipes plus fixed ensemble',flush=True)

if __name__=='__main__':main()
