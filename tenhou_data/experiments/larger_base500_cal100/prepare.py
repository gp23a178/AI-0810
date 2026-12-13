"""Freeze a nested base500, unchanged calibration100, and untouched final100."""
import csv, hashlib, importlib.util, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from pifw_research_audit import save as atomic_json, sha
from paifu_csv_henkan import cached_zip, convert_jobs
from pifw_moderu_seisei import high_dan_games
from pifw_tehai_yosoku import model_path
from pifw_maintenance_records import require_free_space
OLD=ROOT/'tenhou_data/experiments/context_calibration_base200_cal100'
BASE_NAME='pifw_count_distribution_0to4_200'
NAME='pifw_count_distribution_context_calibrated_max_overlap_base500_cal100'
RAW_NAME='pifw_count_distribution_0to4_base500'
REFERENCE='pifw_count_distribution_context_calibrated_max_overlap_base200_cal100'
NAMES=['pifw_mse_achievement_day','pifw_mse_high_dan_200',BASE_NAME,REFERENCE]

def model_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for d in (ROOT/'tenhou_data/models').iterdir() if d.is_dir()
            for p in d.rglob('*') if p.is_file() and (p.name=='model.json' or p.suffix=='.keras' or 'saved_model' in p.parts)
            and NAME not in p.parts and RAW_NAME not in p.parts}

def inventory():
    result={}
    for p in (ROOT/'tenhou_data').rglob('*.done.json'):
        if p.is_relative_to(OUT):continue
        gid=p.name.removesuffix('.done.json')
        result.setdefault(gid,dict(game_id=gid,csv_path=str(p.with_name(gid+'.csv').relative_to(ROOT)),
            meta_path=str(p.with_name(gid+'.meta.csv').relative_to(ROOT)),training_rows=json.loads(p.read_text())['rows']))
    return result

def main():
    OUT.mkdir(exist_ok=True); path=OUT/'selection.json'
    known=inventory();old=json.loads((OLD/'selection.json').read_text())
    base=json.loads((model_path(BASE_NAME)/'model.json').read_text())
    if path.exists():
        selected=json.loads(path.read_text());assert model_hashes()==selected['frozen_reference_hashes']
    else:
        excluded=set(known)
        # Also exclude IDs in model/experiment documents, including earlier frozen selections.
        spec=importlib.util.spec_from_file_location('archive_select',ROOT/'tenhou_data/experiments/archive_holdout_100/prepare.py')
        previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
        for directory in [ROOT/'tenhou_data/models',ROOT/'tenhou_data/experiments']:
            for p in directory.rglob('*.json'):
                if not p.is_relative_to(OUT):excluded.update(previous.game_strings(json.loads(p.read_text())))
        with (ROOT/'tenhou_data/converted/after/selected_players.csv').open(encoding='utf-8-sig',newline='') as f:players=list(csv.DictReader(f))
        final=high_dan_games(ROOT/'tenhou_data/converted/after',players,excluded,100,2026120601,per_player_limit=4)
        final_ids={g['game_id'] for g in final}
        added=high_dan_games(ROOT/'tenhou_data/converted/after',players,excluded|final_ids,300,2026120602,per_player_limit=12)
        used_payloads=set()
        # Resolve every previous game to its original archive payload for cross-split duplicate checks.
        with (ROOT/'tenhou_data/converted/after/selected_players.csv').open(encoding='utf-8-sig',newline='') as f:players_by_name={p['player']:p for p in csv.DictReader(f)}
        with (ROOT/'tenhou_data/converted/after/logs_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['game_id'] in known and row['source_player'] in players_by_name:
                    z=ROOT/'tenhou_data/archives'/Path(players_by_name[row['source_player']]['zip_filename']).name
                    used_payloads.add(hashlib.sha256(cached_zip(str(z)).read(row['member'])).hexdigest())
        for role,games in [('final',final),('base_added',added)]:
            for g in games:
                g['role']=role;g['payload_sha256']=hashlib.sha256(cached_zip(g['source_zip']).read(g['member'])).hexdigest()
                if g['payload_sha256'] in used_payloads:raise ValueError('Duplicate archive payload: '+g['game_id'])
                used_payloads.add(g['payload_sha256'])
        selected=dict(base_original_ids=base['train_game_ids'],base_added_games=added,final_test_games=final,
            calibration_games=old['calibration_games'],excluded_previous_ids=sorted(excluded),
            frozen_reference_hashes=model_hashes(),model_name=NAME,raw_model_name=RAW_NAME,
            base_games=500,calibration_games_count=100,final_games=100,
            settings=dict(seed=42,epochs=12,batch_size=128,width=64,learning_rate=.001,dropout=.15,l2=.001,
                calibration_epochs=12,calibration_learning_rate=.001,calibration_regularization=1e-5,
                calibration_parameters=196,cases_per_game=128,case_seed=4242,display_threshold=.35,presence_threshold=.5),
            data_policy='Original base200 retained; added300 rank18/19 balanced150/150, all seats rank>=16, source cap12; final100 cap4 and rank50/50',
            selection_policy='Freeze all data before fitting; final epoch12 predetermined; no test-based tuning',
            comparison_notes='Same architecture/loss/optimizer/batch/epochs/calibration100 as previous; more base games also mean more optimizer updates and new train-only normalization',
            player_disjoint=False,gui_engine_changes=False)
        atomic_json(path,selected)
    new=selected['base_added_games']+selected['final_test_games']
    directory=OUT/'converted';(directory/'games').mkdir(parents=True,exist_ok=True)
    require_free_space(OUT,750*1024**2)
    results=[]
    for result,error in convert_jobs(((g,str(directory),True) for g in new),2):
        if error:raise RuntimeError(error)
        results.append(result)
        if len(results)%20==0:print('Converted',len(results),'/400',flush=True)
    fresh={g['game_id']:{**g,'csv_path':str((directory/g['csv_file']).relative_to(ROOT)),
        'meta_path':str((directory/g['meta_file']).relative_to(ROOT))} for g in results}
    roles=dict(base=[known[g] for g in selected['base_original_ids']]+[fresh[g['game_id']] for g in selected['base_added_games']],
        calibration=[known[g['game_id']] for g in selected['calibration_games']],
        final=[fresh[g['game_id']] for g in selected['final_test_games']])
    for a,b in [('base','calibration'),('base','final'),('calibration','final')]:
        assert not {g['game_id'] for g in roles[a]}&{g['game_id'] for g in roles[b]}
    assert [len(roles[k]) for k in ['base','calibration','final']]==[500,100,100]
    assert not {g['game_id'] for g in roles['final']}&set(selected['excluded_previous_ids'])
    atomic_json(OUT/'datasets.json',roles)
    assert model_hashes()==selected['frozen_reference_hashes']
    print('Prepared base500, unchanged calibration100, untouched final100',flush=True)

if __name__=='__main__':main()
