"""Training-only paired descriptive gate; no development/final labels read."""
import os,time,hashlib,gzip,json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from common_new import *
from anchor_features import groups_for_seat,aggregate,self_test,CATEGORIES
def main():
    policy=dict(created_timestamp=time.time(),analysis_role='train/calibration100 only',max_positions_per_game=32,unit='one declaration per game+round+relative opponent; first sampled snapshot with all three numeric categories and public concealed size13; selected using public data only',categories=['declaration discard','tedashi among preceding3 self discards','last3 post-declaration tsumogiri'],outcome='current concealed presence of valid same-suit rank +/-1 neighboring the numeric discard, averaged within declaration/category',residual='actual presence minus fixed CNN predicted presence at same snapshot',gate='>=40 declaration units in >=20 games; any paired residual difference abs>=.02 and 3-comparison simultaneous95 interval excludes0',bootstrap=10000,not_causal=True,not_independent_validation=True)
    save(OUT/'analysis_policy.json',policy);save(OUT/'anchor_checks.json',self_test())
    old=legacy();d=load_public_role('train');features=load_features('train')
    # Existing fixed predictor; no optimization, no hidden teacher input.
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    fn=tf.saved_model.load(str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24/2026121302/saved_model')).signatures['serving_default']
    pred=np.concatenate([fn(public_features=tf.constant(features['t'][i:i+256]),public_log_prior=tf.constant(features['prior'][i:i+256]),frozen_probabilities=tf.constant(features['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(d['x']),256)])
    with (OUT/'training_reference_predictions.npz').open('wb') as f:np.savez_compressed(f,p=pred);f.flush();os.fsync(f.fileno())
    games=read(OLD/'datasets.json')['calibration'];marker=read(OLD/'data/calibration/complete.json')['games']
    assert [g['game_id'] for g in games]==[g['game_id'] for g in marker]
    import paifu_csv_henkan as converter
    rounds=np.zeros(len(d['x']),np.int32);states=np.zeros(len(d['x']),np.int32)
    cursor=0;source_checks=[]
    for gi,(game,meta) in enumerate(zip(games,marker)):
        path=OLD/'data/calibration'/(game['game_id']+'.npz');assert sha(path)==meta['npz_sha256']
        with np.load(path) as z:
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{old.quick.SEED}:{game["game_id"]}'.encode()).digest()[:8],'big'))
            ix=np.sort(rng.choice(len(z['x']),min(len(z['x']),32),replace=False))
            state=z['state_index'][ix]
            assert np.array_equal(z['y'][ix],d['y'][cursor:cursor+len(ix)])
        with ZipFile(game['source_zip']) as z:raw=z.read(game['member'])
        xml=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
        assert hashlib.sha256(xml).hexdigest()==game['xml_sha256']
        wanted=set(int(v) for v in state);rno=-1;mapping={}
        last_state=None
        for row in converter.snapshots(ET.fromstring(xml),reference=False):
            if row['state_index']==last_state:continue
            last_state=row['state_index']
            if row['action']==0:rno+=1
            if row['state_index'] in wanted:mapping[row['state_index']]=rno
        assert set(mapping)==wanted
        rounds[cursor:cursor+len(ix)]=[mapping[int(v)] for v in state];states[cursor:cursor+len(ix)]=state;cursor+=len(ix)
        source_checks.append(dict(game_id=game['game_id'],xml_sha256=game['xml_sha256'],npz_sha256=meta['npz_sha256']))
    selected={};snapshot_counts=np.zeros(3,int);snapshot_units=0;missing_anchor=0
    for i in range(len(d['x'])):
        for j in range(3):
            g=groups_for_seat(d['events'][i],j+1)
            if g is None:continue
            snapshot_units+=1
            if d['extra'][i,j]!=13:continue
            values=[];records=[]
            for inds in g['indices']:
                observations=[]
                for t in g['events'][inds,2].astype(int)-1:
                    if t>=27:continue
                    for offset in (-1,1):
                        nb=t+offset
                        if 0<=nb<27 and nb//9==t//9:
                            observations.append((nb,int(d['y'][i,j,nb]>0),float(1-pred[i,j,nb,0])))
                if not observations:break
                y=np.mean([v[1] for v in observations]);q=np.mean([v[2] for v in observations]);values.append([y,q,y-q]);records.append(dict(events=len(inds),tile_observations=len(observations)))
            if len(values)!=3:continue
            key=(int(d['game'][i]),int(rounds[i]),j)
            if key not in selected or states[i]<selected[key]['state_index']:
                selected[key]=dict(game=int(d['game'][i]),round=int(rounds[i]),relative_seat=j+1,snapshot_index=i,state_index=int(states[i]),values=values,details=records,riichi_turn=g['turn'])
    units=list(selected.values());ng=100;totals=np.zeros((ng,3,4),float)
    for unit in units:
        for c,(y,q,resid) in enumerate(unit['values']):totals[unit['game'],c]+=[y,q,resid,1]
    rng=np.random.default_rng(SEED+55);w=rng.multinomial(ng,np.full(ng,1/ng),size=10000).astype(float)
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
    summaries={}
    for c,name in enumerate(CATEGORIES):summaries[name]=dict(units=int(totals[:,c,3].sum()),games=int((totals[:,c,3]>0).sum()),actual_presence=metric(totals[:,c,0],totals[:,c,3]),cnn_presence=metric(totals[:,c,1],totals[:,c,3]),residual=metric(totals[:,c,2],totals[:,c,3]),events=sum(u['details'][c]['events'] for u in units),neighbor_observations=sum(u['details'][c]['tile_observations'] for u in units))
    contrasts={};passed=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        key=CATEGORIES[a]+'_minus_'+CATEGORIES[b];den=totals[:,a,3]
        value={}
        for col,name in [(0,'actual'),(2,'residual')]:
            diff=totals[:,a,col]-totals[:,b,col];ds=w@den;boot=np.divide(w@diff,ds,out=np.full(len(w),np.nan),where=ds>0)
            value[name]=dict(value=float(diff.sum()/den.sum()) if den.sum() else None,ci95=np.nanpercentile(boot,[2.5,97.5]).tolist(),simultaneous95=np.nanpercentile(boot,[100*.025/3,100*(1-.025/3)]).tolist())
        contrasts[key]=value
        m=value['residual'];adequate=len(units)>=40 and sum(totals[:,0,3]>0)>=20
        if adequate and m['value'] is not None and abs(m['value'])>=.02 and (m['simultaneous95'][0]>0 or m['simultaneous95'][1]<0):passed.append(key)
    f,known=aggregate(d['events'])
    result=dict(training_games=100,training_positions=len(d['x']),snapshot_opponent_anchors=snapshot_units,paired_declarations=len(units),paired_games=int((totals[:,0,3]>0).sum()),summaries=summaries,contrasts=contrasts,go=bool(passed),passed=passed,policy=policy,units=units,source_checks=source_checks,feature_width=15,anchor_visible_opponent_snapshots=int(known.sum()),feature_position_count=int(known.any(1).sum()),teacher_inputs_used=False,analysis_only_training=True,elapsed_seconds=time.time()-START)
    save(OUT/'training_analysis.json',result)
    with (OUT/'train_anchor_features.npz').open('wb') as out:np.savez_compressed(out,t=f,known=known);out.flush();os.fsync(out.fileno())
    status('training_analysis_complete',go=result['go'],units=len(units),games=result['paired_games'],passed=passed)
    print(json.dumps(dict(summaries=summaries,contrasts=contrasts),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
