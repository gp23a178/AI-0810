"""Bounded-memory driver and paired whole-game analysis."""
import sys,subprocess,time
from common_new import *
def main():
    evaluation=read(OUT/'evaluation_frozen.json');frozen=read(OUT/'models_frozen.json')
    assert sha(OUT/'score.py')==evaluation['score_sha256']
    assert sha(OUT/'protocol.json')==frozen['protocol_sha256']
    assert sha(OUT/'train_pairs.npz')==read(OUT/'protocol.json')['pairs_sha256']
    for name,h in frozen['export_hashes'].items():assert sha(OUT/name)==h
    for name,h in read(OUT/'protocol.json')['sources'].items():assert sha(ROOT/name)==h
    keys=[f'{config}_{seed}' for config in NAMES for seed in SEEDS]+['frozen_base']+[f'previous_cnn_{seed}' for seed in SEEDS]
    rows={};strata={};counts={};cals={}
    for key in keys:
        assert remaining()>240
        subprocess.run([sys.executable,'-u','-B',str(OUT/'score_one.py'),key],check=True)
        path=OUT/'predictions'/(key+'.npz');assert sha(path)==read(path.with_suffix('.json'))['sha256']
        with np.load(path) as z:rows[key]=z['game_metrics'];strata[key]=z['stratum_metrics'];counts[key]=z['count_confusion'];cals[key]=z['calibration_game']
        status('scored_models',completed=len(rows),total=len(keys))
    ng=50;w=np.random.default_rng(SEED+100).multinomial(ng,np.full(ng,1/ng),size=10000).astype(float)
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
    old=legacy()
    def summary(r,s,cm,cal):
        ans=dict(matches=metric(r[:,0],r[:,1]),match_fraction=metric(r[:,0],r[:,5]),count_nll=metric(r[:,2],r[:,3]),expected_count_mae=metric(r[:,4],r[:,3]),complete_hand_accuracy=metric(r[:,6],r[:,1]),over_size_count=int(r[:,7].sum()),missed_first_per_hand=metric(r[:,8],r[:,1]),missed_later_per_hand=metric(r[:,9],r[:,1]),surplus_absent_per_hand=metric(r[:,10],r[:,1]),total_missing_per_hand=metric(r[:,11],r[:,1]),strata={},counts={},calibration={})
        for si,name in enumerate(old.STRATA):
            a=s[:,si];ans['strata'][name]=dict(hands=int(a[:,1].sum()),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]))
        for k in range(5):
            ans['counts'][str(k)]=dict(true_cells=int(cm[:,k,:].sum()),predicted_cells=float(cm[:,:,k].sum()),exact_correct=float(cm[:,k,k].sum()),exact_recall=metric(cm[:,k,k],cm[:,k,:].sum(-1)),exact_precision=metric(cm[:,k,k],cm[:,:,k].sum(-1)))
        for k in range(4):
            total=cal[:,k].sum(1);ans['calibration'][str(k+1)]=dict(expected_events=float(total[:,1].sum()),actual_events=int(total[:,2].sum()),brier=metric(total[:,3],total[:,0]),bins=[dict(cells=int(cal[:,k,j,0].sum()),mean_probability=metric(cal[:,k,j,1],cal[:,k,j,0]),actual_rate=metric(cal[:,k,j,2],cal[:,k,j,0])) for j in range(7)])
        return ans
    result=dict(test_games=50,positions=1600,opponent_hands=4800,training_games=100,development_games=100,frozen_backbone_games=2000,seeds=list(SEEDS),fits=frozen['fits'],selected_on_development=frozen['selected'],models={},references={},primary_contrasts={},uncertainty='10000 paired whole-game bootstrap, simultaneous95 family2, conditional on3 seeds; mean metrics not probability ensemble')
    values={}
    for config in NAMES:
        kk=[f'{config}_{seed}' for seed in SEEDS];r=np.mean([rows[k] for k in kk],0);values[config]=r
        m=summary(r,np.mean([strata[k] for k in kk],0),np.mean([counts[k] for k in kk],0),np.mean([cals[k] for k in kk],0));m.update(name=NAMES[config],per_seed_matches=[float(rows[k][:,0].sum()/rows[k][:,1].sum()) for k in kk],parameters=4301);result['models'][config]=m
    for name,kk in [('frozen_base',['frozen_base']),('previous_cnn',[f'previous_cnn_{s}' for s in SEEDS])]:
        r=np.mean([rows[k] for k in kk],0);values[name]=r
        result['references'][name]=summary(r,np.mean([strata[k] for k in kk],0),np.mean([counts[k] for k in kk],0),np.mean([cals[k] for k in kk],0))
    def contrast(a,b,family):
        den=values[b][:,1];d=values[a][:,0]-values[b][:,0];boot=(w@d)/(w@den)
        return dict(value=float(d.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),simultaneous95=np.percentile(boot,[.025/family*100,(1-.025/family)*100]).tolist())
    for config in ('weak','medium'):
        result['primary_contrasts'][config+'_minus_control']=contrast(config,'control',2)
    result['secondary_contrasts']={'medium_minus_weak':contrast('medium','weak',1)}
    result['vs_previous_cnn']={c:contrast(c,'previous_cnn',3) for c in NAMES}
    result['elapsed_seconds_at_scoring']=time.time()-START
    assert baseline_hashes()==read(OUT/'datasets.json')['baseline_hashes']
    save(OUT/'results.json',result);status('analysis_complete')
if __name__=='__main__':main()
