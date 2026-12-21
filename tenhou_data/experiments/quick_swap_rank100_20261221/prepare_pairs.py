"""Generate fixed rank pairs on train100, no development/final labels."""
import os,time
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
from pifw_overlap_allocation import allocate_max_expected_overlap,model_expected_overlap
from pairs import construct_one,self_test,MAX_PAIRS
def main():
    checks=self_test();d=load_public_role('train');f=load_features('train')
    directory=OUT.parent/'quick_rank_cnn100/models/rank_cnn24/2026121302'
    fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    ps=[]
    for start in range(0,len(d['y']),256):
        ps.append(fn(public_features=tf.constant(f['t'][start:start+256]),public_log_prior=tf.constant(f['prior'][start:start+256]),frozen_probabilities=tf.constant(f['base'][start:start+256]))['count_probabilities'].numpy())
    p=np.concatenate(ps);n=len(p)
    h=np.asarray([allocate_max_expected_overlap(p[i],d['x'][i,-35:-1].astype(int),d['extra'][i,:3].astype(int))[0] for i in range(n)],np.uint8)
    ix=np.zeros((n,MAX_PAIRS,4),np.int32);sign=np.zeros_like(ix,np.int8);mask=np.zeros((n,MAX_PAIRS),np.float32);gain=np.zeros_like(mask,np.uint8);kind=np.zeros_like(gain);counts=[]
    for i in range(n):
        entries,total=construct_one(h[i],d['y'][i],d['x'][i,-35:-1].astype(int),np.random.default_rng(SEED+i));counts.append(total)
        for j,(item,candidate) in enumerate(entries):
            ix[i,j]=item[0];sign[i,j]=item[1];mask[i,j]=1;gain[i,j]=item[2];kind[i,j]=item[3]
            if i<16:
                tails=np.flip(np.cumsum(np.flip(p[i,...,1:],-1),-1),-1).reshape(-1)
                delta=(tails[ix[i,j]]*sign[i,j]).sum()
                assert np.isclose(delta,model_expected_overlap(candidate,p[i])-model_expected_overlap(h[i],p[i]),atol=2e-6)
    with (OUT/'train_pairs.npz').open('wb') as out:np.savez_compressed(out,indices=ix,signs=sign,mask=mask,gain=gain,kind=kind,baseline_hands=h);out.flush();os.fsync(out.fileno())
    assert mask.sum()>0
    record=dict(training_games=100,positions=n,total_pairs=int(mask.sum()),positions_with_pairs=int((mask.sum(1)>0).sum()),max_per_position=MAX_PAIRS,mean_possible_pairs=float(np.mean(counts)),within_seat_pairs=int(((kind==0)&(mask>0)).sum()),cross_seat_pairs=int(((kind==1)&(mask>0)).sum()),teacher_gains={str(k):int(((gain==k)&(mask>0)).sum()) for k in (1,2)},training_data_only=True,synthetic=checks,score_delta_verified=True,pairs_sha256=sha(OUT/'train_pairs.npz'),generator='fixed prior CNN seed2026121302, already trained on same update100',generator_hashes={str(q.relative_to(ROOT)):sha(q) for q in (directory/'saved_model').rglob('*') if q.is_file()})
    save(OUT/'pair_checks.json',record);status('pairs_prepared',pairs=record['total_pairs'],covered=record['positions_with_pairs'])
if __name__=='__main__':main()
