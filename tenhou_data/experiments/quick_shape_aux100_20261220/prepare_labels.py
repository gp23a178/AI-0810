"""Recompute labels and cross-check archived shanten on identical sampled states."""
import hashlib,os
from common_new import *
from shape_labels import derive,self_test
def main():
    old=legacy();checks=self_test(old.quick.FEATURES);records={}
    for role,oldrole in [('train','calibration'),('development','threshold')]:
        data=load_public_role(role);target=derive(data['y'],data['x'],old.quick.FEATURES)
        cached=[];cached_y=[]
        marker=read(OLD/'data'/oldrole/'complete.json')
        for g in marker['games']:
            p=OLD/'data'/oldrole/(g['game_id']+'.npz');assert sha(p)==g['npz_sha256']
            with np.load(p) as d:
                n=len(d['x']);seed=int.from_bytes(hashlib.sha256(f'{old.quick.SEED}:{g["game_id"]}'.encode()).digest()[:8],'big')
                ix=np.sort(np.random.default_rng(seed).choice(n,min(n,32),replace=False))
                cached.append(d['shanten'][ix]);cached_y.append(d['y'][ix])
        assert np.array_equal(np.concatenate(cached_y),data['y'])
        assert np.array_equal(np.concatenate(cached),target[:,:,0]),'Recomputed shanten must match independently stored labels'
        p=OUT/f'{role}_teachers.npz'
        with p.open('wb') as out:np.savez_compressed(out,targets=target);out.flush();os.fsync(out.fileno())
        records[role]=dict(shanten_histogram=np.bincount(target[:,:,0].reshape(-1),minlength=7).tolist(),shape_means=target[:,:,1:].mean((0,1)).tolist(),sha256=sha(p),stored_shanten_matches=True)
    save(OUT/'teacher_checks.json',dict(synthetic=checks,roles=records,targets_only=True))
    status('teachers_prepared',roles=records)
if __name__=='__main__':main()
