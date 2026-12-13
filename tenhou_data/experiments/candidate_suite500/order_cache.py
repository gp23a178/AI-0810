"""Materialize existing case and rare-draw sequences; preserve the training examples exactly."""
import hashlib,json,mmap,os
import numpy as np
from features import OUT,save,sync,sha,release_pages
from pifw_maintenance_records import require_free_space

def main():
    directory=OUT/'arrays/base_ordered';directory.mkdir(parents=True,exist_ok=True)
    x=np.load(OUT/'arrays/base/x.npy',mmap_mode='r');y=np.load(OUT/'arrays/base/y.npy',mmap_mode='r')
    x._mmap.madvise(mmap.MADV_RANDOM);y._mmap.madvise(mmap.MADV_RANDOM)
    order=np.random.default_rng(42).permutation(len(x))
    config=dict(cases=len(x),x_shape=list(x.shape),y_shape=list(y.shape),
        original_dataset_sha256=sha(OUT/'arrays/base/complete.json'),
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),seed=42,rare_draw_seed=2026120623)
    marker=directory/'complete.json';progress=directory/'progress.json'
    if marker.exists():assert json.loads(marker.read_text())==config;return
    old=json.loads(progress.read_text()) if progress.exists() else dict(config=config,cases=0)
    assert old['config']==config
    if old['cases']:
        sx=np.load(directory/'x.npy',mmap_mode='r+');sy=np.load(directory/'y.npy',mmap_mode='r+')
    else:
        require_free_space(directory,x.nbytes+y.nbytes+400*1024**2+1024**2)
        sx=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.uint8,shape=x.shape)
        sy=np.lib.format.open_memmap(directory/'y.npy',mode='w+',dtype=np.uint8,shape=y.shape)
    for start in range(old['cases'],len(order),2048):
        ix=order[start:start+2048];sx[start:start+len(ix)]=x[ix];sy[start:start+len(ix)]=y[ix]
        release_pages(x,y)
        if start%20480==0 or start+len(ix)==len(order):
            sx.flush();sy.flush();sync(directory);release_pages(sx,sy)
            save(progress,dict(config=config,cases=start+len(ix)))
            if start%204800==0:print('Ordered cases',start+len(ix),'/',len(order),flush=True)
    with np.load(OUT/'arrays/rare_pools.npz') as data:groups=[data[f'p{i}'] for i in range(3)]
    steps=(len(x)*3+127)//128;rare_rows=((steps*16+127)//128+1)*128
    # The original rare generator resets this seed for each epoch and emits chunks of 128.
    rng=np.random.default_rng(2026120623);xx=x.reshape(-1,x.shape[-1]);yy=y.reshape(-1,34)
    rx=np.lib.format.open_memmap(directory/'rare_x.npy',mode='w+',dtype=np.uint8,shape=(rare_rows,x.shape[-1]))
    ry=np.lib.format.open_memmap(directory/'rare_y.npy',mode='w+',dtype=np.uint8,shape=(rare_rows,34))
    draws=np.lib.format.open_memmap(directory/'rare_indices.npy',mode='w+',dtype=np.int64,shape=(rare_rows,))
    for start in range(0,rare_rows,128):
        which=rng.integers(0,3,128);ix=np.empty(128,np.int64)
        for group in range(3):
            mask=which==group;ix[mask]=rng.choice(groups[group],int(mask.sum()))
        rx[start:start+128]=xx[ix];ry[start:start+128]=yy[ix];draws[start:start+128]=ix
        release_pages(x,y)
        if start%16384==0 or start+128==rare_rows:
            rx.flush();ry.flush();draws.flush();sync(directory);release_pages(rx,ry,draws)
            if start%131072==0:print('Ordered rare draws',start+128,'/',rare_rows,flush=True)
    for i in np.random.default_rng(7).choice(len(order),512,replace=False):
        np.testing.assert_array_equal(sx[i],x[order[i]]);np.testing.assert_array_equal(sy[i],y[order[i]])
    for i in np.random.default_rng(8).choice(rare_rows,512,replace=False):
        np.testing.assert_array_equal(rx[i],xx[draws[i]]);np.testing.assert_array_equal(ry[i],yy[draws[i]])
    release_pages(x,y,sx,sy,rx,ry,draws)
    save(OUT/'ordered_cache_verification.json',dict(complete=True,case_checks=512,rare_checks=512,
        order_sha256=config['order_sha256'],rare_rows=rare_rows,logical_input_and_label_sequences_unchanged=True))
    save(marker,config);print('Identical seed42 order and rare draw sequence verified',flush=True)

if __name__=='__main__':main()
