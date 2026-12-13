"""External permutation with sequential IO; no change to training examples or draw order."""
import hashlib,json,mmap,os,shutil
import numpy as np
from features import ROOT,OUT,save,sync,sha,release_pages,discard_file_cache
from pifw_maintenance_records import require_free_space

def main():
    directory=OUT/'arrays/base_ordered';directory.mkdir(parents=True,exist_ok=True)
    x=np.load(OUT/'arrays/base/x.npy',mmap_mode='r');y=np.load(OUT/'arrays/base/y.npy',mmap_mode='r')
    x._mmap.madvise(mmap.MADV_SEQUENTIAL);y._mmap.madvise(mmap.MADV_SEQUENTIAL)
    order=np.random.default_rng(42).permutation(len(x))
    config=dict(cases=len(x),x_shape=list(x.shape),y_shape=list(y.shape),
        original_dataset_sha256=sha(OUT/'arrays/base/complete.json'),
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),seed=42,rare_draw_seed=2026120623)
    marker=directory/'complete.json';progress=directory/'progress.json'
    if marker.exists():assert json.loads(marker.read_text())==config;return
    old=json.loads(progress.read_text()) if progress.exists() else dict(config=config,cases=0)
    assert old['config']==config;position=old['cases']
    if position:
        sx=np.load(directory/'x.npy',mmap_mode='r+');sy=np.load(directory/'y.npy',mmap_mode='r+')
    else:
        require_free_space(directory,2*(x.nbytes+y.nbytes)+500*1024**2)
        sx=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.uint8,shape=x.shape)
        sy=np.lib.format.open_memmap(directory/'y.npy',mode='w+',dtype=np.uint8,shape=y.shape)
    bucketdir=directory/'buckets';partition=directory/'partition_complete.json'
    dtype=np.dtype([('destination','<i8'),('x','u1',x.shape[1:]),('y','u1',y.shape[1:])])
    width=65536
    if position<len(order):
        if partition.exists():
            pc=json.loads(partition.read_text());assert pc['config']==config
            first=pc['first'];count=pc['buckets']
        else:
            first=position;count=(len(order)-first+width-1)//width
            require_free_space(directory,(len(order)-first)*(dtype.itemsize+3*(x.shape[-1]+34))+500*1024**2)
            if bucketdir.exists():
                assert bucketdir.resolve().parent==directory.resolve() and bucketdir.resolve().is_relative_to(ROOT.resolve())
                assert not bucketdir.is_symlink() and not any(p.is_symlink() for p in bucketdir.rglob('*'))
                shutil.rmtree(bucketdir)
            bucketdir.mkdir();streams=[(bucketdir/f'{i}.bin').open('wb',buffering=0) for i in range(count)]
            inverse=np.empty(len(order),np.int64);inverse[order]=np.arange(len(order))
            try:
                for start in range(0,len(x),16384):
                    n=min(16384,len(x)-start);dest=inverse[start:start+n];selected=dest>=first
                    if selected.any():
                        records=np.empty(int(selected.sum()),dtype=dtype);records['destination']=dest[selected]
                        records['x']=np.asarray(x[start:start+n])[selected]
                        records['y']=np.asarray(y[start:start+n])[selected]
                        groups=(records['destination']-first)//width
                        for b in np.unique(groups):records[groups==b].tofile(streams[int(b)])
                    release_pages(x,y)
                    for f in streams:
                        os.fsync(f.fileno());os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                    if start%262144==0:print('Partition source cases',start+n,'/',len(x),flush=True)
            finally:
                for f in streams:f.close()
            save(partition,dict(config=config,first=first,buckets=count))
        for b in range(count):
            lo=first+b*width;hi=min(len(order),lo+width);p=bucketdir/f'{b}.bin'
            if hi<=position:
                p.unlink(missing_ok=True);continue
            assert lo==position
            records=np.fromfile(p,dtype=dtype);assert len(records)==hi-lo
            ix=np.argsort(records['destination']);np.testing.assert_array_equal(records['destination'][ix],np.arange(lo,hi))
            sx[lo:hi]=records['x'][ix];sy[lo:hi]=records['y'][ix]
            sx.flush();sy.flush();sync(directory);release_pages(sx,sy);discard_file_cache(p)
            save(progress,dict(config=config,cases=hi));position=hi;p.unlink()
            print('Ordered cases',hi,'/',len(order),flush=True)
    pools=np.load(OUT/'arrays/rare_pools.npz');groups=[pools[f'p{i}'] for i in range(3)]
    steps=(len(x)*3+127)//128;rare_rows=((steps*16+127)//128+1)*128
    rng=np.random.default_rng(2026120623);draws=np.empty(rare_rows,np.int64)
    for start in range(0,rare_rows,128):
        which=rng.integers(0,3,128);ix=np.empty(128,np.int64)
        for group in range(3):
            mask=which==group;ix[mask]=rng.choice(groups[group],int(mask.sum()))
        draws[start:start+128]=ix
    sort=np.argsort(draws,kind='stable');rx=np.empty((rare_rows,x.shape[-1]),np.uint8);ry=np.empty((rare_rows,34),np.uint8)
    xx=x.reshape(-1,x.shape[-1]);yy=y.reshape(-1,34)
    for start in range(0,len(sort),8192):
        dest=sort[start:start+8192];source=draws[dest]
        rx[dest]=xx[source];ry[dest]=yy[source];release_pages(x,y)
        if start%131072==0:print('Rare source rows',start+len(dest),'/',rare_rows,flush=True)
    for name,data in [('rare_x.npy',rx),('rare_y.npy',ry),('rare_indices.npy',draws)]:
        with (directory/name).open('wb') as f:np.save(f,data);f.flush();os.fsync(f.fileno())
        discard_file_cache(directory/name)
    for i in np.random.default_rng(7).choice(len(order),512,replace=False):
        np.testing.assert_array_equal(sx[i],x[order[i]]);np.testing.assert_array_equal(sy[i],y[order[i]])
    for i in np.random.default_rng(8).choice(rare_rows,512,replace=False):
        np.testing.assert_array_equal(rx[i],xx[draws[i]]);np.testing.assert_array_equal(ry[i],yy[draws[i]])
    release_pages(x,y,sx,sy)
    if bucketdir.exists():
        assert not list(bucketdir.iterdir());bucketdir.rmdir()
    save(OUT/'ordered_cache_verification.json',dict(complete=True,case_checks=512,rare_checks=512,
        order_sha256=config['order_sha256'],rare_rows=rare_rows,logical_input_and_label_sequences_unchanged=True))
    save(marker,config);print('Identical case and rare sequences verified',flush=True)

if __name__=='__main__':main()
