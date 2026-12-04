"""Bounded-memory, resumable feature extraction for larger training sets."""
import hashlib
import json
import ast
import mmap
import os
from pathlib import Path
import numpy as np
from pifw_maintenance_records import require_free_space


def cached_dataset(paths, ids, profile, schema, directory):
    from pifw_moderu_seisei import examples
    from pifw_tehai_yosoku import feature_names, encode_observation
    selected=[p for p in paths if p[2]['game_id'] in ids]
    if len(selected) != len(ids) or {p[2]['game_id'] for p in selected} != set(ids):
        raise ValueError('Missing training game files')
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    source_hash=preprocessing_hash()
    width=len(feature_names(profile,schema))
    total=sum(int(info['training_rows'])*4 for _,_,info in selected)
    source_files=hashlib.sha256(json.dumps([[str(p),p.stat().st_size,p.stat().st_mtime_ns,
        m.stat().st_size,m.stat().st_mtime_ns] for p,m,_ in selected]).encode()).hexdigest()
    cache_stamp={'ids':[info['game_id'] for _,_,info in selected], 'source_hash':source_hash,
                 'rows':total,'source_files':source_files}
    complete=directory/'dataset_complete.json'
    if complete.exists():
        saved=json.loads(complete.read_text())
        if saved==cache_stamp:
            print('Reusing complete disk-backed training arrays',flush=True)
            return tuple(np.load(directory/name,mmap_mode='r') for name in ('features.npy','labels.npy','events.npy'))
    require_free_space(directory,total*(3*width+3*34+1)*2)
    x=np.lib.format.open_memmap(directory/'features.npy',mode='w+',dtype=np.uint8,shape=(total,3,width))
    y=np.lib.format.open_memmap(directory/'labels.npy',mode='w+',dtype=np.uint8,shape=(total,3,34))
    e=np.lib.format.open_memmap(directory/'events.npy',mode='w+',dtype=np.uint8,shape=(total,))
    start=0
    for i,item in enumerate(selected,1):
        path,meta,info=item
        fingerprint=json.dumps([str(path),path.stat().st_size,path.stat().st_mtime_ns,
                                meta.stat().st_size,meta.stat().st_mtime_ns,
                                feature_names(profile,schema),source_hash],sort_keys=True)
        key=hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
        cache=directory/(info['game_id']+'-'+key+'.npz')
        if not cache.exists():
            samples=list(examples([item],profile,schema))
            if not samples: raise ValueError('Empty game: '+info['game_id'])
            xs,ys,es=zip(*samples)
            temporary=cache.with_suffix('.partial')
            with temporary.open('wb') as f:
                np.savez(f,x=np.asarray(xs,dtype=np.uint8),y=np.asarray(ys,dtype=np.uint8),e=np.asarray(es,dtype=np.uint8))
            temporary.replace(cache)
            del samples,xs,ys,es
        with np.load(cache) as data:
            count=len(data['e'])
            if count!=int(info['training_rows'])*4:
                raise ValueError('Cached game row count mismatch')
            x[start:start+count]=data['x']; y[start:start+count]=data['y']; e[start:start+count]=data['e']
        start+=count
        x.flush(); y.flush(); e.flush()
        release_pages(x,y,e)
        if i%10==0 or i==len(selected):
            print(f'Cached training games: {i}/{len(selected)} ({start} observer cases)',flush=True)
    complete.write_text(json.dumps(cache_stamp))
    return x,y,e


def shuffled_cases(x,y,order,directory):
    directory=Path(directory)
    marker=directory/'shuffle_complete.json'
    order_hash=hashlib.sha256(order.tobytes()).hexdigest()
    dataset_hash=hashlib.sha256((directory/'dataset_complete.json').read_bytes()).hexdigest()
    shuffle_stamp={'order_hash':order_hash,'shape':list(x.shape),'dataset_hash':dataset_hash}
    if marker.exists() and json.loads(marker.read_text())==shuffle_stamp:
        return np.load(directory/'shuffled_features.npy',mmap_mode='r'),np.load(directory/'shuffled_labels.npy',mmap_mode='r')
    require_free_space(directory,x.nbytes+y.nbytes)
    sx=np.lib.format.open_memmap(directory/'shuffled_features.npy',mode='w+',dtype=x.dtype,shape=x.shape)
    sy=np.lib.format.open_memmap(directory/'shuffled_labels.npy',mode='w+',dtype=y.dtype,shape=y.shape)
    for start in range(0,len(order),2048):
        subset=order[start:start+2048]
        sx[start:start+len(subset)]=x[subset]
        sy[start:start+len(subset)]=y[subset]
    sx.flush(); sy.flush()
    release_pages(x,y,sx,sy)
    marker.write_text(json.dumps(shuffle_stamp))
    return sx,sy


def tensor_chunks(x,y,chunk_rows=8192):
    for start in range(0,len(x),chunk_rows):
        yield np.array(x[start:start+chunk_rows]),np.array(y[start:start+chunk_rows])
        release_pages(x,y)


def release_pages(*arrays):
    for array in arrays:
        mapping=getattr(array,'_mmap',None)
        if mapping is not None:
            mapping.madvise(mmap.MADV_DONTNEED)
            descriptor=os.open(array.filename,os.O_RDONLY)
            try:
                os.posix_fadvise(descriptor,0,0,os.POSIX_FADV_DONTNEED)
            finally:
                os.close(descriptor)


def preprocessing_hash():
    pieces=[]
    for filename,names in [('pifw_moderu_seisei.py',{'examples'}),
                           ('pifw_tehai_yosoku.py',{'feature_names','encode_observation'})]:
        source=Path(__file__).with_name(filename).read_text()
        tree=ast.parse(source)
        pieces.extend(ast.get_source_segment(source,node) for node in tree.body
                      if isinstance(node,ast.FunctionDef) and node.name in names)
    return hashlib.sha256(''.join(pieces).encode()).hexdigest()
