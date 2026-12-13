"""Research-only public history summaries and color-suit permutations."""
import csv,hashlib,itertools,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from pifw_tehai_yosoku import feature_names,SCHEMA
from pifw_moderu_seisei import examples
from pifw_research_audit import save
from pifw_maintenance_records import require_free_space
from pifw_dataset_cache import release_pages

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        blocks=0
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block);blocks+=1
            if blocks%16==0 and hasattr(os,'posix_fadvise'):
                os.posix_fadvise(f.fileno(),0,f.tell(),os.POSIX_FADV_DONTNEED)
        if hasattr(os,'posix_fadvise'):os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()
HISTORY_NAMES=[f'last_hand_discard_{t}' for t in range(1,35)]+[
    'last_hand_turn','since_hand_discard','hand_discard_count','recent3_hand_count',
    'total_discard_count','riichi_observed_turn','since_riichi','meld_observed_turn',
    'since_meld','hand_after_riichi','hand_after_meld']
NAMES=feature_names('counts')+HISTORY_NAMES
WIDTH=len(NAMES)
PERMUTATIONS=list(itertools.permutations(range(3)))

def summaries(histories,riichi,melds,reach_seen,meld_seen):
    result=[]
    for seat,h in enumerate(histories):
        n=len(h);positive=[i+1 for i,t in enumerate(h) if t>0]
        last=positive[-1] if positive else 0
        if riichi[seat] and reach_seen[seat] is None:reach_seen[seat]=n
        if melds[seat]>meld_seen[seat][0]:meld_seen[seat]=(melds[seat],n)
        rt=reach_seen[seat];mt=meld_seen[seat][1]
        onehot=[int(last>0 and abs(h[last-1])==t) for t in range(1,35)]
        result.append(onehot+[last,n-last if last else n,len(positive),sum(t>0 for t in h[-3:]),n,
            rt or 0,n-rt if rt is not None else 0,mt or 0,n-mt if mt is not None else 0,
            int(rt is not None and last>rt),int(mt is not None and last>mt)])
    return result

def history_rows(item):
    # Read only public discards/riichi/meld counts. No hidden hand fields enter history features.
    path,meta,info=item;reach_seen=[None]*4;meld_seen=[(0,None)]*4;previous_round=None
    from pifw_moderu_seisei import RED_BASE
    with path.open(encoding='utf-8-sig',newline='') as f,meta.open(encoding='utf-8-sig',newline='') as mf:
        for row,public in zip(csv.DictReader(f),csv.DictReader(mf)):
            current_round=(row['round'],row['honba'])
            if current_round!=previous_round:
                reach_seen=[None]*4;meld_seen=[(0,None)]*4;previous_round=current_round
            histories=[]
            for s in range(4):
                raw=[int(row[f'p{s}_disc_{i}']) for i in range(1,25) if int(row[f'p{s}_disc_{i}'])]
                histories.append([(1 if t>0 else -1)*RED_BASE.get(abs(t),abs(t)) for t in raw])
            aux=summaries(histories,[int(row[f'p{s}_is_reach']) for s in range(4)],
                [int(public[f'p{s}_meld_count']) for s in range(4)],reach_seen,meld_seen)
            for observer in range(4):
                yield [aux[(observer+target+1)%4] for target in range(3)]

def game_arrays(info):
    item=(ROOT/info['csv_path'],ROOT/info['meta_path'],info)
    samples=list(examples([item],'counts',SCHEMA))
    xs,ys,_=zip(*samples);x=np.asarray(xs,np.uint8);y=np.asarray(ys,np.uint8)
    del samples,xs,ys
    h=np.asarray(list(history_rows(item)),np.uint8)
    assert len(x)==len(h)==info['training_rows']*4
    result=np.concatenate([x,h],axis=-1)
    discard_file_cache(path=item[0]);discard_file_cache(path=item[1])
    return result,y

def discard_file_cache(path):
    if hasattr(os,'posix_fadvise'):
        descriptor=os.open(path,os.O_RDONLY)
        try:os.posix_fadvise(descriptor,0,0,os.POSIX_FADV_DONTNEED)
        finally:os.close(descriptor)

def source_hash(path):
    value=sha(path);discard_file_cache(path);return value

def color_indices(permutation):
    """For transformed output positions, return indices in the original input."""
    tile=np.r_[np.concatenate([np.arange(s*9,(s+1)*9) for s in permutation]),np.arange(27,34)]
    index=np.arange(WIDTH)
    groups=['own','dora']+[f'seat{s}_{g}' for s in range(4) for g in ['river','meld']]+['remaining','last_hand_discard']
    for group in groups:
        start=NAMES.index(group+'_1');index[start:start+34]=start+tile
    return index,tile
COLOR_FEATURE_INDICES=np.stack([color_indices(p)[0] for p in PERMUTATIONS])
COLOR_TILE_INDICES=np.stack([color_indices(p)[1] for p in PERMUTATIONS])

def sync(directory):
    for p in Path(directory).rglob('*'):
        if p.is_file():
            with p.open('rb') as f:os.fsync(f.fileno())
    fd=os.open(directory,os.O_RDONLY);os.fsync(fd);os.close(fd)

def cache(role):
    games=json.loads((OUT/'datasets.json').read_text())[role]
    directory=OUT/'arrays'/role;directory.mkdir(parents=True,exist_ok=True)
    rows=sum(g['training_rows'] for g in games)*4
    stamp=dict(ids=[g['game_id'] for g in games],rows=rows,width=WIDTH,feature_names=NAMES,
        source_sha256=sha(Path(__file__)),csv_hashes={g[k]:source_hash(ROOT/g[k]) for g in games for k in ['csv_path','meta_path']})
    complete=directory/'complete.json';progress=directory/'progress.json'
    if complete.exists():
        assert json.loads(complete.read_text())==stamp
        return np.load(directory/'x.npy',mmap_mode='r'),np.load(directory/'y.npy',mmap_mode='r')
    state=json.loads(progress.read_text()) if progress.exists() else dict(stamp=stamp,games=0,rows=0)
    assert state['stamp']==stamp
    if state['games']:
        x=np.load(directory/'x.npy',mmap_mode='r+');y=np.load(directory/'y.npy',mmap_mode='r+')
    else:
        require_free_space(directory,rows*3*(WIDTH+34)+1024**2)
        x=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.uint8,shape=(rows,3,WIDTH))
        y=np.lib.format.open_memmap(directory/'y.npy',mode='w+',dtype=np.uint8,shape=(rows,3,34))
    pos=state['rows']
    for i in range(state['games'],len(games)):
        a,b=game_arrays(games[i]);n=len(a);x[pos:pos+n]=a;y[pos:pos+n]=b;pos+=n
        if (i+1)%10==0 or i+1==len(games):
            x.flush();y.flush();sync(directory)
            release_pages(x,y)
            save(progress,dict(stamp=stamp,games=i+1,rows=pos));print('cache',role,i+1,'/',len(games),flush=True)
    assert pos==rows;save(complete,stamp)
    return x,y

def train_statistics(x,y):
    total=np.zeros(WIDTH,np.float64);squares=total.copy();n=0
    for start in range(0,len(x),2048):
        a=np.asarray(x[start:start+2048],np.float64).reshape(-1,WIDTH)
        total+=a.sum(0);squares+=(a*a).sum(0);n+=len(a)
        release_pages(x)
    mean=total/n;variance=np.maximum(squares/n-mean*mean,0)
    save(OUT/'normalization.json',dict(mean=mean.tolist(),variance=variance.tolist(),rows=n,source='base500 only'))
    return mean,variance

def rare_pools(x,y):
    """One reservoir-selected context per (game,observer,target,hidden hand); train labels only."""
    games=json.loads((OUT/'datasets.json').read_text())['base']
    rng=np.random.default_rng(2026120621);pools=[[],[],[]];offset=0
    for g in games:
        n=g['training_rows']*4;labels=np.asarray(y[offset:offset+n]);reservoir={};counts={}
        for case in range(n):
            observer=case%4
            for j in range(3):
                label=labels[case,j];maximum=int(label.max())
                if maximum<2:continue
                key=(observer,(observer+j+1)%4,label.tobytes())
                counts[key]=counts.get(key,0)+1
                if rng.integers(counts[key])==0:reservoir[key]=(offset*3+case*3+j,min(maximum,4)-2)
        for row,group in reservoir.values():pools[group].append(row)
        offset+=n
        release_pages(y)
    assert all(pools)
    save(OUT/'rare_sampling.json',dict(source='base500 labels only; unique hidden-hand contexts; independent of evaluation',
        groups=['maximum count2','maximum count3','maximum count4'],pool_sizes=list(map(len,pools)),
        replacement_per_batch=16,batch_size=128,group_sampling='uniform over three pools; uniform within a pool',seed=2026120621))
    with (OUT/'arrays/rare_pools.npz').open('wb') as f:
        np.savez(f,**{f'p{i}':np.asarray(p,np.int64) for i,p in enumerate(pools)});f.flush();os.fsync(f.fileno())
    return pools
