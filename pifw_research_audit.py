"""Audit research data without training, removing caches, or changing model artifacts."""
import argparse, ast, csv, gc, hashlib, importlib.metadata, json, os, re, sys, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tenhou_data/audits/2026-12-04'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
RESULT=[]

def rel(p): return str(Path(p).relative_to(ROOT))
def require(ok,message):
    if not ok: raise ValueError(message)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial.json')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    fd=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def note(level,kind,detail,**kw): RESULT.append(dict(level=level,check=kind,detail=detail,**kw))
def attempt(kind,path,fn):
    try: return fn()
    except Exception as e: note('ERROR',kind,rel(path),error=str(e));return None

def inventory():
    n=0
    for p in (ROOT/'tenhou_data').rglob('*.json'):
        if attempt('json',p,lambda:json.loads(p.read_text(encoding='utf-8-sig'))) is not None:n+=1
    partial=[];empty=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or '.git' in p.parts:continue
        if '.partial' in p.name or p.name.endswith('.tmp'):partial.append(rel(p))
        if p.suffix=='.py':
            if not p.stat().st_size: empty.append(rel(p))
            attempt('syntax',p,lambda:ast.parse(p.read_text(),filename=str(p)))
    note('ERROR' if partial else 'PASS','partial_files','未完了一時ファイル',paths=partial)
    note('ERROR' if empty else 'PASS','empty_python','空のPythonソース',paths=empty)
    caches=[];inodes={}
    for p in (ROOT/'tenhou_data').rglob('*'):
        if not p.is_file():continue
        s=p.stat();inodes[s.st_ino]=s.st_size
        if p.suffix in ['.npy','.npz']:caches.append(dict(path=rel(p),bytes=s.st_size,inode=s.st_ino))
    logs=[]
    for p in (ROOT/'tenhou_data/experiments').rglob('*.log'):
        b=p.read_bytes();text=b.replace(b'\0',b'').decode('utf-8',errors='replace')
        lines=[v for v in text.splitlines() if re.search(r'Traceback|\b(?:Error|Exception|FAIL|FAILED|Killed|Terminated)\b',v)]
        if lines or b'\0' in b:logs.append(dict(path=rel(p),nul_bytes=b.count(b'\0'),error_lines=lines[-8:]))
    note('PASS','json','読めた正式JSON',files=n)
    note('INFO','storage','ハードリンク重複を除く論理容量',bytes=sum(inodes.values()))
    note('INFO','cache_inventory','再生成可能配列。削除せず、スクリプト依存関係を別途確認する',bytes=sum(p['bytes'] for p in caches),files=len(caches),items=caches)
    note('INFO','historical_logs','過去のエラー・中断ログ。現在の失敗とは区別する',items=logs)
    note('INFO','quarantine','復旧履歴として隔離済みのファイル',files=[rel(p) for p in ROOT.rglob('*.invalid')])

def archives():
    with (ROOT/'tenhou_data/download_manifest.csv').open(encoding='utf-8-sig',newline='') as f:entries=list(csv.DictReader(f))
    good=0
    for row in entries:
        p=ROOT/'tenhou_data/archives'/row['zip_filename']
        def check():
            require(sha(p)==row['sha256'],'SHA256 mismatch')
            with zipfile.ZipFile(p) as z:require(z.testzip() is None,'ZIP CRC mismatch')
            return True
        if attempt('archive',p,check):good+=1
        print('Archive checked',good,'/',len(entries),flush=True)
    note('PASS','archives','ZIP全体のSHA256と全メンバーのCRC',checked=good,total=len(entries))

def csv_files():
    from paifu_csv_henkan import REFERENCE_COLUMNS,REFERENCE_EXTRA_COLUMNS
    good=0
    for p in (ROOT/'tenhou_data').rglob('*.done.json'):
        def check():
            m=json.loads(p.read_text());stem=p.name.removesuffix('.done.json')
            for suffix,key,fields in [('.csv','csv_size',REFERENCE_COLUMNS),('.meta.csv','meta_size',REFERENCE_EXTRA_COLUMNS)]:
                data=p.with_name(stem+suffix);require(data.stat().st_size==m[key],'CSV size mismatch')
                with data.open(encoding='utf-8-sig',newline='') as f:
                    reader=csv.reader(f);require(next(reader)==fields,'Header mismatch');rows=sum(1 for _ in reader)
                require(rows==m['rows'],'CSV row count mismatch')
            return True
        if attempt('converted_csv',p,check):good+=1
    note('PASS','converted_csv','変換CSV・補助CSVのサイズ、列、全行数',games=good)

def model_files():
    import numpy as np,tensorflow as tf
    import pifw_count_distribution,pifw_probability_calibration,pifw_context_calibration
    from pifw_tehai_yosoku import HandPredictor,encode_observation,DEFAULT_MODEL_NAME
    from test_pifw_discard_sequence import DiscardSequenceTests
    fixture=DiscardSequenceTests();fixture.setUp();good=[];checkpoints=[]
    for p in sorted((ROOT/'tenhou_data/models').rglob('model.json')):
        def check():
            m=json.loads(p.read_text());require(not set(m['train_game_ids'])&set(m['test_game_ids']),'Train/test overlap')
            obs=fixture.sequence if m['feature_profile']=='discard_sequence' else fixture.observation
            predictor=HandPredictor(p.parent);x,_,remaining,sizes=encode_observation(obs,m['feature_profile'])
            result=predictor.predict(obs);mu=np.array([r['expected_counts'] for r in result['opponents']]);h=np.array([r['assigned_counts'] for r in result['opponents']])
            require(np.isfinite(mu).all() and np.all(mu>=0) and np.all(mu<=np.array(remaining)+1e-6),'Invalid expected counts')
            require(np.array_equal(h.sum(1),sizes) and np.all(h.sum(0)<=remaining),'Invalid allocation')
            model=tf.keras.models.load_model(p.parent/'tehai_yosoku.keras',compile=False)
            batch=np.asarray(x,dtype=np.float32);raw=model(batch,training=False).numpy();output=predictor.serving(features=batch)
            if raw.ndim==3:
                np.testing.assert_allclose(raw,output['count_probabilities'].numpy(),atol=1e-6,rtol=1e-5)
                np.testing.assert_allclose(raw.sum(-1),1,atol=1e-6)
                np.testing.assert_allclose(raw@np.arange(5),output['expected_counts'].numpy(),atol=1e-6,rtol=1e-5)
            else:np.testing.assert_allclose(raw,output['expected_counts'].numpy(),atol=1e-6,rtol=1e-5)
            require(len(json.loads((p.parent/'history.json').read_text())['loss'])==m.get('calibration_epochs',m['epochs']),'Incomplete model history')
            return dict(name=m['model_name'],train_games=len(m['train_game_ids']),test_games=len(m['test_game_ids']))
        result=attempt('model',p,check)
        if result:good.append(result)
        tf.keras.backend.clear_session();gc.collect();print('Model checked',p.parent.name,flush=True)
    for p in (ROOT/'tenhou_data/experiments').rglob('checkpoints/state.json'):
        def check():
            state=json.loads(p.read_text());require(state['completed_epochs']==12,'Unfinished checkpoint')
            require(all(len(v)==12 for v in state['history'].values()),'Incomplete history')
            model=tf.keras.models.load_model(p.parent/state['model_file'])
            if 'optimizer_steps' in state:require(int(model.optimizer.iterations.numpy())==state['optimizer_steps'],'Optimizer state mismatch')
            return rel(p)
        result=attempt('checkpoint',p,check)
        if result:checkpoints.append(result)
        tf.keras.backend.clear_session();gc.collect()
    require(DEFAULT_MODEL_NAME=='pifw_mse_achievement_day','Default model changed')
    note('PASS','models','全モデルの読込、公開局面推論、Keras/SavedModel一致、学習履歴と最終チェックポイント',models=good,checkpoints=checkpoints,default_model=DEFAULT_MODEL_NAME)

def evaluations():
    roots=['archive_holdout_100','context_calibration_base200_cal100/final','context_calibration_base200_cal100/development']
    for name in roots:
        p=ROOT/'tenhou_data/experiments'/name
        def check():
            cfg=json.loads((p/'evaluation_config.json').read_text());records=list((p/'per_game').glob('*.json'))
            require(len(records)==100,'Missing evaluation records')
            for path in records:
                r=json.loads(path.read_text());require(r['config_hash']==cfg['hash'],'Evaluation config mismatch')
                require(len(r['evaluation_case_indices'])==len(set(r['evaluation_case_indices']))==128,'Observation mismatch')
                for s in r['allocated'].values():
                    a=s['all'];require(a['targets']==384 and sum(map(sum,a['matrix']))==13056,'Confusion count mismatch')
            hashes=cfg.get('model_hashes') or json.loads((p/'selection.json').read_text())['frozen_model_hashes']
            for path,value in hashes.items():require(sha(ROOT/path)==value,'Model changed after evaluation: '+path)
            return len(records)
        n=attempt('evaluation',p,check)
        if n:note('PASS','evaluation',name,records=n)

def caches():
    import numpy as np
    from pifw_dataset_cache import preprocessing_hash,release_pages
    good=[]
    for marker in (ROOT/'tenhou_data/experiments').rglob('dataset_complete.json'):
        def check():
            d=marker.parent;m=json.loads(marker.read_text());n=m['rows']
            require(m['source_hash']==preprocessing_hash(),'Feature source hash changed')
            x=np.load(d/'features.npy',mmap_mode='r');y=np.load(d/'labels.npy',mmap_mode='r');e=np.load(d/'events.npy',mmap_mode='r')
            require(x.shape==(n,3,390) and y.shape==(n,3,34) and e.shape==(n,),'Combined shapes differ')
            for start in range(0,n,4096):
                xb=x[start:start+4096];yb=y[start:start+4096]
                require(np.all(yb<=4) and np.all(xb[:,:,-35:-1]<=4),'Invalid count')
                require(np.array_equal(yb.sum(-1),xb[:,:,-1]),'Concealed sizes differ')
                require(np.all(yb.sum(1)<=xb[:,0,-35:-1]),'Labels exceed remaining')
                require(np.all(e[start:start+4096]<=5),'Invalid event')
                release_pages(x,y,e)
            if (d/'shuffle_complete.json').exists():
                s=json.loads((d/'shuffle_complete.json').read_text());order=np.random.default_rng(42).permutation(n)
                require(s['dataset_hash']==sha(marker) and s['order_hash']==hashlib.sha256(order.tobytes()).hexdigest(),'Shuffle stamp differs')
                sx=np.load(d/'shuffled_features.npy',mmap_mode='r');sy=np.load(d/'shuffled_labels.npy',mmap_mode='r')
                require(sx.shape==x.shape and sy.shape==y.shape,'Shuffle shapes differ')
                def row_hashes(a,b):
                    hashes=np.empty((n,32),dtype=np.uint8)
                    for start in range(0,n,4096):
                        stop=min(n,start+4096)
                        for i in range(start,stop):
                            digest=hashlib.sha256(a[i].tobytes()+b[i].tobytes()).digest()
                            hashes[i]=np.frombuffer(digest,dtype=np.uint8)
                        release_pages(a,b)
                    return hashes
                original=row_hashes(x,y);shuffled=row_hashes(sx,sy)
                require(np.array_equal(shuffled,original[order]),'Shuffle contents differ')
                release_pages(x,y,sx,sy)
                del original,shuffled
                release_pages(sx,sy)
            count=0
            for path in d.glob('*.npz'):
                with zipfile.ZipFile(path) as z:require(z.testzip() is None,'NPZ CRC mismatch: '+str(path))
                count+=1
            release_pages(x,y,e)
            return dict(path=rel(d),rows=n,npz_files=count)
        result=attempt('feature_cache',marker,check)
        if result:good.append(result)
        gc.collect();print('Feature cache checked',rel(marker.parent),flush=True)
    note('PASS','feature_caches','全行の枚数制約、全シャッフル順、全NPZ CRC',items=good)

def fixed_values():
    import numpy as np
    progress_path=OUT/'fixed_values_progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if progress.get('version')!=2:progress=dict(version=2,files={})
    pairs=[('calibrated_max_overlap_200/fixed_inputs','complete.json','probabilities.npy','signals.npy',6),('context_calibration_base200_cal100','fixed_inputs_complete.json','fixed_probabilities.npy','fixed_signals.npy',12)]
    checked=[]
    for folder,stamp,pname,fname,width in pairs:
        d=ROOT/'tenhou_data/experiments'/folder;m=json.loads((d/stamp).read_text())
        for name,tail in [(pname,5),(fname,width)]:
            p=d/name
            def check_stream():
                a=np.load(p,mmap_mode='r');require(a.shape==(m['rows'],34,tail) and a.dtype==np.float32,'Fixed array header mismatch')
                offset=a.offset;del a
                fingerprint=[p.stat().st_size,p.stat().st_mtime_ns]
                state=progress['files'].get(rel(p),{})
                start_row=state.get('rows_checked',0) if state.get('fingerprint')==fingerprint else 0
                with p.open('rb') as f:
                    f.seek(offset+start_row*34*tail*4)
                    os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
                    for start in range(start_row,m['rows'],16384):
                        rows=min(16384,m['rows']-start);size=rows*34*tail*4
                        data=f.read(size);require(len(data)==size,'Truncated fixed array')
                        b=np.frombuffer(data,dtype=np.float32).reshape(rows,34,tail)
                        require(np.isfinite(b).all(),'Nonfinite fixed values')
                        if tail==5:require(np.all(b>=0) and np.allclose(b.sum(-1),1,atol=1e-6),'Invalid cached probabilities')
                        os.posix_fadvise(f.fileno(),f.tell()-size,size,os.POSIX_FADV_DONTNEED)
                        progress['files'][rel(p)]=dict(fingerprint=fingerprint,rows_checked=start+rows,total_rows=m['rows'])
                        save(progress_path,progress)
                    require(not f.read(1),'Unexpected trailing array bytes')
                return rel(p)
            result=attempt('fixed_values',p,check_stream)
            if result:checked.append(result)
            progress['complete']=len(checked)==4
            save(progress_path,progress)
            print('Fixed values checked',rel(p),flush=True)
    note('PASS','fixed_values','固定入力4配列を全行順次読み込み、有限値・確率正規化を確認',files=checked)

def fixed_caches():
    import numpy as np
    from pifw_dataset_cache import release_pages
    import tensorflow as tf
    from pifw_tehai_yosoku import model_path,feature_names
    from pifw_probability_calibration import weights_digest,PublicDiscardSignals
    from pifw_context_calibration import PublicContextSignals
    values=json.loads((OUT/'fixed_values.json').read_text())
    require(values['complete'] and values['errors']==0,'Full fixed-value scan not complete')
    base=tf.keras.models.load_model(model_path('pifw_count_distribution_0to4_200')/'tehai_yosoku.keras',compile=False)
    pairs=[('calibrated_max_overlap_200/fixed_inputs','complete.json','probabilities.npy','signals.npy',6),('context_calibration_base200_cal100','fixed_inputs_complete.json','fixed_probabilities.npy','fixed_signals.npy',12)]
    for folder,stamp,pname,fname,width in pairs:
        d=ROOT/'tenhou_data/experiments'/folder
        if not any((d/name).exists() for name in [stamp,pname,fname]):
            note('INFO','fixed_cache_absent',rel(d)+' は未作成・削除済み。推論には不要、再学習時に生成する。')
            continue
        def check():
            m=json.loads((d/stamp).read_text());require(m.get('frozen_hash',m.get('base_hash'))==weights_digest(base),'Frozen hash differs')
            p=np.load(d/pname,mmap_mode='r');f=np.load(d/fname,mmap_mode='r')
            require(p.shape==(m['rows'],34,5) and f.shape==(m['rows'],34,width),'Fixed shapes differ')
            cache=ROOT/'tenhou_data/experiments/high_dan_200/converted_extra/feature_cache' if width==6 else d/'calibration_cache'
            x=np.load(cache/'shuffled_features.npy',mmap_mode='r').reshape(-1,390)
            ix=np.random.default_rng(20261204).choice(len(x),512,replace=False);rows=np.asarray(x[ix],dtype=np.float32)
            np.testing.assert_allclose(p[ix],base(rows,training=False).numpy(),atol=1e-6,rtol=1e-5)
            layer=PublicDiscardSignals(feature_names('counts')) if width==6 else PublicContextSignals(feature_names('counts'))
            np.testing.assert_allclose(f[ix],layer(rows).numpy()[:,:,:width],atol=1e-6)
            release_pages(p,f,x);return True
        if attempt('fixed_cache',d,check):note('PASS','fixed_cache',rel(d),full_value_validation='fixed_values.json',recomputed_rows=512)

def provenance():
    import numpy as np
    from pifw_tehai_yosoku import model_path
    positions={}
    for path in (ROOT/'tenhou_data').rglob('*.done.json'):
        gid=path.name.removesuffix('.done.json');n=json.loads(path.read_text())['rows']
        if gid in positions:require(positions[gid]==n,'Duplicate game with different positions')
        positions[gid]=n
    checked=0
    for path in (ROOT/'tenhou_data/models').rglob('model.json'):
        def check():
            m=json.loads(path.read_text())
            for part in ['train','test']:
                n=sum(positions[g] for g in m[part+'_game_ids'])
                require(m[part+'_positions']==n,part+' position metadata mismatch')
                require(m[part+'_target_rows']==n*12,part+' target row metadata mismatch')
            return True
        if attempt('model_counts',path,check):checked+=1
    names=['pifw_count_distribution_0to4_200','pifw_count_distribution_max_overlap_200']
    require(sha(model_path(names[0])/'tehai_yosoku.keras')==sha(model_path(names[1])/'tehai_yosoku.keras'),'Frozen max-overlap clone differs from base')
    keras_files=list((ROOT/'tenhou_data').rglob('*.keras'))
    for p in keras_files:
        def check_zip():
            with zipfile.ZipFile(p) as z:require(z.testzip() is None,'Keras ZIP CRC failed')
            return True
        attempt('keras_crc',p,check_zip)
    npy_files=list((ROOT/'tenhou_data/experiments').rglob('*.npy'))
    for p in npy_files:
        def check_npy():
            a=np.load(p,mmap_mode='r');expected=np.float32 if p.name in ['probabilities.npy','signals.npy','fixed_probabilities.npy','fixed_signals.npy'] else np.uint8
            require(a.dtype==expected,'Cache dtype differs: '+str(a.dtype));return True
        attempt('cache_dtype',p,check_npy)
    panels=0
    for name in ['max_overlap_200','calibrated_max_overlap_200']:
        directory=ROOT/'tenhou_data/experiments'/name
        result=json.loads((directory/'comparison.json').read_text())
        for panel,label in [('legacy_256','legacy_256'),('stratified_1024','stratified_1024')]:
            records=json.loads((directory/(label+'_case_results.json')).read_text())
            for key,rows in records.items():
                s=result[panel]['models'][key]
                require(len(rows)==s['cases'],'Panel case count differs')
                require(abs(sum(r['matched'] for r in rows)/(3*len(rows))-s['mean_matched_tiles_per_opponent'])<1e-12,'Panel matched score differs')
                hits=sum(r['display_hits'] for r in rows);shown=sum(r['display_shown'] for r in rows)
                require(abs(hits/max(1,shown)-s['display_precision'])<1e-12,'Panel display precision differs')
            panels+=1
    note('PASS','provenance','全モデルの学習/評価件数と元CSV、重みコピー一致、全Keras CRC、配列型、旧8対局評価の個票再集計',models=checked,keras_files=len(keras_files),npy_files=len(npy_files),evaluation_panels=panels)

def main():
    a=argparse.ArgumentParser();a.add_argument('section',choices=['inventory','archives','csv','models','evaluations','caches','fixed_values','fixed','provenance']);args=a.parse_args()
    functions=dict(inventory=inventory,archives=archives,csv=csv_files,models=model_files,evaluations=evaluations,caches=caches,fixed_values=fixed_values,fixed=fixed_caches,provenance=provenance)
    try:functions[args.section]()
    except Exception as e:note('ERROR','audit_execution',args.section,error=str(e))
    result=dict(section=args.section,complete=True,errors=sum(r['level']=='ERROR' for r in RESULT),findings=RESULT,cache_deletions=False,python=sys.version)
    result['packages']={}
    for name in ['tensorflow','numpy','keras','mahjong']:
        for candidate in ([name,'tensorflow-cpu','tensorflow_cpu'] if name=='tensorflow' else [name]):
            try:
                result['packages'][name]=dict(distribution=candidate,version=importlib.metadata.version(candidate));break
            except importlib.metadata.PackageNotFoundError:continue
    save(OUT/(args.section+'.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='findings'},ensure_ascii=False),flush=True)
    for r in RESULT:
        print(r['level'],r['check'],r['detail'],r.get('error',''),flush=True)
    sys.exit(bool(result['errors']))

if __name__=='__main__':main()
