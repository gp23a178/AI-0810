from study import *
import subprocess,fcntl
def run(name,*args):
 with (OUT/'pipeline.log').open('ab',buffering=0) as f:
  code=subprocess.run([sys.executable,'-u','-B',str(OUT/name),*args],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT).returncode
 assert code==0,(name,args,code)
def main():
 with (OUT/'pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'completion.json').exists():return
  while not (OUT/'datasets.json').exists():time.sleep(3)
  run('setup.py')
  if not (OUT/'models_frozen.json').exists():
   if not (OUT/'smoke_checks.json').exists():run('smoke.py')
   jobs=[]
   for c in CONFIGS:
    f=(OUT/f'train_{c}.log').open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'train.py'),c],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT);jobs.append((c,p,f))
   failed=[]
   for c,p,f in jobs:
    code=p.wait();f.close()
    if code:failed.append((c,code))
   assert not failed,failed
   run('freeze.py')
  if not (OUT/'final_index.json').exists():run('prepare.py','raw')
  run('cache_final.py')
  keys=[f'{c}_{s}' for s in SEEDS for c in CONFIGS]
  for i in range(0,len(keys),2):
   jobs=[]
   for k in keys[i:i+2]:
    f=(OUT/f'score_{k}.log').open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'score.py'),k],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT);jobs.append((k,p,f))
   for k,p,f in jobs:
    code=p.wait();f.close();assert code==0,(k,code)
  run('report.py')
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=repr(e));raise
