from joint_common import *
import subprocess,fcntl
def run(script,*args):
 with (OUT/'pipeline.log').open('ab',buffering=0) as f:
  p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  code=p.wait()
  if code:raise RuntimeError(f'{script} {args} exit={code}')
def wait_or_train(config):
 while True:
  with (OUT/f'train_{config}.lock').open('a+') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:busy=True
   else:busy=False;fcntl.flock(lock,fcntl.LOCK_UN)
  if not busy:break
  time.sleep(3)
 if not all((OUT/'models'/config/str(s)/'complete.json').exists() for s in SEEDS):run('train.py',config)
def main():
 with (OUT/'pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'completion.json').exists():return
  if not (OUT/'models_frozen.json').exists():
   for config in CONFIGS:wait_or_train(config)
   run('freeze.py')
  if not (OUT/'final_index.json').exists():run('prepare.py','raw','final')
  run('prepare.py','cache','final')
  keys=[f'{c}_{s}' for s in SEEDS for c in CONFIGS]+[f'initial_{s}' for s in SEEDS]
  for i in range(0,len(keys),2):
   jobs=[]
   for key in keys[i:i+2]:
    f=(OUT/f'score_{key}.log').open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'score.py'),key],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);jobs.append((key,p,f))
   for key,p,f in jobs:
    code=p.wait();f.close()
    if code:raise RuntimeError(f'score {key} exit={code}')
  run('report.py')
if __name__=='__main__':
 try:main()
 except Exception as e:status('pipeline_failed',error=repr(e));raise
