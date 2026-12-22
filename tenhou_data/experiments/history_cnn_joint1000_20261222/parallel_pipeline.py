from joint_common import *
import fcntl,subprocess
def busy(seed):
 with (OUT/f'worker_joint_{seed}.lock').open('a+') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return True
  return False
def launch(seed):
 f=(OUT/f'train_joint_{seed}.log').open('ab',buffering=0)
 p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'seed_worker.py'),str(seed)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 return p,f
def main():
 with (OUT/'parallel.lock').open('a+') as outer:
  fcntl.flock(outer,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'completion.json').exists():return
  if not (OUT/'models_frozen.json').exists():
   assert all((OUT/'models/frozen'/str(s)/'complete.json').exists() for s in SEEDS)
   with (OUT/'pipeline.lock').open('a+') as plock,(OUT/'train_joint.lock').open('a+') as jlock:
    fcntl.flock(plock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(jlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs={};adopt=[]
    for seed in SEEDS:
     if (OUT/'models/joint'/str(seed)/'complete.json').exists():continue
     if busy(seed):adopt.append(seed)
     else:jobs[seed]=launch(seed)
    failures=[]
    for seed,(p,f) in jobs.items():
     code=p.wait();f.close()
     if code:failures.append((seed,code))
    for seed in adopt:
     while busy(seed):time.sleep(3)
     if not (OUT/'models/joint'/str(seed)/'complete.json').exists():
      p,f=launch(seed);code=p.wait();f.close()
      if code:failures.append((seed,code))
    if failures:raise RuntimeError(f'Seed worker failures: {failures}')
  with (OUT/'parallel_pipeline.log').open('ab',buffering=0) as f:
   code=subprocess.run([sys.executable,'-u','-B',str(OUT/'pipeline.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
  if code:raise RuntimeError(f'Final pipeline exit={code}')
if __name__=='__main__':
 try:main()
 except Exception as e:status('parallel_pipeline_failed',error=repr(e));raise
