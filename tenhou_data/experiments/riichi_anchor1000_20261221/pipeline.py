from study_common import *
import subprocess,fcntl
def run(script,*args,log=None):
 path=OUT/script
 with (OUT/(log or 'pipeline.log')).open('ab',buffering=0) as f:
  p=subprocess.Popen([sys.executable,'-u','-B',str(path),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  code=p.wait()
  if code:raise RuntimeError(f'{script} {args} exit={code}')
def main():
 with (OUT/'pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'completion.json').exists():return
  # A selection launched interactively can finish before this runner starts.
  while not (OUT/'datasets.json').exists():time.sleep(3)
  run('protocol_setup.py')
  for role in ('train','development'):
   if not (OUT/f'{role}_index.json').exists():run('prepare.py','raw',role)
   run('prepare.py','cache',role)
  if not (OUT/'models_frozen.json').exists():
   children=[]
   for config in CONFIGS:
    f=(OUT/f'train_{config}.log').open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'train.py'),config],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    children.append((config,p,f))
   for config,p,f in children:
    code=p.wait();f.close()
    if code:raise RuntimeError(f'training {config} exit={code}')
   run('freeze.py')
  if not (OUT/'final_index.json').exists():run('prepare.py','raw','final')
  run('prepare.py','cache','final')
  keys=[f'{c}_{s}' for s in SEEDS for c in CONFIGS]+['reference_oldcnn','base']
  for i in range(0,len(keys),2):
   children=[]
   for key in keys[i:i+2]:
    f=(OUT/f'score_{key}.log').open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'score.py'),key],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);children.append((key,p,f))
   for key,p,f in children:
    code=p.wait();f.close()
    if code:raise RuntimeError(f'score {key} exit={code}')
  run('report.py')
if __name__=='__main__':
 try:main()
 except Exception as e:status('pipeline_failed',error=repr(e));raise
