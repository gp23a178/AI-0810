from joint_common import *
for c in CONFIGS:
 ps=sorted((OUT/'models'/c).glob('*/state.json'))
 print(c,[(p.parent.name,read(p)['epoch'],read(p)['best_epoch'],round(read(p)['best_nll'],7)) for p in ps],
       'completed',len(list((OUT/'models'/c).glob('*/complete.json'))))
 logs=sorted(OUT.glob('train_joint_*.log')) if c=='joint' else []
 if not logs:logs=[OUT/f'train_{c}.log']
 for p in logs:
  if p.exists() and p.stat().st_size:print(p.name,p.read_text().splitlines()[-1])
for name in ('runner.log','parallel_runner.log'):
 p=OUT/name
 if p.exists() and p.stat().st_size:print(name,p.read_text()[-1300:])
p=OUT/'switch_parallel.log'
if p.exists():print('switch',p.read_text().splitlines()[-1])
print('elapsed_min',round((time.time()-START)/60,1),'final_opened',(OUT/'final_index.json').exists(),'complete',(OUT/'completion.json').exists())
