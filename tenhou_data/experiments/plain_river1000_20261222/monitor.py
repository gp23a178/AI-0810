from study import *
for c in CONFIGS:
 print(c,[(p.parent.name,read(p)['epoch'],read(p)['best_epoch'],round(read(p)['best'],6)) for p in sorted((OUT/'models'/c).glob('*/state.json'))])
 p=OUT/f'train_{c}.log'
 if p.exists() and p.stat().st_size:print(p.read_text().splitlines()[-1])
for n in ('runner.log','pipeline.log'):
 p=OUT/n
 if p.exists():print(n,p.read_text()[-900:])
print('complete',(OUT/'completion.json').exists(),'elapsed_min',round((time.time()-START)/60,1))
