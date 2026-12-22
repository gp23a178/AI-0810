from study import *
fits={f'{c}_{s}':read(OUT/'models'/c/str(s)/'complete.json') for c in CONFIGS for s in SEEDS}
for s in SEEDS:assert fits[f'plain_{s}']['initial']==fits[f'river_{s}']['initial']
chosen=min(CONFIGS,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
seeds={c:min(SEEDS,key=lambda s:fits[f'{c}_{s}']['development_nll']) for c in CONFIGS}
save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,selected=dict(config=chosen,seed=seeds[chosen]),selected_seeds=seeds,
 sources={p.name:sha(p) for p in OUT.glob('*.py')},weights={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*') if p.is_file() and 'checkpoints' not in p.parts},protocol_sha256=sha(OUT/'protocol.json')))
status('models_frozen',selected=chosen)
