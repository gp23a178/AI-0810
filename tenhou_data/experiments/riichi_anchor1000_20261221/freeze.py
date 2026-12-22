from study_common import *
def freeze():
 if (OUT/'models_frozen.json').exists():return
 fits={f'{c}_{s}':read(OUT/'models'/c/str(s)/'complete.json') for c in CONFIGS for s in SEEDS}
 for s in SEEDS:assert fits[f'control_{s}']['initial_weights_sha256']==fits[f'anchor_{s}']['initial_weights_sha256']
 selected_per_config={c:min(SEEDS,key=lambda s:fits[f'{c}_{s}']['development_nll']) for c in CONFIGS}
 chosen=min(CONFIGS,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
 save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,
  selected=dict(config=chosen,seed=selected_per_config[chosen]),selected_per_config=selected_per_config,
  protocol_sha256=sha(OUT/'protocol.json'),sources={p.name:sha(p) for p in OUT.glob('*.py')},
  exports={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*') if p.is_file() and 'checkpoints' not in p.parts}))
 status('models_frozen',selected=chosen,seeds=selected_per_config)
if __name__=='__main__':freeze()
