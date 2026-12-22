from joint_common import *
def main():
 if (OUT/'models_frozen.json').exists():return
 fits={f'{c}_{s}':read(OUT/'models'/c/str(s)/'complete.json') for c in CONFIGS for s in SEEDS}
 for s in SEEDS:
  f,j=fits[f'frozen_{s}'],fits[f'joint_{s}']
  assert f['initial']==j['initial']
  assert f['frozen_body_unchanged'] and f['epochs']==j['epochs']==20
  assert f['export_parity'] and j['export_parity']
 selected_per_config={c:min(SEEDS,key=lambda s:fits[f'{c}_{s}']['development_nll']) for c in CONFIGS}
 chosen=min(CONFIGS,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
 save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,selected_per_config=selected_per_config,
  selected=dict(config=chosen,seed=selected_per_config[chosen]),protocol_sha256=sha(OUT/'protocol.json'),
  sources={p.name:sha(p) for p in OUT.glob('*.py')},
  exports={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*') if p.is_file() and 'checkpoints' not in p.parts}))
 status('models_frozen',selected=chosen,selected_seeds=selected_per_config)
if __name__=='__main__':main()
