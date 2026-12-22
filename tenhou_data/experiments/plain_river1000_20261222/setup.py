from study import *
def main():
 p=OUT/'protocol.json'
 if p.exists():return
 ds=read(OUT/'datasets.json');origin=read(PREV/'datasets.json')
 for r in ('train','development'):
  assert ds[r]==origin[r]
  recorded=read(PREV/f'{r}_prepared.json')['files']
  for k in ('x','extra','y','game'):assert sha(PREV/'cache'/r/(k+'.npy'))==recorded[k]['sha256']
 a=data('train');g=a['g'];mean=g.mean(0,dtype=np.float64);scale=1/np.sqrt(np.maximum(g.var(0,dtype=np.float64),1e-4))
 save(OUT/'normalization.json',dict(mean=mean.tolist(),scale=scale.tolist(),fit_role='train only',positions=len(g)))
 save(p,dict(start=START,configs=CONFIGS,seeds=SEEDS,pretraining=False,pretrained_games=0,
  train_games=1000,development_games=200,final_games=200,train_positions=len(g),max_positions_per_game=32,
  raw_inputs='390 public observation fields plus first20 public context fields; no past model predictions, heuristic safe masks, sequence Transformer, CNN, auxiliary targets or distillation',
  only_difference='four same-suit river counts at offsets -2,-1,+1,+2 relative to each predicted tile; honors have zero neighbor inputs',
  model='ordinary dense256 GELU dropout.1 dense256 GELU dropout.1 dense510; bias-free shared4->16->5 neighbor branch, input identically zero in baseline; initial last neighbor layer zero in both',
  shared_initial_weights=True,loss='unweighted0..4 categorical NLL with identical public impossible-count mask',
  optimizer='AdamW .001, weight_decay .0001, global_clip1, batch128,120epochs, cosine to .00005',
  selection='minimum development NLL checkpoint; same fixed120 training epochs, then config3seed mean NLL and minimum seed NLL; no final selection',
  display='same maximum expected overlap allocation; exact public concealed size; shared remaining supply and same-kind max4',
  primary='river minus plain mean match count across3 seed scores',secondary='publicly riichi subset',
  confidence='10000 paired whole-game bootstrap; marginal95 and family2 simultaneous95, conditional on3 seeds; not ensemble',
  parent_data_manifest_sha256=sha(PREV/'datasets.json'),baseline_hashes=baseline_hashes(),
  raw_data_hashes={r:{k:sha(PREV/'cache'/r/(k+'.npy')) for k in ('x','extra','y','game')} for r in ('train','development')}))
 status('protocol_frozen',pretraining=False,train_games=1000)
if __name__=='__main__':main()
