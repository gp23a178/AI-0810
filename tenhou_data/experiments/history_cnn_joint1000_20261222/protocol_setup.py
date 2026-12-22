from joint_common import *
def main():
 if (OUT/'protocol.json').exists():return
 smoke=read(OUT/'smoke_checks.json');assert smoke['initial_public_parity'] and smoke['nonzero_body_gradient']
 split=read(OUT/'datasets.json');origin=read(PREV/'datasets.json')
 for role in ('train','development'):assert split[role]==origin[role]
 previous=read(PREV/'completion.json');assert previous['complete'] and read(PREV/'finalization_repair.json')['resolved']
 deps={}
 for folder in [OLD,PREV,OUT.parent/'quick_rank_cnn100',OUT.parent/'quick_river_timing100',OUT.parent/'quick_methods100',OUT.parent/'quick_behavior100']:
  for p in folder.glob('*.py'):deps[str(p.relative_to(ROOT))]=sha(p)
 for p in [OLD/'normalization.json',OLD/'probability_calibration.json',OLD/'models/history_joint/best.weights.h5',PREV/'datasets.json']:
  deps[str(p.relative_to(ROOT))]=sha(p)
 for s in SEEDS:
  p=PREV/'models/control'/str(s)/'best.weights.h5';deps[str(p.relative_to(ROOT))]=sha(p)
 data={}
 for role in ('train','development'):
  prepared=read(PREV/f'{role}_prepared.json')
  for k,v in prepared['files'].items():assert sha(PREV/'cache'/role/(k+'.npy'))==v['sha256']
  data[role]=prepared
 save(OUT/'protocol.json',dict(start_timestamp=START,time_limit=None,user_authorized_body_updates=True,user_overrode_prior_60min=True,
  configs=CONFIGS,seeds=SEEDS,training_games=1000,development_games=200,final_games=200,
  data=data,max_positions_per_game=32,parent_study=str(PREV),shared_pretraining=dict(body_games=2000,body_calibration_games=100,cnn_games=1000,cnn_previous_epochs=80),
  warm_start='same previous control CNN best checkpoint for each paired seed; original pretrained body for both; no new independent training games',
  objective='hand-count CE + .05 KL against unchanged original calibrated body probabilities',
  input='same causal public observation, own hand and event prefix; probability-derived CNN columns reconstructed differentiably from live body',
  teacher='opponent hands are labels only; no teacher decoder inputs during optimization or inference; zero dummy used solely to instantiate saved unused decoder variables',
  body_dropout='training=False in both branches to isolate parameter updating, while gradient recording remains enabled',
  additional_epochs=20,include_epoch0_in_selection=True,
  global_batch=128,microbatch=16,gradient_accumulation='weighted by actual microbatch size; clip per parameter group only after accumulation',
  order='same per-seed epoch permutation; length-sort within each global batch; padding cropped without dropping any past event',
  optimizer='AdamW',head_learning_rate=.0001,body_learning_rate=.00001,learning_rate_schedule='cosine to .1 of initial over20 epochs',
  weight_decay=.0001,gradient_clip_each_group=1.,
  parameters=dict(total_body=smoke['body_total_parameters'],head=4613,optimized_body_joint=smoke['body_optimized_parameters'],optimized_body_frozen=0),
  unused_pretrained_heads='shanten, ron, union and teacher autoregressive decoder are not trained or used for displayed predictions',
  primary='joint minus frozen mean match count, three seed score mean',secondary='same difference among publicly riichi opponents',
  confidence='10000 paired whole-game bootstrap; marginal95 and family2 simultaneous95 for overall/riichi, conditional on3 seeds',
  selection='minimum development count NLL epoch including epoch0; config mean over3 seeds; single seed minimum NLL within each config',
  final_policy='fresh200 ID/XML historical exclusions; all model weights, selection and evaluation sources frozen before final extraction',
  display='same maximum expected overlap allocation, exact public concealed count, same-kind<=4, shared remaining supply across3 opponents',
  baseline_hashes=baseline_hashes(),previous_sources_and_weights=deps,production_changes=False,
  fixed_original_body_temperature=read(OLD/'probability_calibration.json')['history_joint']['count_temperature']))
 status('protocol_frozen',additional_epochs=20,seeds=SEEDS,global_batch=128)
if __name__=='__main__':main()
