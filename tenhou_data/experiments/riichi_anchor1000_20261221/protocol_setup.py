from study_common import *
def main():
 if (OUT/'protocol.json').exists():return
 original=OUT.parent/'quick_rank_cnn100'
 sources={str(p.relative_to(ROOT)):sha(p) for folder in [original,OLD,OUT.parent/'quick_river_timing100'] for p in folder.glob('*.py')}
 sources[str(original/'models/rank_cnn24/2026121302/best.weights.h5')]=sha(original/'models/rank_cnn24/2026121302/best.weights.h5')
 sources[str(OLD/'models/history_joint/best.weights.h5')]=sha(OLD/'models/history_joint/best.weights.h5')
 save(OUT/'protocol.json',dict(start_timestamp=START,time_limit=None,user_overrode_previous_60_minutes=True,
  training_games=1000,development_games=200,final_games=200,max_positions_per_game=32,seeds=SEEDS,configs=CONFIGS,
  frozen_body_games=2000,frozen_body_calibration_games=100,body_temperature=read(OLD/'probability_calibration.json')['history_joint']['count_temperature'],
  nominal_parameters=4613,effective_feature_counts=dict(control=136,anchor=151),input_features=155,
  identical_initial_weights=True,extra_kernels_initially_zero=True,
  anchors=dict(declaration='first observed own discard after first REACH flag0',pre='tedashi among three preceding self-discard turns',post='latest three observed tsumogiri after declaration',neighborhood_offsets=[-2,-1,0,1,2],honors='self only',count_scale=.25,unobserved_anchor='all zeros'),
  optimization=dict(optimizer='AdamW',learning_rate=.0005,weight_decay=.0001,batch=128,loss='count CE + .05 KL to frozen base',gradient_clip=1.,
   min_epochs=25,max_epochs=80,improvement_epsilon=1e-5,patience=12,lr_reduce_after_each_bad_epochs=5,lr_factor=.5,min_lr=1e-5,
   save_best='absolute minimum development NLL',stop='after >=25 epochs and >=12 epochs without improvement exceeding epsilon, or epoch80'),
  selection='mean development NLL across seeds for configuration; minimum development NLL seed within each configuration; never final',
  sampling='fresh uniform games after historical ID/XML exclusions; no outcome or anchor count selection',
  evaluation='same constrained maximum expected overlap, exact public concealed counts, 0..4 and shared remaining supply',
  primary='anchor minus control mean match count over all opponent hands, three seed score mean',
  secondary='same contrast in publicly riichi opponent hands, specified before final',
  confidence='whole-game paired 10000-replicate bootstrap, marginal95 and simultaneous95 for family2 overall/riichi; conditional on 3 seeds, not 3x game count',
  other_strata='descriptive: discard phase, meld status, anchor visible; not subgroup tuning',
  final_policy='extract and open final labels only after all models, selection and evaluation sources frozen',
  old_reference=dict(path=str(original/'models/rank_cnn24/2026121302'),additional_games=100,previous_epochs='development-selected within25 with old time guards',role='reference only, training quantity differs'),
  baseline_hashes=baseline_hashes(),frozen_previous_sources_and_weights=sources,production_changes=False))
 status('protocol_frozen')
if __name__=='__main__':main()
