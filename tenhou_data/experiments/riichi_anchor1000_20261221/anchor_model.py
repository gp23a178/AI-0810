import numpy as np
from study_common import OUT,legacy,module
def make_model(config,seed,sample):
 import tensorflow as tf
 r=module('anchor_rank_model',OUT.parent/'quick_rank_cnn100/rank_models.py')
 old=legacy();active=old.parent.feature_mask('full_joint')
 original=r.make_model('rank_cnn24',seed,active)
 oldsample=dict(sample,t=sample['t'][...,:140]);original(oldsample)
 enabled=np.concatenate([np.asarray(active),np.ones(15,np.float32) if config=='anchor' else np.zeros(15,np.float32)])
 model=r.make_model('rank_cnn24',seed,enabled);model(sample)
 w,b=original.hidden.get_weights();model.hidden.set_weights([np.pad(w,((0,15),(0,0))),b])
 for name in ('rank','channel','output_layer'):getattr(model,name).set_weights(getattr(original,name).get_weights())
 assert model.count_params()==4613
 assert np.allclose(tf.exp(model(sample)),tf.exp(original(oldsample)),atol=1e-6)
 return model
