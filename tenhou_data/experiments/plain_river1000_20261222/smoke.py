import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from study import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
from network import make
import hashlib
a=data('train');hashes=[];preds=[]
for c in CONFIGS:
 m=make(c,SEEDS[0]);p=m(a['g'][:8]);hashes.append(hashlib.sha256(b''.join(w.numpy().tobytes() for w in m.variables)).hexdigest());preds.append(p.numpy())
 assert m.count_params()==302222,m.count_params()
 if c=='plain':assert np.all(m.local_out(m.local_hidden(tf.zeros([8,3,34,4]))).numpy()==0)
assert hashes[0]==hashes[1] and np.array_equal(preds[0],preds[1])
assert np.all(np.isfinite(preds[0]))
save(OUT/'smoke_checks.json',dict(paired_initial_weights=True,paired_initial_predictions=True,plain_local_branch_exactly_zero=True,parameters=302222,pretrained_games=0,input_shape=[410],teacher_not_input=True))
print('smoke passed',flush=True)
