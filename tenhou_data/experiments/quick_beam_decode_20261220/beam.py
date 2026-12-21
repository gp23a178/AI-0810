"""Free-running constrained beam search; public context and predicted prefixes only."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
from models import ResearchModel,hypergeometric

def load_body():
    norm=read(OLD/'normalization.json')
    model=ResearchModel('history_joint',norm['mean'],norm['variance'],width=64,blocks=2)
    # Build variables with synthetic zeros, never real opponent hands.
    model(dict(x=tf.zeros([1,390]),extra=tf.zeros([1,224]),events=tf.constant([[[4,12,0,0,4,0]]],tf.uint8),teacher=tf.zeros([1,3,34],tf.int32)),training=False)
    path=OLD/'models/history_joint/best.weights.h5'
    assert sha(path)==read(OLD/'models/history_joint/complete.json')['weights_sha256']
    model.load_weights(path)
    return model

def make_search(model,width):
    @tf.function(input_signature=[tf.TensorSpec([None,64],tf.float32),tf.TensorSpec([None,34],tf.float32),tf.TensorSpec([None,3],tf.float32)])
    def search(context,remaining,sizes):
        batch=tf.shape(context)[0];k=width
        h=tf.repeat(context,k,axis=0)
        state=tf.reshape(model.decoder_context(h),[batch,k,64])
        pool=tf.repeat(remaining[:,None,:],k,axis=1)
        current=tf.zeros_like(pool);need=tf.zeros([batch,k])
        previous=tf.fill([batch,k],5);answers=tf.zeros([batch,k,102],tf.int32)
        score=tf.concat([tf.zeros([batch,1],tf.float64),tf.fill([batch,k-1],tf.constant(-float('inf'),tf.float64))],1)
        for step in tf.range(102):
            tile=step%34;seat=step//34
            if tf.equal(tile,0):
                need=tf.repeat(sizes[:,seat,None],k,axis=1);current=tf.zeros_like(pool)
            e=tf.concat([model.count_embedding(tf.reshape(previous,[-1])),
                         tf.broadcast_to(model.tile_embedding(tile)[None],[batch*k,16]),
                         tf.broadcast_to(model.seat_embedding(seat)[None],[batch*k,8]),h],-1)
            decoded,states=model.decoder.cell(e,[tf.reshape(state,[-1,64])],training=False)
            next_state=tf.reshape(states[0],[batch,k,64])
            prior=hypergeometric(tf.reshape(pool[:,:,tile],[-1]),tf.reshape(tf.reduce_sum(pool[:,:,tile:],-1),[-1]),tf.reshape(need,[-1]))
            logits=model.decoder_output(decoded)+prior
            lp=tf.nn.log_softmax(tf.where(prior>-1e8,logits,tf.constant(-float('inf'))),-1)
            expanded=score[:,:,None]+tf.cast(tf.reshape(lp,[batch,k,5]),tf.float64)
            next_scores,indices=tf.math.top_k(tf.reshape(expanded,[batch,k*5]),k=k,sorted=True)
            parents=indices//5;picks=indices%5
            # If fewer than K prefixes exist, carry legal copies in inactive -inf slots.
            live=tf.math.is_finite(next_scores)
            parents=tf.where(live,parents,parents[:,:1]);picks=tf.where(live,picks,picks[:,:1])
            state=tf.gather(next_state,parents,axis=1,batch_dims=1)
            pool=tf.gather(pool,parents,axis=1,batch_dims=1)
            current=tf.gather(current,parents,axis=1,batch_dims=1)
            need=tf.gather(need,parents,axis=1,batch_dims=1)
            answers=tf.gather(answers,parents,axis=1,batch_dims=1)
            answers=answers+picks[:,:,None]*tf.one_hot(step,102,dtype=tf.int32)[None,None]
            current=current+tf.cast(picks[:,:,None],tf.float32)*tf.one_hot(tile,34)[None,None]
            need=need-tf.cast(picks,tf.float32)
            previous=picks;score=next_scores
            if tf.equal(tile,33):
                tf.debugging.assert_equal(need,tf.zeros_like(need))
                pool=pool-current;tf.debugging.assert_greater_equal(pool,0.)
        return tf.reshape(answers,[batch,k,3,34]),score
    return search

def encode(model,x,extra,events):
    length=max(1,int((events[:,:,1]!=0).sum(1).max()))
    return model.encode(dict(x=tf.constant(x,np.float32),extra=tf.constant(extra,np.float32),events=tf.constant(events[:,:length],tf.uint8)),training=False)
