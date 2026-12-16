"""Nine-parameter calibration shared by matched independent/sequential proposals."""
import tensorflow as tf

class Fusion(tf.keras.Model):
    def __init__(self,mode):
        super().__init__(name=mode);self.mode=mode
        self.alpha=self.add_weight(name='candidate_temperature',shape=(),initializer='ones')
        self.gate=self.add_weight(name='gate',shape=(4,),initializer=tf.keras.initializers.Constant([.15,0,0,0]))
        self.bias=self.add_weight(name='count_bias',shape=(4,),initializer='zeros')
    def call(self,f):
        base=f['cnn'];valid=base>0;logbase=tf.math.log(tf.maximum(base,1e-30));alpha=tf.clip_by_value(self.alpha,.05,2.)
        if self.mode=='calibration':
            proposal=tf.nn.softmax(tf.where(valid,alpha*logbase,tf.constant(-1e9)),-1)
        else:
            weights=tf.nn.softmax(alpha*f['scores'],-1)
            indicators=tf.one_hot(tf.cast(f['counts'],tf.int32),5)
            proposal=tf.einsum('bp,bpotk->botk',weights,indicators)
            proposal=.98*proposal+.02*base
        gate=tf.clip_by_value(tf.einsum('boc,c->bo',f['context'],self.gate),0.,1.)[:,:,None,None]
        bias=tf.concat([tf.zeros((1,),tf.float32),self.bias],0)
        logits=logbase+gate*(tf.math.log(tf.maximum(proposal,1e-30))-logbase)+bias
        return tf.nn.log_softmax(tf.where(valid,logits,tf.constant(-1e9)),-1)
