"""Exact custom layer used in the accepted Notebook 16 reproduction."""
import keras
class MaskedAdditiveAttention(keras.layers.Layer):
    """Final-valid-state query; explicit Boolean mask, context and weights."""
    def __init__(self, attention_units, l2=0., **kwargs):
        super().__init__(**kwargs)
        self.attention_units=int(attention_units)
        self.l2=float(l2)
        self.supports_masking=True

    def build(self, input_shape):
        u=int(input_shape[0][-1]); a=self.attention_units
        reg=keras.regularizers.L2(self.l2)
        self.W_h=self.add_weight(name='W_h',shape=(u,a),initializer='glorot_uniform',regularizer=reg)
        self.W_q=self.add_weight(name='W_q',shape=(u,a),initializer='glorot_uniform',regularizer=reg)
        self.b_a=self.add_weight(name='b_a',shape=(a,),initializer='zeros')
        self.v_a=self.add_weight(name='v_a',shape=(a,1),initializer='glorot_uniform',regularizer=reg)
        super().build(input_shape)

    def call(self, inputs):
        h, valid=inputs
        ops=keras.ops
        valid=ops.cast(valid,'bool')
        # All sequences have at least one valid step; Notebook 06 and batch checks enforce it.
        # With strict right padding, the count minus one is the final valid index.
        safe_h=ops.where(ops.expand_dims(valid,-1),h,ops.zeros_like(h))
        idx=ops.sum(ops.cast(valid,'int32'),axis=1)-1
        query=ops.sum(safe_h*ops.cast(ops.expand_dims(ops.equal(ops.arange(ops.shape(h)[1]),ops.expand_dims(idx,-1)),-1),h.dtype),axis=1)
        scores=ops.squeeze(ops.matmul(ops.tanh(ops.matmul(safe_h,self.W_h)+
                  ops.expand_dims(ops.matmul(query,self.W_q),1)+self.b_a),self.v_a),axis=-1)
        scores=ops.where(valid,scores,ops.full_like(scores,float('-inf')))
        weights=ops.softmax(scores,axis=1)
        weights=ops.where(valid,weights,ops.zeros_like(weights))
        context=ops.sum(safe_h*ops.expand_dims(weights,-1),axis=1)
        return context,weights

    def compute_mask(self, inputs, mask=None):
        return (None,None)

    def get_config(self):
        return {**super().get_config(),'attention_units':self.attention_units,'l2':self.l2}
