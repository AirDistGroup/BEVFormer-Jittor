"""JTorch implementation of the FP32 inference path used by MMCV attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MultiheadAttention(nn.Module):
    """Preserve PyTorch parameter names and sequence-first attention semantics.

    The BEVFormer decoder uses equal Q/K/V dimensions, biases, no additional
    key/value tokens, and evaluation mode. Unsupported options fail explicitly.
    """
    def __init__(self, embed_dim, num_heads, dropout=0., bias=True,
                 add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None,
                 batch_first=False):
        super().__init__()
        if not bias or add_bias_kv or add_zero_attn or kdim not in (None, embed_dim) or vdim not in (None, embed_dim):
            raise NotImplementedError('Only BEVFormer equal-dimension attention is supported')
        if embed_dim % num_heads:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.in_proj_weight = nn.Parameter(torch.zeros(3*embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3*embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, key_padding_mask=None,
                need_weights=True, attn_mask=None, average_attn_weights=True):
        if self.is_training():
            raise RuntimeError('This attention adapter is inference-only; call eval()')
        if self.batch_first:
            query, key, value = [x.transpose(0,1) for x in (query,key,value)]
        length, batch, dim = query.shape
        source = key.shape[0]
        head_dim = dim // self.num_heads
        q, k, v = [F.linear(x, self.in_proj_weight[i*dim:(i+1)*dim],
                           self.in_proj_bias[i*dim:(i+1)*dim])
                   for i,x in enumerate((query,key,value))]
        q = (q * (head_dim**-.5)).reshape(length,batch*self.num_heads,head_dim).transpose(0,1)
        k = k.reshape(source,batch*self.num_heads,head_dim).transpose(0,1)
        v = v.reshape(source,batch*self.num_heads,head_dim).transpose(0,1)
        scores = torch.bmm(q, k.transpose(1,2))
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(0) if attn_mask.ndim == 2 else attn_mask
            if str(mask.dtype) == 'bool':
                scores = scores.masked_fill(mask, -math.inf)
            else:
                scores = scores + mask
        if key_padding_mask is not None:
            scores = scores.reshape(batch,self.num_heads,length,source)
            scores = scores.masked_fill(key_padding_mask[:,None,None,:], -math.inf)
            scores = scores.reshape(batch*self.num_heads,length,source)
        weights = F.softmax(scores, dim=-1)
        output = torch.bmm(weights, v).transpose(0,1).reshape(length,batch,dim)
        output = self.out_proj(output)
        if self.batch_first:
            output = output.transpose(0,1)
        if not need_weights:
            return output, None
        weights = weights.reshape(batch,self.num_heads,length,source)
        if average_attn_weights:
            weights = weights.mean(1)
        return output, weights
