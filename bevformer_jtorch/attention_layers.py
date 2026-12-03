"""Inference layers matching the supplied BEVFormer configuration.

The formulas and state names follow the original project; unsupported training,
refinement and multi-level configurations are not silently substituted.
"""
import numpy as np
import torch
from torch import nn
from .deformable_attention import deformable_attention
from .multihead_attention import MultiheadAttention


class TemporalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.sampling_offsets=nn.Linear(512,128)
        self.attention_weights=nn.Linear(512,64)
        self.value_proj=nn.Linear(256,256)
        self.output_proj=nn.Linear(256,256)

    def forward(self, query, value, query_pos, reference_points, spatial_shapes, level_start_index):
        batch, queries, _=query.shape
        identity=query
        if value is None:
            value=torch.stack([query,query],1).reshape(batch*2,queries,256)
        query=torch.cat([value[:batch],query+query_pos],-1)
        projected=self.value_proj(value).reshape(batch*2,-1,8,32)
        offsets=self.sampling_offsets(query).reshape(batch,queries,8,2,1,4,2)
        weights=self.attention_weights(query).reshape(batch,queries,8,2,4).softmax(-1)
        weights=weights.reshape(batch,queries,8,2,1,4).permute(0,3,1,2,4,5).reshape(batch*2,queries,8,1,4)
        offsets=offsets.permute(0,3,1,2,4,5,6).reshape(batch*2,queries,8,1,4,2)
        normalizer=torch.stack([spatial_shapes[:,1],spatial_shapes[:,0]],-1).float()
        locations=reference_points[:,:,None,:,None,:]+offsets/normalizer[None,None,None,:,None,:]
        output=deformable_attention(projected,spatial_shapes,level_start_index,locations,weights)
        output=output.reshape(batch,2,queries,256).mean(1)
        return self.output_proj(output)+identity


class MSDeformableAttention3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.sampling_offsets=nn.Linear(256,128)
        self.attention_weights=nn.Linear(256,64)
        self.value_proj=nn.Linear(256,256)

    def forward(self, query, value, reference_points, spatial_shapes, level_start_index):
        batch, queries, _=query.shape
        projected=self.value_proj(value).reshape(batch,-1,8,32)
        offsets=self.sampling_offsets(query).reshape(batch,queries,8,1,8,2)
        weights=self.attention_weights(query).reshape(batch,queries,8,8).softmax(-1).reshape(batch,queries,8,1,8)
        normalizer=torch.stack([spatial_shapes[:,1],spatial_shapes[:,0]],-1).float()
        offsets=offsets/normalizer[None,None,None,:,None,:]
        anchors=reference_points.shape[2]
        locations=(reference_points[:,:,None,None,None,:,:]+
                   offsets.reshape(batch,queries,8,1,8//anchors,anchors,2))
        locations=locations.reshape(batch,queries,8,1,8,2)
        return deformable_attention(projected,spatial_shapes,level_start_index,locations,weights)


def prepare_spatial_indices(bev_mask):
    """Build camera indices once for the current frame's visibility mask."""
    mask = bev_mask.numpy()
    indices = [np.flatnonzero(mask[i, 0].sum(-1) > 0).astype(np.int32)
               for i in range(mask.shape[0])]
    lengths = [len(index) for index in indices]
    count = (bev_mask.sum(-1) > 0).permute(1, 2, 0).sum(-1)
    count = torch.maximum(count, torch.ones_like(count)).float()
    return dict(indices=[torch.tensor(index) for index in indices], lengths=lengths,
                max_length=max(lengths), count=count)


class SpatialCrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.deformable_attention=MSDeformableAttention3D()
        self.output_proj=nn.Linear(256,256)

    def forward(self, query, value, reference_points_cam, bev_mask, spatial_shapes, level_start_index,
                spatial_indices=None):
        batch, queries, dim=query.shape
        cameras=value.shape[0]
        if batch!=1 or cameras!=4:
            raise ValueError('This BEVFormer inference configuration requires batch 1 and four cameras')
        if spatial_indices is None:
            spatial_indices = prepare_spatial_indices(bev_mask)
        indices = spatial_indices['indices']
        lengths = spatial_indices['lengths']
        max_len = spatial_indices['max_length']
        slots=torch.zeros_like(query)
        if max_len:
            rebatch=torch.zeros(batch,cameras,max_len,dim)
            references=torch.zeros(batch,cameras,max_len,4,2)
            for i,index in enumerate(indices):
                n=lengths[i]
                rebatch[0,i,:n]=query[0,index]
                references[0,i,:n]=reference_points_cam[i,0,index]
            flattened=value.permute(2,0,1,3).reshape(batch*cameras,-1,dim)
            output=self.deformable_attention(rebatch.reshape(batch*cameras,max_len,dim),
                flattened,references.reshape(batch*cameras,max_len,4,2),spatial_shapes,level_start_index)
            output=output.reshape(batch,cameras,max_len,dim)
            for i,index in enumerate(indices):
                slots[0,index]=slots[0,index]+output[0,i,:lengths[i]]
        count=spatial_indices['count']
        return self.output_proj(slots/count[...,None])+query


class CustomMSDeformableAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.sampling_offsets=nn.Linear(256,64)
        self.attention_weights=nn.Linear(256,32)
        self.value_proj=nn.Linear(256,256)
        self.output_proj=nn.Linear(256,256)

    def forward(self, query, value, query_pos, reference_points, spatial_shapes, level_start_index):
        identity=query
        query=(query+query_pos).permute(1,0,2)
        value=value.permute(1,0,2)
        batch, queries, _=query.shape
        projected=self.value_proj(value).reshape(batch,-1,8,32)
        offsets=self.sampling_offsets(query).reshape(batch,queries,8,1,4,2)
        weights=self.attention_weights(query).reshape(batch,queries,8,4).softmax(-1).reshape(batch,queries,8,1,4)
        normalizer=torch.stack([spatial_shapes[:,1],spatial_shapes[:,0]],-1).float()
        locations=reference_points[:,:,None,:,None,:]+offsets/normalizer[None,None,None,:,None,:]
        output=deformable_attention(projected,spatial_shapes,level_start_index,locations,weights)
        return self.output_proj(output).permute(1,0,2)+identity


class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Sequential(nn.Linear(256,512),nn.ReLU(),nn.Dropout(.1)),
                                  nn.Linear(512,256),nn.Dropout(.1))

    def forward(self, x):
        return self.layers(x)+x


class BEVFormerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions=nn.ModuleList([TemporalSelfAttention(),SpatialCrossAttention()])
        self.ffns=nn.ModuleList([FFN()])
        self.norms=nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def forward(self, query, value, bev_pos, previous, temporal_references,
                camera_references, camera_mask, spatial_shapes, level_start_index,
                spatial_indices=None):
        bev_shapes=torch.tensor([[50,50]],dtype=torch.int64)
        bev_starts=torch.tensor([0],dtype=torch.int64)
        query=self.norms[0](self.attentions[0](query,previous,bev_pos,temporal_references,bev_shapes,bev_starts))
        query=self.norms[1](self.attentions[1](query,value,camera_references,camera_mask,
                                            spatial_shapes,level_start_index,spatial_indices))
        return self.norms[2](self.ffns[0](query))


class ResidualMultiheadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=MultiheadAttention(256,8,dropout=.1)

    def forward(self, query, query_pos):
        positioned=query+query_pos
        output,_=self.attn(positioned,positioned,query,need_weights=False)
        return query+output


class DetrTransformerDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions=nn.ModuleList([ResidualMultiheadAttention(),CustomMSDeformableAttention()])
        self.ffns=nn.ModuleList([FFN()])
        self.norms=nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def forward(self, query, value, query_pos, references):
        query=self.norms[0](self.attentions[0](query,query_pos))
        query=self.norms[1](self.attentions[1](query,value,query_pos,references,
            torch.tensor([[50,50]],dtype=torch.int64),torch.tensor([0],dtype=torch.int64)))
        return self.norms[2](self.ffns[0](query))
