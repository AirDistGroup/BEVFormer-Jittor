"""Independent JTorch FP32 inference for the supplied BEVFormer model.

Configuration is explicit: ResNet50 C5, one FPN level, four cameras, 50x50 BEV,
three encoder layers, six decoder layers, 900 queries and ten classes.
"""
import copy
import numpy as np
import torch
from torch import nn
from .vision import ResNet50, SingleLevelFPN
from .attention_layers import BEVFormerLayer, DetrTransformerDecoderLayer, prepare_spatial_indices
from .geometry import reference_points, point_sampling, rotate_previous_bev

PC_RANGE=(-51.2,-51.2,-55.,51.2,51.2,-47.)


def inverse_sigmoid(value):
    value=value.clamp(0.,1.)
    return torch.log(torch.maximum(value,torch.ones_like(value)*1e-5)/
                     torch.maximum(1-value,torch.ones_like(value)*1e-5))


class LearnedPositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        self.row_embed=nn.Embedding(50,128)
        self.col_embed=nn.Embedding(50,128)

    def forward(self):
        x=self.col_embed.weight.unsqueeze(0).repeat(50,1,1)
        y=self.row_embed.weight.unsqueeze(1).repeat(1,50,1)
        return torch.cat([x,y],-1).permute(2,0,1).unsqueeze(0)


class BEVFormerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([BEVFormerLayer() for _ in range(3)])

    def forward(self, query, value, position, metadata, previous, shift):
        ref3,ref2=reference_points()
        camera_references,camera_mask=point_sampling(ref3,PC_RANGE,metadata)
        spatial_indices=prepare_spatial_indices(camera_mask)
        shifted=ref2+shift[:,None,None,:]
        query=query.permute(1,0,2)
        position=position.permute(1,0,2)
        if previous is not None:
            previous=torch.stack([previous.permute(1,0,2),query],1).reshape(2,2500,256)
            temporal=torch.stack([shifted,ref2],1).reshape(2,2500,1,2)
        else:
            temporal=torch.stack([ref2,ref2],1).reshape(2,2500,1,2)
        shapes=torch.tensor([[15,25]],dtype=torch.int64)
        starts=torch.tensor([0],dtype=torch.int64)
        for layer in self.layers:
            query=layer(query,value,position,previous,temporal,camera_references,camera_mask,
                        shapes,starts,spatial_indices)
        return query


class DetectionTransformerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([DetrTransformerDecoderLayer() for _ in range(6)])

    def forward(self, query, value, query_pos, references, reg_branches):
        states=[]; refined=[]
        for index,layer in enumerate(self.layers):
            query=layer(query,value,query_pos,references[...,:2].unsqueeze(2))
            temp=reg_branches[index](query.permute(1,0,2))
            references=torch.cat([temp[...,:2]+inverse_sigmoid(references[...,:2]),
                                  temp[...,4:5]+inverse_sigmoid(references[...,2:3])],-1).sigmoid().detach()
            states.append(query);refined.append(references)
        return torch.stack(states),torch.stack(refined)


class PerceptionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=BEVFormerEncoder()
        self.decoder=DetectionTransformerDecoder()
        # Original constructor defaults to four level embeddings, although this model
        # consumes only the first. Retain the unused rows for strict state load.
        self.level_embeds=nn.Parameter(torch.zeros(4,256))
        self.cams_embeds=nn.Parameter(torch.zeros(4,256))
        self.reference_points=nn.Linear(256,3)
        self.can_bus_mlp=nn.Sequential(nn.Linear(18,128),nn.ReLU(),nn.Linear(128,256),nn.ReLU())
        self.can_bus_mlp.add_module('norm',nn.LayerNorm(256))

    def forward(self, features, bev_queries, object_queries, bev_pos, reg_branches, metadata, previous):
        query=bev_queries.unsqueeze(1)
        position=bev_pos.flatten(2).permute(2,0,1)
        dx=np.array([m['can_bus'][0] for m in metadata])
        dy=np.array([m['can_bus'][1] for m in metadata])
        ego=np.array([m['can_bus'][-2]/np.pi*180 for m in metadata])
        distance=np.sqrt(dx**2+dy**2)
        angle=ego-np.arctan2(dy,dx)/np.pi*180
        shift_y=distance*np.cos(angle/180*np.pi)/(102.4/50)/50
        shift_x=distance*np.sin(angle/180*np.pi)/(102.4/50)/50
        shift=torch.tensor(np.array([shift_x,shift_y]).T,dtype=torch.float32)
        if previous is not None:
            if previous.shape[1]==2500: previous=previous.permute(1,0,2)
            image=previous[:,0].reshape(50,50,256).permute(2,0,1)
            image=rotate_previous_bev(image,metadata[0]['can_bus'][-1])
            previous=image.permute(1,2,0).reshape(2500,1,256)
        bus=torch.tensor(np.array([m['can_bus'] for m in metadata]),dtype=torch.float32)
        query=query+self.can_bus_mlp(bus)[None,:,:]
        feature=features[0].flatten(3).permute(1,0,3,2)
        feature=feature+self.cams_embeds[:,None,None,:]
        feature=feature+self.level_embeds[None,None,0:1,:]
        value=feature.permute(0,2,1,3)
        bev=self.encoder(query,value,position,metadata,previous,shift).permute(1,0,2)
        query_pos=object_queries[:,:256].unsqueeze(1)
        query=object_queries[:,256:].unsqueeze(1)
        initial=self.reference_points(query_pos.permute(1,0,2)).sigmoid()
        states,references=self.decoder(query,bev,query_pos,initial,reg_branches)
        return bev,states,initial,references


class BEVFormerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer=PerceptionTransformer()
        self.positional_encoding=LearnedPositionalEncoding()
        self.cls_branches=nn.ModuleList([nn.Sequential(
            nn.Linear(256,256),nn.LayerNorm(256),nn.ReLU(),
            nn.Linear(256,256),nn.LayerNorm(256),nn.ReLU(),nn.Linear(256,10)) for _ in range(6)])
        self.reg_branches=nn.ModuleList([nn.Sequential(
            nn.Linear(256,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,10)) for _ in range(6)])
        self.bev_embedding=nn.Embedding(2500,256)
        self.query_embedding=nn.Embedding(900,512)
        self.code_weights=nn.Parameter(torch.tensor([1.,1.,1.,1.,1.,1.,1.,1.,.2,.2]),requires_grad=False)

    def forward(self, features, metadata, previous=None):
        bev,states,initial,references=self.transformer(features,self.bev_embedding.weight,
            self.query_embedding.weight,self.positional_encoding(),self.reg_branches,metadata,previous)
        states=states.permute(0,2,1,3)
        classes=[];boxes=[]
        for index in range(6):
            reference=inverse_sigmoid(initial if index==0 else references[index-1])
            classes.append(self.cls_branches[index](states[index]))
            temp=self.reg_branches[index](states[index])
            xy=(temp[...,:2]+reference[...,:2]).sigmoid()*102.4-51.2
            z=(temp[...,4:5]+reference[...,2:3]).sigmoid()*8.-55.
            boxes.append(torch.cat([xy,temp[...,2:4],z,temp[...,5:]],-1))
        predictions=dict(bev_embed=bev,all_cls_scores=torch.stack(classes),
                         all_bbox_preds=torch.stack(boxes),enc_cls_scores=None,enc_bbox_preds=None)
        contrast=bev.reshape(50,50,1,256).permute(2,3,0,1)
        return predictions,contrast,list(PC_RANGE)


def decode(predictions):
    scores,indices=predictions['all_cls_scores'][-1,0].sigmoid().reshape(-1).topk(300)
    labels=indices%10
    encoded=predictions['all_bbox_preds'][-1,0][indices//10]
    boxes=torch.cat([encoded[:,:2],encoded[:,4:5],encoded[:,2:4].exp(),
                     encoded[:,5:6].exp(),torch.atan2(encoded[:,6:7],encoded[:,7:8]),encoded[:,8:10]],-1)
    lower=torch.tensor([-61.2,-61.2,-60.]);upper=torch.tensor([61.2,61.2,-40.])
    mask=((boxes[:,:3]>=lower)&(boxes[:,:3]<=upper)).all(1)
    boxes=boxes[mask];scores=scores[mask];labels=labels[mask].long()
    boxes[:,2]=boxes[:,2]-boxes[:,5]*.5
    # Native bbox3d2result copies all decoded tensors to CPU before returning.
    # Use the same boundary for application output and forward timing.
    return [dict(pts_bbox=dict(boxes_3d=dict(tensor=boxes.numpy()),
                              scores_3d=scores.numpy(),labels_3d=labels.numpy()))]


class BEVFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_backbone=ResNet50()
        self.img_neck=SingleLevelFPN()
        self.pts_bbox_head=BEVFormerHead()
        self.reset_sequence()

    def reset_sequence(self):
        self.prev_frame_info=dict(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)

    def forward(self, img, img_metas):
        if self.is_training(): raise RuntimeError('Inference requires eval()')
        image=img[0];metadata=copy.deepcopy(img_metas[0])
        if list(image.shape)!=[1,4,3,480,800]:
            raise ValueError(f'Unexpected BEVFormer input shape: {image.shape}')
        previous=self.prev_frame_info
        if metadata[0]['scene_token']!=previous['scene_token']:
            previous['prev_bev']=None
        previous['scene_token']=metadata[0]['scene_token']
        position=metadata[0]['can_bus'][:3].copy();angle=metadata[0]['can_bus'][-1].copy()
        if previous['prev_bev'] is None:
            metadata[0]['can_bus'][:3]=0;metadata[0]['can_bus'][-1]=0
        else:
            metadata[0]['can_bus'][:3]-=previous['prev_pos']
            metadata[0]['can_bus'][-1]-=previous['prev_angle']
        features=self.img_neck(self.img_backbone(image.reshape(4,3,480,800)))
        features=[feature.reshape(1,4,*feature.shape[1:]) for feature in features]
        predictions,_,_=self.pts_bbox_head(features,metadata,previous['prev_bev'])
        previous['prev_bev']=predictions['bev_embed'].detach()
        previous['prev_pos']=position;previous['prev_angle']=angle
        return decode(predictions)
