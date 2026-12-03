"""Reference point projection and history rotation for the fixed BEVFormer grid."""
import math
import numpy as np
import jittor as jt
import torch


def reference_points(height=50, width=50, depth=8., anchors=4):
    z=torch.linspace(.5,depth-.5,anchors).reshape(-1,1,1).expand(anchors,height,width)/depth
    x=torch.linspace(.5,width-.5,width).reshape(1,1,width).expand(anchors,height,width)/width
    y=torch.linspace(.5,height-.5,height).reshape(1,height,1).expand(anchors,height,width)/height
    ref3=torch.stack((x,y,z),-1).reshape(1,anchors,height*width,3)
    ref2=torch.stack((x[0],y[0]),-1).reshape(1,height*width,1,2)
    return ref3,ref2


def point_sampling(reference, pc_range, metadata):
    matrices=torch.tensor(np.asarray([m['lidar2img'] for m in metadata]),dtype=torch.float32)
    reference=reference.clone()
    for axis in range(3):
        reference[...,axis:axis+1]=reference[...,axis:axis+1]*(pc_range[axis+3]-pc_range[axis])+pc_range[axis]
    reference=torch.cat([reference,torch.ones_like(reference[...,:1])],-1).permute(1,0,2,3)
    depth,batch,queries,_=reference.shape
    cameras=matrices.shape[1]
    points=reference.reshape(depth,batch,1,queries,4).repeat(1,1,cameras,1,1).unsqueeze(-1)
    matrices=matrices.reshape(1,batch,cameras,1,4,4).repeat(depth,1,1,queries,1,1)
    projected=torch.matmul(matrices.float(),points.float()).squeeze(-1)
    mask=projected[...,2:3]>1e-5
    coordinates=projected[...,:2]/torch.maximum(projected[...,2:3],torch.ones_like(projected[...,2:3])*1e-5)
    coordinates[...,0]=coordinates[...,0]/metadata[0]['img_shape'][0][1]
    coordinates[...,1]=coordinates[...,1]/metadata[0]['img_shape'][0][0]
    mask=mask & (coordinates[...,1:2]>0) & (coordinates[...,1:2]<1) & (coordinates[...,0:1]>0) & (coordinates[...,0:1]<1)
    return coordinates.permute(2,1,3,0,4),mask.permute(2,1,3,0,4).squeeze(-1)


def rotate_previous_bev(image, angle, center=(100,100)):
    """Match torchvision 0.10 tensor rotate: nearest, zero fill, no expansion.

    The original BEVFormer config inherits center (100,100), even on a 50x50 grid.
    Preserve this behavior instead of silently recentering to (25,25).
    """
    channels,height,width=image.shape
    cx,cy=center[0]-width*.5,center[1]-height*.5
    radians=math.radians(-float(angle))
    a=math.cos(radians); b=-math.sin(radians)
    c=math.sin(radians); d=math.cos(radians)
    matrix=[d,-b,0.,-c,a,0.]
    matrix[2]+=matrix[0]*(-cx)+matrix[1]*(-cy)
    matrix[5]+=matrix[3]*(-cx)+matrix[4]*(-cy)
    matrix[2]+=cx;matrix[5]+=cy
    theta=torch.tensor(matrix,dtype=torch.float32).reshape(1,2,3)
    x=torch.linspace(-width*.5+.5,width*.5-.5,width).reshape(1,width).expand(height,width)
    y=torch.linspace(-height*.5+.5,height*.5-.5,height).reshape(height,1).expand(height,width)
    base=torch.stack([x,y,torch.ones_like(x)],-1).reshape(1,height*width,3)
    scaled=theta.transpose(1,2)/torch.tensor([width*.5,height*.5],dtype=torch.float32)
    grid=torch.bmm(base,scaled).reshape(height,width,2)
    # PyTorch uses round-to-nearest-even; avoid Jittor round_int's different
    # tie behavior. Keep grid unnormalization in explicit FP32 operations.
    return jt.code(image.shape,'float32',[image,grid],cuda_src=r'''
    __global__ static void nearest_rotation(@ARGS_DEF) {
        @PRECALC
        int size=out_shape0*out_shape1*out_shape2;
        for(int index=blockIdx.x*blockDim.x+threadIdx.x; index<size; index+=blockDim.x*gridDim.x) {
            int x=index%out_shape2, y=index/out_shape2%out_shape1;
            int channel=index/(out_shape1*out_shape2);
            float gx=__fadd_rn(@in1(y,x,0),1.0f);
            float gy=__fadd_rn(@in1(y,x,1),1.0f);
            gx=__fsub_rn(__fmul_rn(gx,in0_shape2),1.0f)*0.5f;
            gy=__fsub_rn(__fmul_rn(gy,in0_shape1),1.0f)*0.5f;
            int sx=(int)nearbyintf(gx), sy=(int)nearbyintf(gy);
            @out(channel,y,x)=(sx>=0 && sx<in0_shape2 && sy>=0 && sy<in0_shape1) ? @in0(channel,sy,sx) : 0.0f;
        }
    }
    nearest_rotation<<<(out_shape0*out_shape1*out_shape2+255)/256,256>>>(@ARGS);
    ''').stop_grad()
