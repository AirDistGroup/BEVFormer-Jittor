"""AirCoPred test preprocessing without PyTorch, MMCV or MMDetection3D."""
import pickle
from pathlib import Path
import cv2
import numpy as np
from pyquaternion import Quaternion

MEAN=np.array([123.675,116.28,103.53],dtype=np.float32)
STD=np.array([58.395,57.12,57.375],dtype=np.float32)


class AirCoPredDataset:
    def __init__(self, ann_file, root='.'):
        self.root=Path(root)
        with Path(ann_file).open('rb') as f: content=pickle.load(f)
        self.data_infos=sorted(content['infos'],key=lambda entry:entry['timestamp'])
        self.metadata=content['metadata']

    def __len__(self):
        return len(self.data_infos)

    def metadata_for(self,index):
        info=self.data_infos[index]
        filenames=[];lidar2img=[];lidar2cam=[]
        resize=np.diag([.5,.5,1.,1.])
        for camera in info['cams'].values():
            filenames.append(camera['data_path'])
            rotation=np.linalg.inv(camera['sensor2lidar_rotation'])
            translation=camera['sensor2lidar_translation']@rotation.T
            matrix=np.eye(4)
            matrix[:3,:3]=rotation.T;matrix[3,:3]=-translation
            intrinsic=camera['cam_intrinsic'];view=np.eye(4)
            view[:intrinsic.shape[0],:intrinsic.shape[1]]=intrinsic
            lidar2img.append(resize@(view@matrix.T));lidar2cam.append(matrix.T)
        rotation=Quaternion(info['ego2global_rotation'])
        bus=np.zeros(18,dtype=np.float64)
        bus[:3]=info['ego2global_translation']
        # Retain the source's Quaternion-to-scalar broadcast semantics. Changing
        # this to rotation.elements would change the trained model's input.
        bus[3:7]=rotation
        direction=np.dot(rotation.rotation_matrix,np.array([1,0,0]))
        angle=np.arctan2(direction[1],direction[0])/np.pi*180
        if angle<0: angle+=360
        bus[-2]=angle/180*np.pi;bus[-1]=angle
        return dict(filename=filenames,lidar2img=lidar2img,lidar2cam=lidar2cam,
            scale_factor=1.,flip=False,pcd_horizontal_flip=False,pcd_vertical_flip=False,
            box_mode_3d=0,
            box_type_3d={'__python_type__':'mmdet3d.core.bbox.structures.lidar_box3d.LiDARInstance3DBoxes'},
            img_norm_cfg=dict(mean=MEAN.copy(),std=STD.copy(),to_rgb=True),
            sample_idx=info['token'],prev_idx=info['prev'],next_idx=info['next'],
            pcd_scale_factor=1.,pts_filename=info['lidar_path'],scene_token=info['scene_token'],can_bus=bus)

    def __getitem__(self,index):
        meta=self.metadata_for(index)
        images=[];original=[];padded=[]
        for filename in meta['filename']:
            image=cv2.imread(str(self.root/filename),cv2.IMREAD_UNCHANGED)
            if image is None: raise FileNotFoundError(self.root/filename)
            if image.ndim!=3 or image.shape[2]!=3: raise ValueError(f'Expected three-channel camera image: {filename}')
            image=image.astype(np.float32)
            cv2.cvtColor(image,cv2.COLOR_BGR2RGB,image)
            cv2.subtract(image,np.float64(MEAN.reshape(1,-1)),image)
            cv2.multiply(image,1/np.float64(STD.reshape(1,-1)),image)
            image=cv2.resize(image,(int(image.shape[1]*.5),int(image.shape[0]*.5)),interpolation=cv2.INTER_LINEAR)
            original.append(image.shape)
            height,width=image.shape[:2]
            image=cv2.copyMakeBorder(image,0,(-height)%32,0,(-width)%32,cv2.BORDER_CONSTANT,value=0)
            padded.append(image.shape);images.append(image)
        meta.update(ori_shape=original,img_shape=padded,pad_shape=padded.copy())
        array=np.ascontiguousarray(np.stack(images).transpose(0,3,1,2))[None]
        return dict(img=[array],img_metas=[[meta]])
