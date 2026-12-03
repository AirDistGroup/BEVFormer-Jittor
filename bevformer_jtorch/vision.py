"""ResNet-50 C5 and the one-level FPN used by the original BEVFormer configuration.

Names follow MMDetection so exported weights can be checked without heuristic
renaming. Training and unsupported multi-scale configurations are out of scope.
"""
import torch
from torch import nn


class Bottleneck(nn.Module):
    def __init__(self, in_channels, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, eps=1e-5)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-5)
        self.conv3 = nn.Conv2d(planes, planes*4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes*4, eps=1e-5)
        self.relu = nn.ReLU()
        self.downsample = None
        if stride != 1 or in_channels != planes*4:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, planes*4, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes*4, eps=1e-5))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return self.relu(self.bn3(self.conv3(x)) + identity)


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-5)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1, ceil_mode=False)
        in_channels = 64
        for stage, (planes, blocks) in enumerate(zip((64,128,256,512),(3,4,6,3)), 1):
            layers = [Bottleneck(in_channels, planes, stride=1 if stage==1 else 2)]
            layers += [Bottleneck(planes*4, planes) for _ in range(blocks-1)]
            setattr(self, 'layer'+str(stage), nn.Sequential(*layers))
            in_channels = planes*4

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for layer in (self.layer1,self.layer2,self.layer3,self.layer4):
            x = layer(x)
        return (x,)


class ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels,out_channels,kernel_size,padding=padding,bias=True)

    def forward(self, x):
        return self.conv(x)


class SingleLevelFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList([ConvModule(2048,256,1)])
        self.fpn_convs = nn.ModuleList([ConvModule(256,256,3,padding=1)])

    def forward(self, inputs):
        if len(inputs)!=1:
            raise ValueError('BEVFormer expects one C5 feature level')
        return (self.fpn_convs[0](self.lateral_convs[0](inputs[0])),)
