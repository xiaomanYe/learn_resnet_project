#黄金分割算法
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

#Observer 定义

class ObserverBase(nn.Module):
    def __init__(self):
        super(ObserverBase,self).__init__()

    def update_range(self,min_val,max_val):
        raise NotImplementedError

    @torch.no_grad()
    def forward(self,input):
        if self.level=="L":
            alpha=goldenSectionSearch(input,-(1<<(self.w_bit-1)),(1<<(self.w_bit-1))-1)
            min_val=alpha*torch.min(input)
            max_val=alpha*torch.max(input)
        elif self.level=="C":
            input=torch.flatten(input,start_dim=1)
            min_val=torch.min(input,1)[0]
            max_val=torch.max(input,1)[0]
        elif self.level=="FC":
            min_val=torch.min(input,1,keepdim=True)[0]
            max_val=torch.max(input,1,keepdim=True)[0]
        self.update_range(min_val,max_val)
        return input

class MinMaxObserver(ObserverBase):
    def __init__(self,out_channels,level,w_bit,a_bit):
        super(MinMaxObserver,self).__init__()
        self.out_channels = out_channels
        self.num_flag = 0
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.level = level
        if self.level == 'L':
            self.register_buffer("min_val", torch.zeros((1)))
            self.register_buffer("max_val", torch.zeros((1)))
        elif self.level == "C":
            self.register_buffer("min_val", torch.zeros((out_channels, 1, 1, 1)))
            self.register_buffer("max_val", torch.zeros((out_channels, 1, 1, 1)))
        elif self.level == "FC":
            self.register_buffer("min_val", torch.zeros((out_channels, 1)))
            self.register_buffer("max_val", torch.zeros((out_channels, 1)))

    def update_range(self, min_val_cur, max_val_cur):
        if self.level == "C":
            min_val_cur = min_val_cur.view_as(self.min_val)
            max_val_cur = max_val_cur.view_as(self.max_val)
        if self.num_flag == 0:
             self.num_flag += 1
             min_val, max_val = min_val_cur, max_val_cur
        else:
             min_val = torch.min(min_val_cur, self.min_val)
             max_val = torch.max(max_val_cur, self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)

class ActivateObserverBase(nn.Module):
    def __init__(self):
        super(ActivateObserverBase, self).__init__()

    def update_range(self,min_val,max_val):
        return NotImplementedError

    @torch.no_grad()
    def forward(self, input):
        if self.level == "L":
            alpha = goldenSectionSearch(input, 0, (1 << (self.a_bit)) - 1)
            min_val = torch.min(input)
            max_val = alpha * torch.max(input)
        elif self.level == "C":
            input = torch.flatten(input, start_dim=1)
            min_val = torch.min(input, 1)[0]
            max_val = torch.max(input, 1)[0]
        elif self.level == "FC":
            min_val = torch.min(input, 1, keepdim=True)[0]
            max_val = torch.max(input, 1, keepdim=True)[0]
        self.update_range(min_val, max_val)
        return input

class EMAMinMaxObserver(ActivateObserverBase):
    def __init__(self,out_channels,level,w_bit,a_bit,momentum=0.1):
        super(EMAMinMaxObserver,self).__init__()
        self.momentum=momentum
        self.level=level
        self.num_flag=0
        self.out_channels=out_channels
        self.a_bit=a_bit
        self.w_bit=w_bit

        if self.level == 'L':
            self.register_buffer("min_val", torch.zeros((1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((1), dtype=torch.float32))
        elif self.level == "C":
            self.register_buffer(
                "min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32)
            )
            self.register_buffer(
                "max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32)
            )
        elif self.level == "FC":
            self.register_buffer(
                "min_val", torch.zeros((out_channels, 1), dtype=torch.float32)
            )
            self.register_buffer(
                "max_val", torch.zeros((out_channels, 1), dtype=torch.float32)
            )

    def update_range(self,min_val_cur,max_val_cur):
        if self.level=="C":
            min_val_cur.resize_(self.min_val.shape)
            max_val_cur.resize_(self.max_val.shape)
        if self.num_flag==0:
            self.num_flag+=1
            min_val=min_val_cur
            max_val=max_val_cur
        else:
            min_val=torch.min(min_val_cur,self.min_val)
            max_val=torch.max(max_val_cur,self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)


'''alpha为缩放因子且为黄金分割算法中的搜索目标，对原始数据ibput进行缩放，使得评估
函数即error（缩放前真实input与缩放后还原的input_q之间的误差），因为量化的最终目的是
减少精度以便节约存储等的同时尽量不影响模型效果。'''
def calculateError(alpha,input,quant_min,quant_max):
    max_val=max(abs(torch.min(input)),torch.max(input))*alpha
    scale=max_val/quant_max
    input_q=((input/scale).round().clamp(quant_min,quant_max))*scale
    error=(input-input_q).abs().pow(2.0).mean()
    return error

'''分割算法，寻找缩放因子alpha使得量化误差最小'''
'''之所以使用alpha进行原始数据input调整，是因为黄金分割算法主在找到
合适的缩放因子使得量化误差最小，alpha作为所求缩放因子，其能对input进行缩放，
实现动态寻找最优缩放因子。单使用scale不能实现，只能固定值。'''
def goldenSectionSearch(weights,MIN,MAX):
    count=0
    c=(math.sqrt(5)-1)/2
    l=0
    r=1
    l_error=calculateError(l,weights,MIN,MAX)
    r_error=calculateError(r,weights,MIN,MAX)
    x1=c*l+(1-c)*r
    x2=(1-c)*l+c*r
    x1_error=calculateError(x1,weights,MIN,MAX)
    x2_error=calculateError(x2,weights,MIN,MAX)
    while (abs(r_error-l_error)>1e-5) or (abs(l-r)>1e-5):
        count+=1
        if x1_error<x2_error:
            r=x2
            r_error=x2_error
            x2=x1
            x2_error=x1_error
            x1=c*l+(1-c)*r
            x1_error=calculateError(x1,weights,MIN,MAX)
        else:
            l=x1
            l_error=x1_error
            x1=x2
            x1_error=x2_error
            x2=(1-c)*l+c*r
            x2_error=calculateError(x2,weights,MIN,MAX)
    if l_error<r_error:
        return l
    else:
        return r

#对称量化，寻找到最优alpha,对weights进行量化
#注意：模型训练好后评估模式时每一层都要进行weights量化，且论文中提及对activations，及即激活值进行量化
# def quantize_weight(weights,alpha,w_bit):
#     s=alpha*max(abs(weights))/((2**w_bit-1)-1)
#     quantized_weights=torch.clamp(torch.round(weights/s),min=-2**(w_bit-1),max=2**(w_bit-1))
#     return quantized_weights
#
# #量化激活值，不对激活值进行存储
# def quantize_activation(activations,alpha,a_bit):
#     s=alpha*max(abs(activations))/((2**a_bit-1)-1)
#     quantized_activations=torch.clamp(torch.round(activations/s),min=-2**(a_bit-1),max=2**(a_bit-1))
#     return quantized_activations