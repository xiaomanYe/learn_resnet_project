import torch
from torch import nn

class Quantizer(nn.Module):
    def __init__(self,observer):
        super(Quantizer,self).__init__()
        self.observer=observer

    def update_qparams(self,tensor):
        raise NotImplementedError

    def forward(self,tensor):
        self.observer(tensor)
        self.update_qparams(tensor)
        x_int=torch.round(tensor/self.scale)
        quant_tensor=x_int+self.zero_point
        quant_tensor=quant_tensor.round().clamp(self.quant_min,self.quant_max)
        fake_quant_tensor=(quant_tensor-self.zero_point)*self.scale
        return fake_quant_tensor

class AsymmetricQuantizer(Quantizer):
    def __init__(self,observer):
        super(Quantizer,self).__init__()
        self.observer=observer
        self.register_buffer("scale",torch.ones((1),dtype=torch.float32))
        self.register_buffer("zero_point",torch.zeros((1),dtype=torch.float32))
        self.register_buffer("quant_min",torch.tensor(0,dtype=torch.float32))
        self.register_buffer("quant_max", torch.tensor(((1 << (self.observer.a_bit)) - 1), dtype=torch.float32))
        self.register_buffer("eps", torch.tensor((torch.finfo(torch.float32).eps), dtype=torch.float32))

    def update_qparams(self, inputs):
        scale = (self.observer.max_val - self.observer.min_val) / (self.quant_max - self.quant_min)
        zero_point = (torch.round(self.quant_min - self.observer.min_val / scale) - (
                self.quant_min - self.observer.min_val / scale)).detach() + (
                             self.quant_min - self.observer.min_val / scale)
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)

class SymmetricQuantizer(Quantizer):
    def __init__(self, observer):
        super(Quantizer, self).__init__()
        self.observer = observer
        self.register_buffer("scale", torch.ones((1), dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros((1), dtype=torch.float32))
        self.register_buffer("quant_min", torch.tensor((-(1 << (self.observer.w_bit - 1))), dtype=torch.float32))
        self.register_buffer("quant_max", torch.tensor(((1 << (self.observer.w_bit - 1)) - 1), dtype=torch.float32))
        self.register_buffer("eps", torch.tensor((torch.finfo(torch.float32).eps), dtype=torch.float32))

    def update_qparams(self, inputs):
        scale = (self.observer.max_val - self.observer.min_val) / (self.quant_max - self.quant_min)
        zero_point = (torch.round(self.quant_min - self.observer.min_val / scale) - (
                    self.quant_min - self.observer.min_val / scale)).detach() + (
                                 self.quant_min - self.observer.min_val / scale)
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)