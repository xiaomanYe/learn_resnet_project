import copy

import torch
from torch import nn
import torch.nn.functional as F

from uniform.golden import MinMaxObserver, EMAMinMaxObserver
from uniform.quantizer import SymmetricQuantizer, AsymmetricQuantizer

class QConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', w_bit=8, a_bit=8):

        super(QConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding,
            dilation, groups, bias, padding_mode)
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.weight_quantizer = SymmetricQuantizer(observer = MinMaxObserver(out_channels, "L", w_bit, a_bit))
        self.input_quantizer = AsymmetricQuantizer(observer = EMAMinMaxObserver(out_channels, "L", w_bit, a_bit))

    def forward(self, input):
        input = self.input_quantizer(input)
        weight_quant = self.weight_quantizer(self.weight)

        output = F.conv2d(
            input, weight_quant, self.bias, self.stride, self.padding,
            self.dilation, self.groups)
        return output

def inplace_conv(conv, w_bit, a_bit):
    new_layer = QConv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, True if conv.bias is not None else False, 'zeros', w_bit, a_bit)
    new_layer.weight = conv.weight
    if conv.bias is not None:
        new_layer.bias = conv.bias
    return new_layer

class QConv2dBn(nn.Conv2d):
    def __init__(self, total_steps, bn, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
                 groups=1, bias=True, padding_mode='zeros', w_bit=8, a_bit=8):

        super(QConv2dBn, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding,
            dilation, groups, bias, padding_mode)

        self.register_buffer(
            "running_mean", copy.deepcopy(bn.running_mean)
        )
        self.register_buffer(
            "running_var", copy.deepcopy(bn.running_var)
        )
        self.register_buffer('steps', torch.zeros(1, device=bn.running_mean.device))

        self.gamma = copy.deepcopy(bn.weight)
        self.beta = copy.deepcopy(bn.bias)
        self.momentum = bn.momentum
        self.eps = bn.eps
        self.freeze_steps = 0.9 * total_steps
        # self.bias_correction = bias_correction
        self.weight_quantizer = AsymmetricQuantizer(observer=EMAMinMaxObserver(out_channels, "L", w_bit, a_bit))
        self.input_quantizer = AsymmetricQuantizer(observer=EMAMinMaxObserver(out_channels, "L", w_bit, a_bit))

    def forward(self, input):
        if self.bias is not None:
            bias_fused = (
                    self.beta
                    + (self.bias - self.running_mean)
                    * (self.gamma / torch.sqrt(self.running_var + self.eps))
            ).reshape(-1)
        else:
            bias_fused = (
                    self.beta
                    - self.running_mean
                    * (self.gamma / torch.sqrt(self.running_var + self.eps))
            ).reshape(-1)

        weight_fused = self.weight * (
                self.gamma / torch.sqrt(self.running_var + self.eps)
        ).reshape(-1, 1, 1, 1)

        self.weight_fused = weight_fused
        self.bias_fused = bias_fused

        input = self.input_quantizer(input)
        weight_quant = self.weight_quantizer(weight_fused)

        output = F.conv2d(
            input, weight_quant, bias_fused, self.stride, self.padding,
            self.dilation, self.groups)
        return output

def inplace_conv_bn(conv, bn, total_steps, w_bit, a_bit):
    new_layer = QConv2dBn(total_steps, bn, conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                          conv.padding, conv.dilation, conv.groups, True if conv.bias is not None else False, 'zeros',
                          w_bit, a_bit)
    new_layer.weight = conv.weight
    if conv.bias is not None:
        new_layer.bias = conv.bias
    return new_layer

class QLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, w_bit=8, a_bit=8):
        super(QLinear, self).__init__(in_features, out_features, bias)
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.weight_quantizer = SymmetricQuantizer(observer = MinMaxObserver(out_features, 'L', w_bit, a_bit))
        self.input_quantizer = AsymmetricQuantizer(observer = EMAMinMaxObserver(out_features, "L", w_bit, a_bit))

    def forward(self, input):
        input = self.input_quantizer(input)
        weight_quant = self.weight_quantizer(self.weight)

        output = F.linear(input, weight_quant, self.bias)
        return output

def inplace_linear(linear, w_bit, a_bit):
    new_layer = QLinear(linear.in_features, linear.out_features, True if linear.bias is not None else False, w_bit, a_bit)
    new_layer.weight = linear.weight
    if linear.bias is not None:
        new_layer.bias = linear.bias
    return new_layer

def inplace_layers(module, w_bits, a_bits, trainloader, train_epochs):
    idx = 0

    def inplace(module, w_bits, a_bits, trainloader, train_epochs):
        nonlocal idx
        last_conv_flag = 0
        last_conv = None
        last_conv_name = None
        total_steps = len(trainloader) * train_epochs

        for name, child in module.named_children():
            if isinstance(child, (nn.modules.batchnorm._BatchNorm)):
                if last_conv is None:
                    continue
                fused_qconv = inplace_conv_bn(last_conv, child, total_steps, w_bits[idx], a_bits[idx])
                module._modules[last_conv_name] = fused_qconv
                module._modules[name] = nn.Identity()
                last_conv = None
                last_conv_flag = 0
                idx = idx + 1

            if last_conv_flag == 1:
                qconv = inplace_conv(last_conv, w_bits[idx], a_bits[idx])
                module._modules[last_conv_name] = qconv

                last_conv = None
                last_conv_flag = 0
                idx = idx + 1

            if isinstance(child, nn.Conv2d):
                last_conv = child
                last_conv_name = name
                last_conv_flag = 1

            if isinstance(child, nn.Linear):
                qlinear = inplace_linear(child, w_bits[idx], a_bits[idx])
                module._modules[name] = qlinear
            else:
                inplace(child, w_bits, a_bits, trainloader, train_epochs)
        return module

    module = inplace(module, w_bits, a_bits, trainloader, train_epochs)
    return module

def getBits(model, B):
    flag = 1
    weight_bits = []
    activate_bits = []
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d):
            if flag == 1:
                weight_bits.append(8)
                activate_bits.append(8)
                flag = 0
            else:
                weight_bits.append(B)
                activate_bits.append(B)
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            weight_bits.append(B)
            activate_bits.append(B)
        if isinstance(layer, nn.Linear):
            weight_bits.append(8)
            activate_bits.append(8)
    return weight_bits, activate_bits