import argparse
import os
import sys
import time

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from resnet18_cifar100 import ResNet18, transform_test, transform_train
#修改处
# from resnet18_cirfar100 import transform_train, transform_test, ResNet18
from uniform.quantization import inplace_layers, getBits, inplace_linear, inplace_conv, \
    inplace_conv_bn


def test():
    global best_acc
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            #?
            print(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                         %(test_loss/(batch_idx+1), 100.*correct/total, correct, total))
    print('Test Acc: {:0.2f}'.format(100.*correct/total))

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='PTQ for ResNet18 CIFAR-19')
    parser.add_argument('-net', type=str, default='ResNet18', help='net type')
    parser.add_argument('-model_path', type=str, default='./resnet18_cifar100_best.pth', help='Path to trained model (.pth)')
    parser.add_argument('-dataset', type=str, default='cifar100',help='dataset type')
    parser.add_argument('-bit', type=int, default=4, help='quanztize bit')
    parser.add_argument('-batch', type=int, default=128, help='batch size for dataloader')
    parser.add_argument('-save_quant_path', type=str, default='./resnet18_quant_bit4_cifar100.pth', help='where to save quantized model (optional)')
    args = parser.parse_args()
    #
    # if args.dataset == 'cifar10':
    #     args.num_classes = 10
    # elif args.dataset == 'cifar100':
    #     args.num_classes = 100
    # else:
    #     print('the network name you have entered is not supported yet')
    #     sys.exit()

    # trainingloader = get_training_dataloader(
    #     args,
    #     num_workers=4,
    #     batch_size=args.batch,
    #     shuffle=True
    # )
    #
    # testloader = get_test_dataloader(
    #     args,
    #     num_workers=4,
    #     batch_size=args.batch,
    #     shuffle=True
    # )
    #修改处
    global device,model,testloader,criterion
    # 加载CIFAR10数据集
    # trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
    #                                         download=True, transform=transform_train)
    # trainloader = DataLoader(trainset, batch_size=args.batch, shuffle=True, num_workers=2)
    #
    # testset = torchvision.datasets.CIFAR10(root='./data', train=False,
    #                                        download=True, transform=transform_test)
    # testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    #加载cifar100数据集
    trainset = torchvision.datasets.CIFAR100(root='./data', train=True,
                                            download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=args.batch, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR100(root='./data', train=False,
                                           download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    #初始化模型
    # model = ResNet18().to(device)
    # 根据数据集自动确定类别数
    num_classes = 100 if args.dataset.lower() == 'cifar100' else 10
    model = ResNet18(num_classes=num_classes).to(device)
    #加载训练好的权重
    if not os.path.exists(args.model_path):
        print(f'Error: model path not found: {args.model_path}')
        sys.exit(1)
    checkpoint=torch.load(args.model_path,map_location=device)
    if isinstance(checkpoint,dict) and 'model_state_dict' in checkpoint:
        state_dict=checkpoint['model_state_dict']
    elif isinstance(checkpoint,dict) and all(isinstance(v,torch.Tensor) for v in checkpoint.values()):
        #直接保存的state_dict
        state_dict=checkpoint
    else:
        state_dict=checkpoint

    try:
        model.load_state_dict(state_dict)
        print("loaded weights successfully.")
    except Exception as e:
        print("Failed.")
        for key in ['state_dict', 'model', 'net', 'model_state']:
            if isinstance(checkpoint, dict) and key in checkpoint:
                try:
                    model.load_state_dict(checkpoint[key])
                    print(f'Loaded weights from checkpoint["{key}"].')
                    break
                except Exception:
                    pass
        else:
            print('Could not find a suitable state_dict in the checkpoint. Exiting.')
            raise

    model.eval()
    # model.load_state_dict(torch.load(args.model_path, map_location=torch.device(device), weights_only=True))
    criterion = nn.CrossEntropyLoss()
    w_bits, a_bits = getBits(model, args.bit)
    t0=time.time()
    model = inplace_layers(model, w_bits, a_bits, trainloader, 200)
    t1=time.time()
    print(f'Calibration finished in {t1-t0:.2f}s')
    # move model to device
    model = model.to(device)
    model.eval()
    print('Evaluating quantized model on test set...')
    test()
    # 保存量化后模型权重
    save_path=args.save_quant_path
    if save_path is None:
        base,ext=os.path.splitext(os.path.basename(args.model_path))
        save_path=f'{base}_quant{args.bit}bit.pth'
    #通常保存model的state_dict即可
    try:
        torch.save(model.state_dict(),save_path)
        print(f'Quantized model saved to {save_path}')
    except Exception as e:
        print('Failed to save quantized model state_dict:', e)

    print('PTQ pipeline finished.')
