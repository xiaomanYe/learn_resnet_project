import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time


# 定义ResNet18模型
# 定义残差块
class BasicBlock(nn.Module):
    expansion = 1

    # 参数含义：in_channel:输入特征图的通道数；out_channel:输出特征图的通道数；stride:卷积步长；downsample:是否需要下采样（用于调整
    # 输入输出维度差异）
    def __init__(self, in_channels, out_channels, stride=1):
        # 调用父类nn.Module的构造函数
        super(BasicBlock, self).__init__()
        # 第一个卷积层（3*3卷积核）
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        # 批归一化层（加速训练并稳定模型）
        self.bn1 = nn.BatchNorm2d(out_channels)
        # 激活函数
        self.relu = nn.ReLU(inplace=True)
        # 第二个卷积层（3*3卷积核）
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        # 第二个批归一化层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 残差
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, self.expansion * out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 残差连接
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=100):
        super(ResNet18, self).__init__()
        # 通道数
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # 初始最大池化层
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 全连接层（分类器）
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


# 数据预处理
# 将多个图像变换组合在一起
# ToTensor将PIL图像或numpy数组转换为PyTorch张量，并将像素值从【0，255】缩放到【0，1】
# mean CIFAR-10数据集的RGB通道均值
# std CIFAR-19数据集的RGB通道标准差
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

# 加载CIFAR100数据集
trainset = torchvision.datasets.CIFAR100(root='./data', train=True,
                                        download=True, transform=transform_train)
trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR100(root='./data', train=False,
                                       download=True, transform=transform_test)
testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

# 类别标签
classes = ('beaver', 'dolphin', 'otter', 'seal', 'whale','aquarium fish', 'flatfish', 'ray', 'shark', 'trout',
           'orchid', 'poppy', 'rose', 'sunflower', 'tulip',
           'bottle', 'bowl', 'can', 'cup', 'plate',
           'apple', 'mushroom', 'orange', 'pear', 'sweet pepper',
           'clock', 'keyboard', 'lamp', 'telephone', 'television',
           'bed', 'chair', 'couch', 'table', 'wardrobe',
           'bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach',
           'bear', 'leopard', 'lion', 'tiger', 'wolf',
           'bridge', 'castle', 'house', 'road', 'skyscraper',
           'cloud', 'forest', 'mountain', 'plain', 'sea',
           'camel', 'cattle', 'chimpanzee', 'elephant', 'kangaroo',
           'fox', 'porcupine', 'possum', 'raccoon', 'skunk',
           'crab', 'lobster', 'snail','spider', 'worm',
           'baby', 'boy', 'girl', 'man', 'woman',
           'crocodile', 'dinosaur', 'lizard', 'snake', 'turtle',
           'hamster', 'mouse', 'rabbit', 'shrew', 'squirrel',
           'maple', 'oak', 'palm', 'pine', 'willow',
           'bicycle', 'bus', 'motorcycle', 'pickup truck', 'train',
           'lawn-mower', 'rocket', 'streetcar', 'tank', 'tractor')

# 初始化模型、损失函数和优化器
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# model = ResNet18().to(device)
model = ResNet18().to(device)
# model.load_state_dict(torch.load('resnet18_cifar10.pth',weights_only=True,map_location=device))

# 损失函数、优化器、学习率调度器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
# LR按照余弦函数规律平滑变化
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)


# 每经过30个epoch，学习率乘以0.1（衰减率为0.1）
# scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, acc, path='checkpoint.pth'):
    state = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'best_acc': best_acc
    }
    torch.save(state, path)
    print(f'Model saved to {path}')

def load_checkpoint(model, optimizer, scheduler, path, device):
    if not os.path.exists(path):
        print('No checkpoint found, training from scratch.')
        return 0, 0.0
    print(f'Loading checkpoint from {path}')
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_acc = checkpoint.get('best_acc', 0.0)
    print(f'Resumed from epoch {start_epoch}, best acc {best_acc:.2f}%')
    return start_epoch, best_acc

# 训练函数
def train(epoch):
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    start = time.time()

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()  # 梯度清零
        outputs = model(inputs)
        loss = criterion(outputs, targets)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch} | Batch: {batch_idx}/{len(trainloader)} | '
                  f'Loss: {train_loss / (batch_idx + 1):.3f} | Acc: {100. * correct / total:.3f}%')
    end = time.time()
    print(f'Epoch {epoch} finished. Time:{end - start:.2f}s')


# 测试函数
def test(epoch):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    # 关闭梯度计算
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    # loss_test.append(test_loss / len(testloader))
    print(f'Test Epoch: {epoch} | Loss: {test_loss / len(testloader):.3f} | '
          f'Acc: {100. * correct / total:.3f}%')

    return 100. * correct / total


# 主训练流程
def main():
    start_time = time.time()
    best_acc = 0.0
    checkpoint_path = 'resnet18_cifar100_checkpoint.pth'
    best_model_path = 'resnet18_cifar100_best.pth'

    for epoch in range(200):
        print(f'\nEpoch: {epoch}')
        train(epoch)
        acc = test(epoch)
        scheduler.step()  # 更新学习率
        # acc_test.append(acc)

        # 保存最近模型
        save_checkpoint(model, optimizer, scheduler, epoch, best_acc, acc, checkpoint_path)
        # 保存最佳模型
        if acc > best_acc:
            print(f'Saving model... Acc: {acc:.3f}%')
            torch.save(model.state_dict(), best_model_path)
            best_acc = acc

    end_time = time.time()
    print(f'Training completed in {end_time - start_time:.2f} seconds')
    print(f'Best accuracy: {best_acc:.3f}%')


# loss_train = []
# loss_test = []
# acc_train = []
# acc_test = []
if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    main()
    # print(f'loss_train is {loss_train}')
    # print(f'loss_test is {loss_test}')
    # print(f'acc_train is {acc_train}')
    # print(f'acc_test is {acc_test}')