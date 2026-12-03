# 实验六：Inception网络
## 一、实验目的
本次实验在基于Inception-v3官方网络架构及官方权重，通过训练Fashion-MNIST数据集去做分类模型，旨在通过这次实验理解Inception网络的构建和结构等知识。并且这次是直接调用官方的Inceptionv3权重，所以这更是一次迁移学习的实验，帮助我从这次迁移学习的实验中理解迁移学习的理论知识。

## 二、实验内容
### 1.导入必要库

使用 PyTorch 定义分类层、计算交叉熵并更新模型参数，使用 Torchvision 加载 Fashion-MNIST、构建图像预处理流程和引入预训练模型。通过 NumPy 生成抽样索引，再用 `Subset` 构建训练和测试子集。若需要查看模型结构，可调用导入的 `summary`。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np
```
### 2.设置超参数和设备

将批大小设为 16。程序在 CUDA 可用时使用 GPU，否则使用 CPU，后续将模型和每批数据移到同一设备上。

```python
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
### 3.加载数据

先将 Fashion-MNIST 的灰度图缩放到 `299×299`，扩展为三通道后转换成张量，使输入形状适配 Inception-v3。代码用固定种子 42 分别从官方训练集和测试集中无放回抽样。实际样本数按 `len(dataset) // n` 计算，因此 `n = 100` 对应约 1% 的数据，即 600 张训练图和 100 张测试图。训练加载器每轮打乱样本顺序，测试加载器按固定顺序读取。

```python
# ---- 1. 数据: Fashion-MNIST 3×299×299, 仅取 n % ----
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True,  download=True, transform=transform)
test_full  = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 100  # 根据硬件实际情况选取不同比例的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)// n, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full)// n,  replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True)
test_loader  = torch.utils.data.DataLoader(Subset(test_full,  test_idx),
                                           batch_size=batch_size, shuffle=False)
```
### 4.导入官方模型

加载 Inception-v3 的预训练权重，并将主分类头 `fc` 改为输出 Fashion-MNIST 的 10 个类别。Adam 接收整个模型的参数，学习率设为 `1e-4`，因此训练时会同时微调预训练特征层和新分类头。

```python
# ---- 2. 导入官方 Inception-v3和权重, 只换 fc ----
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
# summary(model, input_size=(3, 299, 299))
```
### 5.训练及测试

共训练 10 轮，日志中的轮次从 0 开始。每轮训练时取主分类头的 `logits` 计算交叉熵，通过反向传播和 Adam 更新参数。每轮结束后切换到评估模式，在关闭梯度计算的情况下计算测试准确率和测试损失，并将两项指标分别存入 `accs` 和 `losses`。

```python
# ---- 3. 训练 / 测试 ----
epochs = 10
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
```
```text
输出：
epoch 0: loss=1.1330, acc=0.7200
epoch 1: loss=0.6941, acc=0.7300
epoch 2: loss=0.5765, acc=0.8100
epoch 3: loss=0.5528, acc=0.8000
epoch 4: loss=0.5789, acc=0.7900
epoch 5: loss=0.5396, acc=0.7800
epoch 6: loss=0.5836, acc=0.8100
epoch 7: loss=0.5152, acc=0.7700
epoch 8: loss=0.6789, acc=0.7900
epoch 9: loss=0.5343, acc=0.7900
```
### 6.结果可视化

训练完成后，根据已记录的 `losses` 和 `accs` 绘制两张并排的测试曲线。横轴沿用日志中的轮次编号，右图将准确率换算为百分比，便于同时观察损失下降和预测正确率变化。

```python
# ---- 4. 测试集 Loss 和 Accuracy 可视化 ----
import matplotlib.pyplot as plt

epoch_indices = range(len(losses))
fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)

loss_ax.plot(epoch_indices, losses, marker='o')
loss_ax.set(title='Test Loss', xlabel='Epoch', ylabel='Loss')
loss_ax.grid(alpha=0.3)

acc_ax.plot(epoch_indices, [acc * 100 for acc in accs], marker='o', color='tab:orange')
acc_ax.set(title='Test Accuracy', xlabel='Epoch', ylabel='Accuracy (%)')
acc_ax.grid(alpha=0.3)

fig.tight_layout()
plt.show()
```
![](./images/62707287982100.png)

## 三、实验结果与分析

测试损失从第 0 轮的 1.1330 降到第 2 轮的 0.5765，同期准确率由 72% 升到 81%，主要改善集中在前几轮。之后准确率在 77%～81% 之间波动，第 2 轮和第 6 轮均达到 81%。最后一轮的损失为 0.5343，准确率为 79%，比第 0 轮提高 7 个百分点。

第 7 轮的测试损失最低，达到 0.5152，当轮准确率为 77%。交叉熵会受到模型为真实类别分配的概率影响，准确率只统计预测类别正确的比例，因此两项指标的最佳轮次可以不同。

本次评估基于 100 张测试图，每多判对或判错一张图，准确率就会变化 1 个百分点。测试损失是各批交叉熵的等权平均，最后一批只有 4 张图，但与 16 张图的批次权重相同。以上结果反映了本次抽样下的模型表现。

## 四、实验心得与总结

通过本次实验，我把 Fashion-MNIST 的单通道输入转换成 Inception-v3 所需的形状，并通过替换分类头把预训练模型用于服饰分类。代码只修改了主分类头的结构，优化器仍会更新整个模型的参数，这让我具体理解了更换分类头后进行全模型微调的做法。

同时观察损失和准确率曲线，让我注意到模型给真实类别的预测概率与最终分类结果衡量的是不同方面。缩小数据规模可以减少训练时间，但测试集较小时，少量样本的预测变化就会明显反映在准确率上。如果继续评估，我会保留固定的抽样方式便于比较，并扩大测试样本规模来检查结果的稳定性。
