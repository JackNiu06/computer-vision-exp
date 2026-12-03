# 实验六：Inception网络
## 一、实验目的
本次实验使用带有官方预训练权重的 Inception-v3 对 Fashion-MNIST 服饰图像进行十分类。通过调整输入图像和分类头，并在目标数据集上微调模型，了解 Inception-v3 的输入与输出结构，熟悉迁移学习的训练和评估流程。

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

先将 Fashion-MNIST 的灰度图缩放到 `299×299`，扩展为三通道后转换成张量，使输入形状适配 Inception-v3。使用固定随机种子 42，分别从原始训练集的 60,000 张图和测试集的 10,000 张图中无放回抽样。参数 `n` 表示数据使用百分比，样本数按 `len(dataset) * n // 100` 计算。本次设置 `n = 10`，取 6,000 张训练图和 1,000 张测试图。可根据硬件和运行时间调整这一比例，设为 100 时使用全量数据。训练加载器每轮打乱样本，测试加载器按固定顺序读取。

```python
# ---- 1. 数据: Fashion-MNIST 3×299×299, 仅取 10% ----
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True,  download=True, transform=transform)
test_full  = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 10  # 根据硬件实际情况选取不同比例的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) * n // 100, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full) * n // 100,  replace=False)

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
epoch 0: loss=0.3281, acc=0.8740
epoch 1: loss=0.2586, acc=0.9100
epoch 2: loss=0.3059, acc=0.9020
epoch 3: loss=0.2862, acc=0.8960
epoch 4: loss=0.3377, acc=0.8860
epoch 5: loss=0.3224, acc=0.9080
epoch 6: loss=0.3344, acc=0.9060
epoch 7: loss=0.3734, acc=0.9070
epoch 8: loss=0.2907, acc=0.9210
epoch 9: loss=0.3565, acc=0.9010
```
### 6.结果可视化

训练完成后，根据记录的 `losses` 和 `accs` 绘制两张并排的测试曲线。横轴沿用日志中的轮次编号，左图展示交叉熵损失，右图以百分比展示准确率，便于比较两项指标随轮次的变化。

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
![](./images/7917151882000.png)

## 三、实验结果与分析

本次使用 10% 的训练集和测试集，共训练 10 轮。测试准确率从第 0 轮的 87.4% 升到第 1 轮的 91.0%，之后有所波动，在第 8 轮达到最高的 92.1%。最后一轮的准确率为 90.1%，比第 0 轮提高 2.7 个百分点。

测试损失在第 1 轮最低，为 0.2586，当轮准确率为 91.0%。准确率最高的第 8 轮损失为 0.2907，最后一轮损失为 0.3565。交叉熵会随模型给真实类别分配的概率变化，准确率则统计预测类别正确的比例，因此两项指标的最佳轮次可以不同。

本次评估基于 1,000 张测试图，每多判对一张，准确率就提高 0.1 个百分点。测试损失按批次等权平均，含 8 张图的最后一批与含 16 张图的完整批次使用相同的批次权重。上述结果对应本次固定抽取的测试子集。

## 四、实验心得与总结

通过本次实验，我把 Fashion-MNIST 的单通道输入转换成 Inception-v3 所需的形状，并通过替换分类头把预训练模型用于服饰分类。代码只修改了主分类头的结构，优化器仍会更新整个模型的参数，这让我具体理解了更换分类头后进行全模型微调的做法。

这次用 10% 的数据完成了从预处理、微调到测试和绘图的流程。曲线显示，准确率在第 8 轮达到最高，而交叉熵在第 1 轮最低。这个结果让我体会到，比较各轮模型表现时需要同时看分类正确率和预测概率。如果继续比较不同训练数据比例，我会固定测试集，让各次运行使用同一组样本进行评估。
