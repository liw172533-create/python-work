
import torch
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch import nn, optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
from collections import defaultdict
import time

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题



train_dataset = dsets.MNIST(root='./data',  # 文件存放路径
                            train=True,   # 提取训练集
                            transform=transforms.ToTensor(),# 将图像转化为张量，在加载数据时，就可以对图像做预处理
                            download=True) # 当找不到文件的时候，自动下载

test_dataset = dsets.MNIST(root='./data',
                           train=False,
                           transform=transforms.ToTensor(),download=True)



train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=50,
                                           shuffle=True)

indices = range(len(test_dataset))
indices_val = indices[:5000]
indices_test = indices[5000:]

sampler_val = torch.utils.data.sampler.SubsetRandomSampler(indices_val)
sampler_test = torch.utils.data.sampler.SubsetRandomSampler(indices_test)

validation_loader = torch.utils.data.DataLoader(dataset =test_dataset,
                                                batch_size = 50,
                                                shuffle = False,
                                                sampler = sampler_val
                                                )

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=50,
                                          shuffle= False,
                                          sampler = sampler_test
                                          )



depth = [4, 8] # 定义两个卷积层输出的特征图数量，即卷积核的数量
image_size = 28
num_classes = 10
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()

        self.conv1 = nn.Conv2d(1, 4, 5, padding = 2)        # 第一卷积层
        self.pool = nn.MaxPool2d(2, 2)                                      # 2x2 Max池化，每次步进2
        self.conv2 = nn.Conv2d(depth[0], depth[1], 5, padding = 2)                # 第二卷积层
        self.fc1 = nn.Linear(image_size // 4 * image_size // 4 * depth[1] , 512) #全连接层
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x): # 该函数完成神经网络真正的前向运算，在这里把各个组件进行实际的拼装
        x = self.conv1(x)  # 第一层卷积
        x = F.relu(x) # 激活函数用ReLU，防止过拟合
        x = self.pool(x) # 第二层池化，将图片缩小
        x = self.conv2(x) # 第三层卷积，窗口为5，输入输出通道分别为depth[0]=4, depth[1]=8
        x = F.relu(x) # 非线性函数
        x = self.pool(x) # 第四层池化，将图片缩小到原来的1/4
        x = x.view(-1, image_size // 4 * image_size // 4 * depth[1]) # flatten操作
        x = F.relu(self.fc1(x)) # 第五层为全连接，使用ReLU激活函数
        x = F.dropout(x, training=self.training)
        x = self.fc2(x) # 全连接
        return x

    def retrieve_features(self, x):
        feature_map1 = F.relu(self.conv1(x))
        x = self.pool(feature_map1)
        feature_map2 = F.relu(self.conv2(x))
        return (feature_map1, feature_map2)


# ==================== 可视化功能 ====================

def plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies):
    """绘制训练历史曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    ax1.plot(train_losses, label='训练损失', color='blue', alpha=0.7)
    ax1.plot(val_losses, label='验证损失', color='red', alpha=0.7)
    ax1.set_title('训练和验证损失')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 准确率曲线
    ax2.plot(train_accuracies, label='训练准确率', color='green', alpha=0.7)
    ax2.plot(val_accuracies, label='验证准确率', color='orange', alpha=0.7)
    ax2.set_title('训练和验证准确率')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def visualize_conv_weights(model, epoch):
    """可视化卷积核权重"""
    # 获取第一个卷积层的权重
    weights = model.conv1.weight.data.cpu().numpy()
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(f'Epoch {epoch} - 卷积核权重可视化', fontsize=16)
    
    for i in range(min(4, weights.shape[0])):
        ax = axes[i//2, i%2]
        weight = weights[i, 0]  # 第一个通道
        im = ax.imshow(weight, cmap='coolwarm')
        ax.set_title(f'卷积核 {i+1}')
        ax.axis('off')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.show()

def visualize_feature_maps(model, sample_data):
    """可视化特征图"""
    model.eval()
    with torch.no_grad():
        feature_maps = model.retrieve_features(sample_data.unsqueeze(0))
    
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig.suptitle('特征图', fontsize=16)
    
    # 第一层特征图
    fm1 = feature_maps[0].squeeze().cpu().numpy()
    for i in range(min(4, fm1.shape[0])):
        ax = axes[0, i]
        ax.imshow(fm1[i], cmap='viridis')
        ax.set_title(f'第一层特征图 {i+1}')
        ax.axis('off')
    
    # 第二层特征图
    fm2 = feature_maps[1].squeeze().cpu().numpy()
    for i in range(min(4, fm2.shape[0])):
        ax = axes[1, i]
        ax.imshow(fm2[i], cmap='plasma')
        ax.set_title(f'第二层特征图 {i+1}')
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(model, test_loader):
    """绘制混淆矩阵"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    cm = confusion_matrix(all_targets, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.show()
    
    # 计算每个类别的准确率
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    print("\n各数字类别准确率:")
    for i, acc in enumerate(class_accuracy):
        print(f"数字 {i}: {acc:.2%}")

def create_training_summary(train_losses, train_accuracies, val_losses, val_accuracies, final_test_accuracy):
    """创建训练总结报告"""
    print("\n" + "="*50)
    print("训练总结报告")
    print("="*50)
    
    print(f"最终测试准确率: {final_test_accuracy:.2%}")
    print(f"最佳训练准确率: {max(train_accuracies):.2%}")
    print(f"最佳验证准确率: {max(val_accuracies):.2%}")
    print(f"最终训练损失: {train_losses[-1]:.4f}")
    print(f"最终验证损失: {val_losses[-1]:.4f}")
    
    # 训练时间统计
    if hasattr(create_training_summary, 'start_time'):
        training_time = time.time() - create_training_summary.start_time
        print(f"总训练时间: {training_time:.2f} 秒")
    
    print("="*50)


net = ConvNet()

criterion = nn.CrossEntropyLoss() # Loss函数的定义，交叉熵
optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)

def rightness(predictions, labels):
    pred = torch.max(predictions.data, 1)[1]
    rights = pred.eq(labels.data.view_as(pred)).sum()
    return rights, len(labels)


# 记录训练历史
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

# 记录开始时间
create_training_summary.start_time = time.time()

num_epochs = 20

print("开始训练...")
print("="*60)

for epoch in range(num_epochs):
    net.train()
    train_rights = []
    epoch_train_loss = 0.0
    
    # mini batch训练
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.clone().requires_grad_(True), target.clone().detach()
        output = net(data)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_train_loss += loss.item()
        right = rightness(output, target)
        train_rights.append(right)
        
        # 每100个batch打印一次进度
        if batch_idx % 100 == 0:
            train_r = (sum([t[0] for t in train_rights]), sum([t[1] for t in train_rights]))
            train_acc = 100. * train_r[0] / train_r[1]
            avg_loss = epoch_train_loss / (batch_idx + 1)
            print(f'Epoch: {epoch}, Batch: {batch_idx}, Avg Loss: {avg_loss:.6f}, Train Acc: {train_acc:.2f}%')
    
    # 计算epoch平均训练损失和准确率
    avg_train_loss = epoch_train_loss / len(train_loader)
    train_r = (sum([t[0] for t in train_rights]), sum([t[1] for t in train_rights]))
    train_acc = 100. * train_r[0] / train_r[1]
    
    # 验证阶段
    net.eval()
    val_rights = []
    val_loss = 0.0
    
    with torch.no_grad():
        for (data, target) in validation_loader:
            data, target = data.clone().requires_grad_(True), target.clone().detach()
            output = net(data)
            val_loss += criterion(output, target).item()
            right = rightness(output, target)
            val_rights.append(right)
    
    avg_val_loss = val_loss / len(validation_loader)
    val_r = (sum([t[0] for t in val_rights]), sum([t[1] for t in val_rights]))
    val_acc = 100. * val_r[0] / val_r[1]
    
    # 记录历史数据
    train_losses.append(avg_train_loss)
    train_accuracies.append(train_acc)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_acc)
    
    # 打印epoch总结
    print(f'Epoch {epoch} 总结: 训练损失={avg_train_loss:.4f}, 训练准确率={train_acc:.2f}%, '
          f'验证损失={avg_val_loss:.4f}, 验证准确率={val_acc:.2f}%')
    print("-" * 60)
    
    # 每5个epoch进行一次可视化
    if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
        print(f"\nEpoch {epoch} 可视化分析:")
        
        # 可视化卷积核权重
        visualize_conv_weights(net, epoch)
        
        # 可视化特征图（使用验证集的第一个样本）
        sample_data, _ = next(iter(validation_loader))
        visualize_feature_maps(net, sample_data[0])
        
        # 绘制训练历史
        plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies)

print("训练完成！")
print("="*60)



def visualize_predictions(net, test_loader, num_samples=5, figsize=(12, 6)):
    """
    可视化测试集样本的预测结果（包含正确和错误案例）

    参数:
        - net: 训练好的模型
        - test_loader: 测试集DataLoader
        - num_samples: 每种类型（正确/错误）展示的样本数
        - figsize: 图表大小
    """
    net.eval()  # 切换到评估模式
    correct_examples = []  # 存储正确预测的(图像, 真实标签, 预测标签)
    incorrect_examples = []  # 存储错误预测的(图像, 真实标签, 预测标签)

    with torch.no_grad():
        for data, target in test_loader:
            output = net(data)
            pred = torch.argmax(output, dim=1)  # 获取预测类别

            # 遍历当前batch的样本，区分正确/错误预测
            for img, true_label, pred_label in zip(data, target, pred):
                # 图像格式转换：(C, H, W) → (H, W, C)，并归一化到[0, 1]
                img_np = img.squeeze().numpy()  # 移除通道维度（MNIST为单通道）

                if true_label == pred_label:
                    if len(correct_examples) < num_samples:
                        correct_examples.append((img_np, true_label.item(), pred_label.item()))
                else:
                    if len(incorrect_examples) < num_samples:
                        incorrect_examples.append((img_np, true_label.item(), pred_label.item()))

                # 若两种案例均收集到足够样本，提前退出循环
                if len(correct_examples) >= num_samples and len(incorrect_examples) >= num_samples:
                    break

            if len(correct_examples) >= num_samples and len(incorrect_examples) >= num_samples:
                break


    fig, axes = plt.subplots(2, num_samples, figsize=figsize)
    fig.suptitle(f"MNIST测试结果 (准确率: {right_rate:.2%})", fontsize=16)

    # 绘制正确预测样本
    for i, (img, true_label, pred_label) in enumerate(correct_examples):
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title(f"真实: {true_label}\n预测: {pred_label}", color='green')
        axes[0, i].axis('off')

    # 绘制错误预测样本
    for i, (img, true_label, pred_label) in enumerate(incorrect_examples):
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].set_title(f"真实: {true_label}\n预测: {pred_label}", color='red')
        axes[1, i].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整布局，避免标题遮挡
    plt.show()

print("\n开始测试...")
net.eval()
vals = []

# 对测试集进行循环
for data, target in test_loader:
    data, target = data.clone().detach().requires_grad_(True), target.clone().detach()
    output = net(data)
    val = rightness(output, target)
    vals.append(val)

# 计算准确率
rights = (sum([tup[0] for tup in vals]), sum([tup[1] for tup in vals]))
right_rate = 1.0 * rights[0] / rights[1]

print(f"\n最终测试准确率: {right_rate:.2%}")
print("="*60)

print("\n生成最终可视化分析...")

# 1. 绘制混淆矩阵
print("\n1. 混淆矩阵分析:")
plot_confusion_matrix(net, test_loader)

# 2. 可视化预测结果
print("\n2. 预测结果可视化:")
visualize_predictions(net, test_loader, num_samples=5)

# 3. 最终训练历史可视化
print("\n3. 训练历史总结:")
plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies)

# 4. 创建训练总结报告
print("\n4. 训练总结报告:")
create_training_summary(train_losses, train_accuracies, val_losses, val_accuracies, right_rate)

print("\n所有可视化分析完成！")
print("="*60)