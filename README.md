# Attention-Enhanced CNN for SSVEP Classification

基于注意力机制的卷积神经网络用于稳态视觉诱发电位（SSVEP）分类的PyTorch实现。

## 项目简介

本项目实现了两个深度学习模型用于SSVEP-BCI信号分类：
- **CCNN**: 基线卷积神经网络模型
- **atten-CCNN**: 带有Squeeze-and-Excitation (SE) 注意力机制的增强版CCNN

数据集：[Nakanishi 12-class SSVEP Dataset](https://github.com/mnakanishi/12JFPM_SSVEP)

## 项目结构

```
atten-CCNN/
├── config.py                    # 统一配置文件
├── train.py                     # 训练脚本（SI/SD策略）
├── run_full_experiment.py       # 完整实验自动化脚本
├── src/
│   ├── models/
│   │   ├── ccnn.py             # 基线CCNN模型
│   │   ├── atten_ccnn.py       # 注意力增强CCNN模型
│   │   └── se_block.py         # Squeeze-and-Excitation模块
│   ├── preprocessing.py         # 信号预处理（滤波、FFT）
│   ├── dataset.py              # 数据加载和管理
│   ├── trainer.py              # 训练循环（含Early Stopping）
│   └── evaluator.py            # 评估指标计算
├── data/
│   └── 12JFPM_SSVEP/           # 数据集目录（需下载）
│       ├── s1.mat
│       ├── s2.mat
│       └── ...
├── results/                     # 训练结果JSON文件
└── experiment_results/          # 完整实验结果和可视化
```

## 环境要求

```bash
# Python >= 3.8
pip install numpy scipy torch matplotlib
```

## 数据准备

1. 下载数据集：
```bash
# 克隆数据集仓库
git clone https://github.com/mnakanishi/12JFPM_SSVEP.git

# 或手动下载.mat文件到 data/12JFPM_SSVEP/
```

2. 确保数据目录结构：
```
data/12JFPM_SSVEP/
├── s1.mat
├── s2.mat
├── ...
└── s10.mat
```

## 快速开始

### 1. 单次训练

**Subject-Independent (SI) 训练 - 留一受试者交叉验证**：
```bash
# 默认：atten-CCNN, SI策略, 1.0s数据窗, 3通道(O1,Oz,O2)
python train.py --model atten-ccnn --strategy si --segment-length 1.0

# 使用单通道(Oz)
python train.py --model atten-ccnn --strategy si --segment-length 1.0 --channels 6

# 基线CCNN模型
python train.py --model ccnn --strategy si --segment-length 1.0
```

**Subject-Dependent (SD) 训练 - 10折交叉验证**：
```bash
python train.py --model atten-ccnn --strategy sd --segment-length 1.0
```

**自定义参数**：
```bash
python train.py \
  --model atten-ccnn \
  --strategy si \
  --segment-length 0.6 \
  --channels 5 6 7 \
  --epochs 120 \
  --patience 20 \
  --verbose
```

### 2. 完整实验

运行所有配置（2模型 × 2策略 × 5时间窗 × 2通道配置 = 40个实验）：

```bash
# 默认：运行所有配置
python run_full_experiment.py

# 仅运行SI策略
python run_full_experiment.py --strategies si

# 仅运行特定时间窗
python run_full_experiment.py --segment-lengths 0.6 1.0

# 仅运行3通道配置
python run_full_experiment.py --channels-configs 3ch

# 仅运行单通道配置
python run_full_experiment.py --channels-configs 1ch

# 快速测试（减少epochs）
python run_full_experiment.py --epochs 30 --segment-lengths 1.0
```

### 3. 加载已有结果并可视化

```bash
python run_full_experiment.py \
  --skip-train \
  --results-file experiment_results/full_experiment_20250101_120000.json
```

## 模型架构

### CCNN (基线模型)
```
Input: (batch, num_channels, num_features)
  ↓
Conv1 (spatial: Nch×1) → BN → ReLU → Dropout(0.25)
  ↓
Conv2 (spectral: 1×20) → BN → ReLU → Dropout(0.25)
  ↓
Flatten → FC(144) → ReLU → FC(num_classes)
  ↓
Output: (batch, 12)
```

### atten-CCNN (注意力增强)
```
Input: (batch, num_channels, num_features)
  ↓
Conv1 (spatial) → BN → ReLU → [AttentionBlock: Dropout + SE] ← 关键改进
  ↓
Conv2 (spectral) → BN → ReLU → [AttentionBlock: Dropout + SE] ← 关键改进
  ↓
Flatten → FC(144) → ReLU → FC(num_classes)
  ↓
Output: (batch, 12)
```

**AttentionBlock** = Dropout → SE Block (通道注意力权重应用于dropout前的特征)

## 训练策略

### Subject-Independent (SI)
- **交叉验证**: 留一受试者法 (LOSO)
- **训练集**: N-1 个受试者
- **验证集**: 1 个受试者
- **标准化**: 在训练集上计算均值/标准差，应用到验证集
- **Batch size**: 256
- **目的**: 评估模型对新用户的泛化能力

### Subject-Dependent (SD)
- **交叉验证**: 10折交叉验证（每个受试者独立）
- **训练集**: 90% 样本（9折）
- **验证集**: 10% 样本（1折）
- **标准化**: 在每折的训练集上计算统计量
- **Batch size**: 16
- **目的**: 评估受试者特定模型的性能

## 数据预处理流程

```
原始EEG (targets, channels, samples, trials)
  ↓
1. 分段提取 (从刺激开始后39个样本点开始)
  ↓
2. 带通滤波 (Butterworth 4阶, 6-80 Hz)
  ↓
3. FFT变换 (1024点, 零填充)
  ↓
4. 复数频谱提取 [实部, 虚部] 拼接
  ↓
5. Z-score标准化 (在训练集上计算μ,σ)
  ↓
特征: (num_samples, num_channels, num_features)
```

## 关键超参数

```python
# 数据
num_subjects = 10
num_targets = 12 (SSVEP频率类别)
num_trials = 15 (每类)
sampling_rate = 256 Hz

# 预处理
filter_low = 6.0 Hz
filter_high = 80.0 Hz
n_fft = 1024

# 模型
num_filters = 32
dropout_rate = 0.25
se_reduction_ratio = 16

# 训练
learning_rate = 0.001
momentum = 0.9
weight_decay = 0.001
num_epochs = 120
patience = 20 (Early Stopping)
batch_size_si = 256
batch_size_sd = 16
```

## 输出结果

### 训练结果 (results/)
每次训练生成JSON文件：
```json
{
  "model": "atten-ccnn",
  "strategy": "subject-independent",
  "segment_length": 1.0,
  "channels": [5, 6, 7],
  "mean_accuracy": 0.6417,
  "std_accuracy": 0.1234,
  "itr": 45.67,
  "per_subject": [0.65, 0.72, ...],
  "elapsed_time": 1234.5
}
```

### 实验结果 (experiment_results/)
- `full_experiment_YYYYMMDD_HHMMSS.json`: 所有结果汇总
- `comparison_si_3ch.png`: SI策略+3通道对比图
- `comparison_si_1ch.png`: SI策略+单通道对比图
- `comparison_sd_3ch.png`: SD策略+3通道对比图
- `comparison_sd_1ch.png`: SD策略+单通道对比图

每张图包含：
- 左图：准确率对比（带误差棒）
- 右图：ITR (bits/min) 对比

### 统计检验
配对t检验比较CCNN vs atten-CCNN：
- t统计量
- p值（*, **, ***）
- Cohen's d效应量

## 通道配置

数据集包含8个通道：`PO7, PO3, POz, PO4, PO8, O1, Oz, O2`

支持的配置：
- **3通道** (`--channels 5 6 7` 或 `--channels-configs 3ch`): O1, Oz, O2
- **单通道** (`--channels 6` 或 `--channels-configs 1ch`): Oz

索引对应关系：
```
0: PO7,  1: PO3,  2: POz,  3: PO4
4: PO8,  5: O1,   6: Oz,   7: O2
```

## 性能评估

**准确率 (Accuracy)**:
- SI策略：10个受试者准确率的均值±标准差
- SD策略：10个受试者各自10折CV均值的grand mean±std

**信息传输率 (ITR, bits/min)**:
```
ITR = [log₂(K) + P·log₂(P) + (1-P)·log₂((1-P)/(K-1))] × 60/T

其中:
- K = 12 (类别数)
- P = 准确率
- T = segment_length + 0.55 (数据窗+视线转移时间)
```

## Early Stopping机制

为防止过拟合，实现了Early Stopping：
- **监控指标**: 验证集准确率
- **Patience**: 20 epochs（可通过`--patience`调整）
- **策略**: 验证准确率连续20个epoch未提升则停止训练
- **恢复**: 自动恢复验证集上最佳的模型参数

## 常见问题

**Q: 训练时显示"Data not found"**
A: 确保数据集在 `data/12JFPM_SSVEP/` 目录下，包含s1.mat到s10.mat文件。

**Q: 如何调整GPU使用？**
A: 代码自动检测CUDA。若需指定GPU：
```python
# 在train.py或run_full_experiment.py开头添加
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 使用GPU 0
```

**Q: 如何修改默认超参数？**
A: 编辑 `config.py` 文件，或通过命令行参数覆盖。

**Q: 训练速度太慢怎么办？**
A:
- 减少 `--epochs` (默认120 → 30-50)
- 仅测试部分配置：`--segment-lengths 1.0 --strategies si`
- 使用GPU加速

**Q: 如何复现论文结果？**
A: 运行完整实验：
```bash
python run_full_experiment.py --epochs 120 --patience 20
```

## 引用

如果使用本代码，请引用相关论文：
```
Li et al. (2024). A convolutional neural network with attention mechanism
for SSVEP-based brain-computer interfaces.
```

数据集引用：
```
Nakanishi, M., et al. (2015). A comparison study of canonical correlation
analysis based methods for detecting steady-state visual evoked potentials.
PloS one, 10(10), e0140703.
```

## License

本项目仅供学术研究使用。

## 联系方式

如有问题或建议，欢迎提Issue。
