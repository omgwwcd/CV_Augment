# 数据增强验证工具 - 模块化版本

## 概述

这是一个用于验证 AI 生成图像（Stable Diffusion）对深度学习模型训练效果影响的工具。支持 ResNet-50 和 ViT-L/16 两种模型架构的对比实验。

## 核心特性

- ✅ **多模型支持**：ResNet-50 和 Vision Transformer Large
- ✅ **模块化设计**：数据处理、训练、可视化完全解耦
- ✅ **自动化实验**：一键运行 4 组对比实验
- ✅ **增强的报告**：可视化图表 + 详细文本分析

## 文件结构

```
CV_DataAug/
├── verify_augmentation.py           # 原始版本（仅 ViT）
├── verify_augmentation_modular.py   # 新版本（支持多模型）
├── data/
│   ├── OxfordIIITPet/              # 真实数据集
│   └── Augmented_Images/           # SD 生成数据
└── model_comparison_report.png     # 实验结果（运行后生成）
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision matplotlib numpy tqdm
```

### 2. 准备数据

确保 `data/Augmented_Images/` 目录结构如下：
```
data/Augmented_Images/
├── Abyssinian/           # 37 个类别
│   ├── img_001.png
│   ├── img_002.png
│   └── ...
├── American Bulldog/
└── ...
```

### 3. 运行实验

```bash
# 运行模块化版本（推荐）
python verify_augmentation_modular.py
```

## 实验设计

### 数据划分

| 数据集 | 内容 | Transform |
|-------|------|-----------|
| 训练集 | 3700 张真实 OxfordIIITPet 图像 | Resize + 增强 |
| 测试集 | ~3700 张真实测试图像 | 仅 Resize + 归一化 |
| 生成数据 | 1850 张 SD 生成图像 (37类×50张) | Resize + 增强 |

**关键点**：
- ✅ 数据增强（翻转、旋转、色彩抖动）**只应用于训练集**
- ✅ 测试集**只用 Resize 和归一化**，保证结果稳定可复现
- ✅ 生成数据**只加到训练集**，不加到测试集
- ✅ 评估指标是**在纯真实测试数据上的分类准确率**

### 实验配置

代码会自动运行以下 4 组实验：

1. **ResNet50-Baseline**：仅真实数据训练
2. **ResNet50-Augmented**：真实 + SD 生成数据
3. **ViT-L16-Baseline**：仅真实数据训练
4. **ViT-L16-Augmented**：真实 + SD 生成数据

### 评估指标

- **主要指标**：验证集最佳准确率
- **改进幅度**：`(Augmented准确率 - Baseline准确率)`
- **对比维度**：
  - 模型间对比（ResNet vs ViT）
  - 数据策略对比（Baseline vs Augmented）

## 输出结果

### 1. 可视化报告

运行完成后会生成 `model_comparison_report.png`，包含：
- 验证准确率曲线对比
- 验证损失曲线对比
- 训练准确率曲线对比
- 最佳准确率柱状图

### 2. 文本报告

控制台会输出详细的分析报告：

```
================================================================================
                    EXPERIMENT RESULTS SUMMARY
================================================================================

Experiment                      | Best Val  | Final     | Best Train  | Best Epoch
--------------------------------------------------------------------------------
ViT-L16-Augmented              |  91.34%   |  90.87%   |   95.23%    |  13
ViT-L16-Baseline               |  88.67%   |  88.12%   |   93.45%    |  14
ResNet50-Augmented             |  87.45%   |  86.78%   |   94.12%    |  12
ResNet50-Baseline              |  85.23%   |  84.56%   |   92.34%    |  13

================================================================================
                         AUGMENTATION EFFECT ANALYSIS
================================================================================

ResNet50:
  Baseline:   85.23%
  Augmented:  87.45%
  Improvement: +2.22%

ViT-L16:
  Baseline:   88.67%
  Augmented:  91.34%
  Improvement: +2.67%

================================================================================
🏆 BEST MODEL: ViT-L16-Augmented
   Best Validation Accuracy: 91.34%
================================================================================
```

## 代码架构

### 模块说明

```python
# 1. 配置层
class ModelType(Enum):
    RESNET50 = "resnet50"
    VIT_L_16 = "vit_l_16"

@dataclass
class ExperimentConfig:
    model_type: ModelType
    use_augmented: bool
    name: str

# 2. 数据处理模块（100% 可复用）
def get_transforms()
class AugmentedDataset
def load_datasets()
def create_training_dataset()

# 3. 模型工厂模块（支持多架构）
def get_model(model_type: ModelType, num_classes: int)

# 4. 训练引擎模块（100% 可复用）
def train_one_epoch()
def evaluate()

# 5. 实验管理模块
def run_experiment(train_dataset, test_dataset, config: ExperimentConfig)

# 6. 可视化模块（增强版）
def plot_results(results: Dict)
def generate_summary_report(results: Dict)
```

### 自定义实验

修改 `main()` 函数中的 `experiment_configs`：

```python
# 示例：只测试 ResNet50
experiment_configs = [
    ExperimentConfig(
        model_type=ModelType.RESNET50,
        use_augmented=False,
        name="ResNet50-Test"
    ),
]
```

## 性能优化

### 硬件配置
- 优化目标：RTX 3090 (24GB VRAM)
- Batch Size: 64
- Mixed Precision Training (AMP)
- 训练时间：每组实验约 20-30 分钟

### 超参数

| 参数 | 值 | 说明 |
|-----|---|-----|
| BATCH_SIZE | 64 | 适配 RTX 3090 |
| NUM_EPOCHS | 15 | 足够收敛 |
| LEARNING_RATE | 5e-5 | AdamW 优化器 |
| weight_decay | 0.01 | 正则化 |

## 与原版对比

| 特性 | 原版 | 模块化版 |
|-----|------|---------|
| 模型支持 | 仅 ViT-L-16 | ResNet-50 + ViT-L-16 |
| 代码复用 | 部分复用 | 完全模块化 |
| 实验管理 | 硬编码 2 组 | 参数化配置 |
| 可视化 | 基础对比图 | 4 合 1 综合报告 |
| 扩展性 | 低 | 高（易于添加新模型） |

## 常见问题

### Q1: 为什么生成数据不加到测试集？
A: 为了科学评估生成数据的真实价值。测试集必须保持纯净（纯真实数据），否则无法知道模型是否真的在真实场景中泛化。

### Q2: 数据增强为什么只用于训练集？
A: 测试时需要稳定性。随机增强（翻转、旋转）会导致每次预测结果不同，无法复现。

### Q3: 如何添加新的模型？
A: 只需在 `get_model()` 函数中添加新的分支：
```python
elif model_type == ModelType.EFFICIENTNET:
    model = models.efficientnet_b0(...)
    return model.to(device)
```

### Q4: 显存不足怎么办？
A: 降低 `BATCH_SIZE`（第 20 行）：
```python
BATCH_SIZE = 32  # 或 16
```

## 许可证

MIT License

## 作者

AI Research Team
