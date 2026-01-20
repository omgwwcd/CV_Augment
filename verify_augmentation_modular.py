import os

# 使用清华镜像源加速下载（推荐）
os.environ['HF_ENDPOINT'] = 'https://mirrors.tuna.tsinghua.edu.cn/hugging-face'

# 如果镜像源无法访问，取消注释下面的代理设置
# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Set device (将在main函数中打印，避免num_workers重复打印)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# Configuration
# =============================================================================

class ModelType(Enum):
    """Supported model architectures"""
    RESNET50 = "resnet50"
    VIT_L_16 = "vit_l_16"

@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""
    model_type: ModelType
    use_augmented: bool
    name: str

# Global hyperparameters (optimized for GTX 1650 Ti - 4GB VRAM)
BATCH_SIZE = 32  # 降低批大小以适应4GB显存
NUM_EPOCHS = 30  # 稍微增加训练轮数以补偿较小的批大小
LEARNING_RATE = 1e-4  # 适当提高学习率以配合较小的批大小
NUM_CLASSES = 37
# 梯度裁剪阈值（防止梯度爆炸）
MAX_GRAD_NORM = 1.0
# 是否使用混合精度训练（1650 Ti建议使用以节省显存）
USE_MIXED_PRECISION = True

# =============================================================================
# Data Processing Module (Reusable)
# =============================================================================

def get_transforms():
    """
    Get training and validation transforms.

    Note: Data augmentation (flip, rotation, color jitter) is ONLY applied
    to training data. Test data uses only resize and normalization.
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform

class AugmentedDataset(Dataset):
    """Custom dataset for loading SD-generated images"""
    def __init__(self, root_dir, valid_classes, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.valid_classes = valid_classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(valid_classes)}
        self.samples = []

        if not os.path.exists(root_dir):
            print(f"Warning: Augmented path {root_dir} does not exist.")
            return

        # 创建大小写不敏感的类别映射
        class_to_idx_case_insensitive = {}
        for cls, idx in self.class_to_idx.items():
            class_to_idx_case_insensitive[cls.lower()] = idx
            class_to_idx_case_insensitive[cls.title()] = idx

        for folder_name in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, folder_name)
            if os.path.isdir(folder_path):
                # 统一转换文件夹名：小写、去下划线、去连字符
                folder_name_normalized = folder_name.lower().replace('_', ' ').replace('-', ' ')

                # 使用大小写不敏感的匹配
                if folder_name_normalized in class_to_idx_case_insensitive:
                    label = class_to_idx_case_insensitive[folder_name_normalized]
                    imgs = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

                    for img_name in imgs:
                        self.samples.append((os.path.join(folder_path, img_name), label))

        print(f"Found {len(self.samples)} augmented images in {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = datasets.folder.default_loader(img_path)
        if self.transform:
            image = self.transform(image)
        return image, label

def load_datasets(data_root='./data'):
    """
    Load OxfordIIITPet dataset and augmented images.

    Returns:
        tuple: (orig_train, orig_test, aug_dataset, valid_classes)
    """
    print("Initializing datasets...")
    train_transform, val_transform = get_transforms()

    # Load OxfordIIITPet dataset
    orig_train = datasets.OxfordIIITPet(
        root=data_root,
        split='trainval',
        target_types='category',
        download=True,
        transform=train_transform
    )
    orig_test = datasets.OxfordIIITPet(
        root=data_root,
        split='test',
        target_types='category',
        download=True,
        transform=val_transform
    )

    # Load augmented data (SD-generated images)
    aug_path = os.path.join(data_root, 'Augmented_Images')
    aug_dataset = AugmentedDataset(aug_path, orig_train.classes, transform=train_transform)

    if len(aug_dataset) == 0:
        print(f"Warning: No augmented images found in {aug_path}")

    return orig_train, orig_test, aug_dataset, orig_train.classes

def create_training_dataset(orig_train, aug_dataset, use_augmented: bool):
    """
    Create training dataset with or without augmented data.

    Args:
        orig_train: Original training dataset
        aug_dataset: Augmented image dataset
        use_augmented: Whether to include augmented data

    Returns:
        Dataset: Training dataset (original or combined)
    """
    if use_augmented:
        return ConcatDataset([orig_train, aug_dataset])
    else:
        return orig_train

# =============================================================================
# Model Factory Module (Supports multiple architectures)
# =============================================================================

def get_model(model_type: ModelType, num_classes: int):
    """
    Create a model based on the specified type.
    For ResNet50: Only trains the replaced FC layer (feature extractor frozen)
    For ViT-L16: Full fine-tuning (all parameters trainable)

    Args:
        model_type: Type of model (RESNET50 or VIT_L_16)
        num_classes: Number of output classes

    Returns:
        nn.Module: Initialized model
    """
    if model_type == ModelType.RESNET50:
        # ResNet-50 with ImageNet V2 pretraining (improved accuracy)
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        # Freeze all layers except the final FC layer
        for param in model.parameters():
            param.requires_grad = False

        # Replace final FC layer for 37 classes (this layer will be trainable)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

        # Verify only FC layer is trainable
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Created ResNet-50 with {num_classes} output classes")
        print(f"  Trainable params: {trainable_params:,} / {total_params:,} "
              f"({100*trainable_params/total_params:.2f}%)")

    elif model_type == ModelType.VIT_L_16:
        # Vision Transformer Large (patch size 16x16)
        # Full fine-tuning: all parameters are trainable
        model = models.vit_l_16(weights=models.ViT_L_16_Weights.DEFAULT)
        # Replace classification head
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

        # Verify all layers are trainable
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Created ViT-L-16 with {num_classes} output classes")
        print(f"  Trainable params: {trainable_params:,} / {total_params:,} "
              f"({100*trainable_params/total_params:.2f}%)")

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return model.to(device)

# =============================================================================
# Training Engine Module (Reusable)
# =============================================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch_num, total_epochs):
    """Train for one epoch with mixed precision"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch_num}/{total_epochs}", ncols=100)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Mixed Precision Training
        if USE_MIXED_PRECISION:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        # 检查 loss 是否为 nan
        if torch.isnan(loss):
            print(f"\n[WARNING] Loss is NaN! Skipping this batch.")
            continue

        scaler.scale(loss).backward()
        # 梯度裁剪，防止梯度爆炸
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })

    return running_loss / total, correct / total

def evaluate(model, loader, criterion):
    """Evaluate model with optional mixed precision"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Evaluating", ncols=100, leave=False)
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # 根据配置决定是否使用混合精度
            if USE_MIXED_PRECISION:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            # 检查 loss 是否为 nan
            if torch.isnan(loss):
                print(f"\n[WARNING] Eval loss is NaN! Skipping this batch.")
                continue

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return running_loss / total, correct / total

# =============================================================================
# Experiment Management Module
# =============================================================================

def run_experiment(train_dataset, test_dataset, config: ExperimentConfig):
    """
    Run a single experiment with specified configuration.

    Args:
        train_dataset: Training dataset
        test_dataset: Test dataset (pure real data)
        config: Experiment configuration

    Returns:
        dict: Training history with keys: train_loss, train_acc, val_loss, val_acc
    """
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT: {config.name}")
    print(f"{'='*70}")
    print(f"  Model Architecture: {config.model_type.value.upper()}")
    print(f"  Training Samples:   {len(train_dataset):,}")
    print(f"  Test Samples:       {len(test_dataset):,}")
    print(f"  Augmented Data:     {'Yes' if config.use_augmented else 'No'}")
    print(f"  Batch Size:         {BATCH_SIZE}")
    print(f"  Epochs:             {NUM_EPOCHS}")
    print(f"  Learning Rate:      {LEARNING_RATE}")
    print(f"{'='*70}\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,  # Windows上建议使用较低的值
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,  # Windows上建议使用较低的值
        pin_memory=True
    )

    # Create model
    model = get_model(config.model_type, NUM_CLASSES)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scaler = GradScaler()

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    print(f"{'Epoch':>6} | {'Train Loss':>12} {'Train Acc':>11} | {'Test Loss':>11} {'Test Acc':>10}")
    print(f"{'-'*70}")

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch+1, NUM_EPOCHS)
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"{epoch+1:6d}/{NUM_EPOCHS} | {train_loss:>10.4f}    {train_acc:>7.2%} | "
              f"{test_loss:>10.4f}  {test_acc:>8.2%}")

    print(f"{'-'*70}")
    best_test_acc = max(history['test_acc'])
    best_epoch = history['test_acc'].index(best_test_acc) + 1
    print(f"  Best Test Accuracy: {best_test_acc:.2%} (Epoch {best_epoch}/{NUM_EPOCHS})")
    print(f"{'='*70}\n")

    return history

# =============================================================================
# Visualization Module (Enhanced for multi-model comparison)
# =============================================================================

def plot_results(results: Dict[str, dict]):
    """
    Plot comprehensive comparison of all experiments.

    Args:
        results: Dictionary mapping experiment names to their histories
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    epochs = range(1, NUM_EPOCHS + 1)

    # Color palette for different experiments
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', '<']

    # Plot 1: Test Accuracy - Model Comparison
    ax = axes[0, 0]
    for idx, (name, history) in enumerate(results.items()):
        ax.plot(epochs, history['test_acc'],
               color=colors[idx % len(colors)],
               marker=markers[idx % len(markers)],
               linestyle='-',
               label=name,
               linewidth=2,
               markersize=6)
    ax.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])

    # Plot 2: Test Loss - Model Comparison
    ax = axes[0, 1]
    for idx, (name, history) in enumerate(results.items()):
        ax.plot(epochs, history['test_loss'],
               color=colors[idx % len(colors)],
               marker=markers[idx % len(markers)],
               linestyle='-',
               label=name,
               linewidth=2,
               markersize=6)
    ax.set_title('Test Loss Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Plot 3: Training Accuracy
    ax = axes[1, 0]
    for idx, (name, history) in enumerate(results.items()):
        ax.plot(epochs, history['train_acc'],
               color=colors[idx % len(colors)],
               marker=markers[idx % len(markers)],
               linestyle='--',
               label=name,
               linewidth=2,
               markersize=6,
               alpha=0.7)
    ax.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])

    # Plot 4: Bar chart of best accuracies
    ax = axes[1, 1]
    best_accs = {name: max(history['test_acc']) for name, history in results.items()}
    x_pos = np.arange(len(best_accs))
    bars = ax.bar(x_pos, [best_accs[name] for name in best_accs.keys()],
                  color=colors[:len(best_accs)],
                  alpha=0.7,
                  edgecolor='black',
                  linewidth=1.5)

    # Add value labels on bars
    for i, (bar, name) in enumerate(zip(bars, best_accs.keys())):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height*100:.2f}%',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title('Best Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Experiment')
    ax.set_ylabel('Best Accuracy')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([name.replace('\n', ' ') for name in best_accs.keys()],
                      rotation=45, ha='right', fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim([0.7, 1.0])

    plt.tight_layout()
    plt.savefig('model_comparison_report.png', dpi=300, bbox_inches='tight')
    print("\n[Visualization] Results saved to 'model_comparison_report.png'")
    plt.close()

def generate_summary_report(results: Dict[str, dict]):
    """Generate a comprehensive text summary of all experiments"""
    print("\n" + "="*80)
    print(" "*20 + "EXPERIMENT RESULTS SUMMARY")
    print("="*80)

    # Calculate metrics
    metrics = {}
    for name, history in results.items():
        best_epoch = np.argmax(history['test_acc']) + 1
        best_test_acc = max(history['test_acc'])
        final_test_acc = history['test_acc'][-1]
        best_train_acc = max(history['train_acc'])

        metrics[name] = {
            'best_epoch': best_epoch,
            'best_test_acc': best_test_acc,
            'final_test_acc': final_test_acc,
            'best_train_acc': best_train_acc
        }

    # Sort by best test accuracy
    sorted_names = sorted(results.keys(), key=lambda x: metrics[x]['best_test_acc'], reverse=True)

    print(f"\n{'Experiment':<30} | {'Best Test':<10} | {'Final':<9} | {'Best Train':<11} | {'Best Epoch'}")
    print("-"*80)
    for name in sorted_names:
        m = metrics[name]
        print(f"{name:<30} | {m['best_test_acc']*100:>7.2f}% | {m['final_test_acc']*100:>6.2f}% | "
              f"{m['best_train_acc']*100:>8.2f}% | {m['best_epoch']:>3}")

    # Calculate improvements
    print("\n" + "="*80)
    print(" "*25 + "AUGMENTATION EFFECT ANALYSIS")
    print("="*80)

    improvements = {}
    for name in results.keys():
        if 'Baseline' in name:
            model_key = name.split('-')[0]  # Extract model name
            augmented_name = f"{model_key}-Augmented"
            if augmented_name in results:
                baseline_acc = metrics[name]['best_test_acc']
                augmented_acc = metrics[augmented_name]['best_test_acc']
                improvement = (augmented_acc - baseline_acc) * 100
                improvements[model_key] = {
                    'baseline': baseline_acc,
                    'augmented': augmented_acc,
                    'improvement': improvement
                }

                print(f"\n{model_key}:")
                print(f"  Baseline:   {baseline_acc*100:.2f}%")
                print(f"  Augmented:  {augmented_acc*100:.2f}%")
                print(f"  Improvement: +{improvement:.2f}%")

    # Find best model
    print("\n" + "="*80)
    best_model = sorted_names[0]
    print(f"🏆 BEST MODEL: {best_model}")
    print(f"   Best Test Accuracy: {metrics[best_model]['best_test_acc']*100:.2f}%")
    print("="*80 + "\n")

# =============================================================================
# Main Execution
# =============================================================================

# ==================== 配置区域 ====================
# 选择要使用的模型架构（取消注释其中一个）
MODEL_TYPE = ModelType.RESNET50
# MODEL_TYPE = ModelType.VIT_L_16
# ==================================================

def main():
    """
    Main function to run baseline vs augmented comparison.
    Uses the model architecture specified in MODEL_TYPE configuration.
    """
    # 打印设备信息（只在主进程中打印）
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # 1. Load all data
    orig_train, orig_test, aug_dataset, _ = load_datasets()

    if len(aug_dataset) == 0:
        print("Error: No augmented images found. Exiting.")
        return

    # 2. Define experiments for the selected model
    model_name = MODEL_TYPE.value.upper()
    experiment_configs = [
        ExperimentConfig(
            model_type=MODEL_TYPE,
            use_augmented=False,
            name=f"{model_name}-Baseline"
        ),
        ExperimentConfig(
            model_type=MODEL_TYPE,
            use_augmented=True,
            name=f"{model_name}-Augmented"
        ),
    ]

    # 3. Run both experiments
    results = {}
    for config in experiment_configs:
        # Create appropriate training dataset
        train_dataset = create_training_dataset(orig_train, aug_dataset, config.use_augmented)
        # Run experiment
        history = run_experiment(train_dataset, orig_test, config)
        results[config.name] = history

    # 4. Visualization and reporting
    plot_results(results)
    generate_summary_report(results)

if __name__ == "__main__":
    main()
