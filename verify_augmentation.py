import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from torch.cuda.amp import autocast, GradScaler

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Configuration optimized for RTX 3090 (24GB VRAM)
# We use ViT-L-16 for better performance since we have the hardware
BATCH_SIZE = 64  # Increased for 3090
NUM_EPOCHS = 15  # Slightly more epochs to see the effect of augmentation
LEARNING_RATE = 5e-5 # Lower learning rate often better for larger models/fine-tuning
NUM_CLASSES = 37

# Transforms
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

class AugmentedDataset(Dataset):
    def __init__(self, root_dir, valid_classes, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.valid_classes = valid_classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(valid_classes)}
        self.samples = []
        
        if not os.path.exists(root_dir):
            print(f"Warning: Augmented path {root_dir} does not exist.")
            return

        for folder_name in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, folder_name)
            if os.path.isdir(folder_path):
                # Handle both "Abyssinian" and "American_Bulldog" -> "American Bulldog"
                class_name = folder_name.replace('_', ' ')
                
                if class_name in self.class_to_idx:
                    label = self.class_to_idx[class_name]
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

def get_model(num_classes):
    # Using ViT-L-16 for SOTA performance on 3090
    model = models.vit_l_16(weights=models.ViT_L_16_Weights.DEFAULT)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model.to(device)

def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Mixed Precision Training
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / total, correct / total

def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return running_loss / total, correct / total

def run_experiment(train_dataset, test_dataset, experiment_name):
    print(f"\n>>> {experiment_name}")
    print(f"Training set size: {len(train_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    model = get_model(NUM_CLASSES)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scaler = GradScaler()
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc = evaluate(model, test_loader, criterion)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
    return history

def plot_results(h_orig, h_aug):
    plt.figure(figsize=(14, 6))
    epochs = range(1, NUM_EPOCHS + 1)
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, h_orig['val_acc'], 'b-o', label='Baseline (Original)')
    plt.plot(epochs, h_aug['val_acc'], 'r-s', label='Augmented (Original + Diffusion)')
    plt.title('Validation Accuracy Comparison (ViT-L-16)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, h_orig['val_loss'], 'b-o', label='Baseline')
    plt.plot(epochs, h_aug['val_loss'], 'r-s', label='Augmented')
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('vit_augmentation_report.png')
    print("\n[Analysis] Results saved to 'vit_augmentation_report.png'")

def main():
    # 1. Load Data
    print("Initializing datasets...")
    data_root = './data'
    orig_train = datasets.OxfordIIITPet(root=data_root, split='trainval', target_types='category', download=True, transform=train_transform)
    orig_test = datasets.OxfordIIITPet(root=data_root, split='test', target_types='category', download=True, transform=val_transform)
    
    # 2. Load Augmented Data (50 images per class)
    aug_path = os.path.join(data_root, 'Augmented_Images')
    aug_dataset = AugmentedDataset(aug_path, orig_train.classes, transform=train_transform)
    
    if len(aug_dataset) == 0:
        print("Error: No augmented images found in", aug_path)
        return

    # 3. Baseline Experiment
    hist_orig = run_experiment(orig_train, orig_test, "Experiment 1: Original Only")
    
    # 4. Augmented Experiment
    combined_train = ConcatDataset([orig_train, aug_dataset])
    hist_aug = run_experiment(combined_train, orig_test, "Experiment 2: Original + Augmented")
    
    # 5. Visualization
    plot_results(hist_orig, hist_aug)
    
    print("\n" + "="*30)
    print(f"Final Comparison:")
    print(f"Baseline Max Acc:  {max(hist_orig['val_acc'])*100:.2f}%")
    print(f"Augmented Max Acc: {max(hist_aug['val_acc'])*100:.2f}%")
    print(f"Improvement:      {(max(hist_aug['val_acc']) - max(hist_orig['val_acc']))*100:.2f}%")
    print("="*30)

if __name__ == "__main__":
    main()