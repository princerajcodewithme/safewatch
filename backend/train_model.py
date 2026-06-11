"""
Action/Threat Classifier using MobileNetV2
Classifies: SAFE vs DANGER (grabbing, threatening, chasing)

Dataset structure:
dataset/
  train/
    safe/     ← normal interactions
    danger/   ← threatening scenes
  val/
    safe/
    danger/
  test/
    safe/
    danger/
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_auc_score, roc_curve)
import seaborn as sns
import json
import os

# ═══════════════════════════════
# CONFIGURATION
# ═══════════════════════════════
CONFIG = {
    "data_dir":    "dataset",
    "model_save":  "action_classifier.pth",
    "img_size":    224,
    "batch_size":  32,
    "epochs":      15,
    "lr":          0.001,
    "num_classes": 2,
    "classes":     ["safe", "danger"]
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ═══════════════════════════════
# DATA TRANSFORMS
# ═══════════════════════════════
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ═══════════════════════════════
# LOAD DATASETS
# ═══════════════════════════════
print("\nLoading datasets...")

train_dataset = datasets.ImageFolder("dataset/train", transform=train_transform)
val_dataset   = datasets.ImageFolder("dataset/val",   transform=val_transform)
test_dataset  = datasets.ImageFolder("dataset/test",  transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

print(f"Train: {len(train_dataset)} images")
print(f"Val:   {len(val_dataset)} images")
print(f"Test:  {len(test_dataset)} images")
print(f"Classes: {train_dataset.classes}")

# ═══════════════════════════════
# MODEL — MobileNetV2 (Transfer Learning)
# ═══════════════════════════════
print("\nLoading MobileNetV2...")

model = models.mobilenet_v2(pretrained=True)

# Freeze base layers
for param in model.features.parameters():
    param.requires_grad = False

# Unfreeze last 3 layers for fine-tuning
for param in model.features[-3:].parameters():
    param.requires_grad = True

# Replace classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, CONFIG["num_classes"])
)

model = model.to(device)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params:     {total_params:,}")
print(f"Trainable params: {trainable_params:,}")

# ═══════════════════════════════
# TRAINING SETUP
# ═══════════════════════════════
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CONFIG["lr"]
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ═══════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0

print("\nStarting training...")
print("="*60)

for epoch in range(CONFIG["epochs"]):
    # Training
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item()
        _, predicted   = outputs.max(1)
        train_total   += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            val_loss    += loss.item()
            _, predicted = outputs.max(1)
            val_total   += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    train_acc = 100.0 * train_correct / train_total
    val_acc   = 100.0 * val_correct   / val_total
    t_loss    = train_loss / len(train_loader)
    v_loss    = val_loss   / len(val_loader)

    history["train_loss"].append(t_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(v_loss)
    history["val_acc"].append(val_acc)

    scheduler.step()

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), CONFIG["model_save"])
        print(f"Epoch {epoch+1:02d}/{CONFIG['epochs']} | "
              f"Train Loss: {t_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {v_loss:.4f} | Val Acc: {val_acc:.2f}% | SAVED")
    else:
        print(f"Epoch {epoch+1:02d}/{CONFIG['epochs']} | "
              f"Train Loss: {t_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {v_loss:.4f} | Val Acc: {val_acc:.2f}%")

print(f"\nBest Val Accuracy: {best_val_acc:.2f}%")

# ═══════════════════════════════
# TESTING + METRICS
# ═══════════════════════════════
print("\nEvaluating on test set...")

model.load_state_dict(torch.load(CONFIG["model_save"]))
model.eval()

all_preds  = []
all_labels = []
all_probs  = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# Metrics
test_acc  = 100.0 * np.mean(all_preds == all_labels)
report    = classification_report(all_labels, all_preds,
                                   target_names=CONFIG["classes"],
                                   output_dict=True)
auc_score = roc_auc_score(all_labels, all_probs)
cm        = confusion_matrix(all_labels, all_preds)

TP = cm[1][1]; TN = cm[0][0]
FP = cm[0][1]; FN = cm[1][0]

precision = TP / (TP + FP + 1e-8)
recall    = TP / (TP + FN + 1e-8)
f1        = 2 * precision * recall / (precision + recall + 1e-8)

print("\n" + "="*60)
print("TEST RESULTS")
print("="*60)
print(f"Test Accuracy:  {test_acc:.2f}%")
print(f"Precision:      {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:         {recall:.4f} ({recall*100:.2f}%)")
print(f"F1 Score:       {f1:.4f} ({f1*100:.2f}%)")
print(f"AUC-ROC Score:  {auc_score:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TP={TP} FN={FN}")
print(f"  FP={FP} TN={TN}")
print("="*60)

# Save metrics
metrics = {
    "test_accuracy":  round(test_acc, 2),
    "precision":      round(precision * 100, 2),
    "recall":         round(recall * 100, 2),
    "f1_score":       round(f1 * 100, 2),
    "auc_roc":        round(auc_score, 4),
    "confusion_matrix": cm.tolist(),
    "best_val_acc":   round(best_val_acc, 2),
    "total_params":   total_params,
    "trainable_params": trainable_params
}

with open("model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nMetrics saved to model_metrics.json")

# ═══════════════════════════════
# PLOTS
# ═══════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SafeWatch — Action Classifier Training Results", fontsize=16, fontweight='bold')

# Accuracy
axes[0,0].plot(history["train_acc"], 'b-o', label="Train", linewidth=2)
axes[0,0].plot(history["val_acc"],   'r-o', label="Val",   linewidth=2)
axes[0,0].set_title("Model Accuracy"); axes[0,0].set_xlabel("Epoch")
axes[0,0].set_ylabel("Accuracy (%)");  axes[0,0].legend(); axes[0,0].grid(True)

# Loss
axes[0,1].plot(history["train_loss"], 'b-o', label="Train", linewidth=2)
axes[0,1].plot(history["val_loss"],   'r-o', label="Val",   linewidth=2)
axes[0,1].set_title("Model Loss"); axes[0,1].set_xlabel("Epoch")
axes[0,1].set_ylabel("Loss");      axes[0,1].legend(); axes[0,1].grid(True)

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[1,0],
            xticklabels=CONFIG["classes"], yticklabels=CONFIG["classes"])
axes[1,0].set_title("Confusion Matrix")
axes[1,0].set_ylabel("Actual"); axes[1,0].set_xlabel("Predicted")

# ROC Curve
fpr, tpr, _ = roc_curve(all_labels, all_probs)
axes[1,1].plot(fpr, tpr, 'b-', linewidth=2, label=f"AUC = {auc_score:.3f}")
axes[1,1].plot([0,1],[0,1],'r--')
axes[1,1].set_title("ROC Curve"); axes[1,1].set_xlabel("False Positive Rate")
axes[1,1].set_ylabel("True Positive Rate"); axes[1,1].legend(); axes[1,1].grid(True)

plt.tight_layout()
plt.savefig("training_results.png", dpi=150, bbox_inches='tight')
print("Training plots saved to training_results.png")
print("\nDONE! Model ready.")