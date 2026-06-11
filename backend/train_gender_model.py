"""
Gender Classifier using MobileNetV2
Dataset: UTKFace
Classes: Male vs Female
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import json

CONFIG = {
    "data_dir":   "gender_dataset",
    "model_save": "gender_classifier.pth",
    "img_size":   224,
    "batch_size": 32,
    "epochs":     15,
    "lr":         0.001,
    "classes":    ["female", "male"]
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Transforms
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Load datasets
print("\nLoading datasets...")
train_dataset = datasets.ImageFolder("gender_dataset/train", transform=train_transform)
val_dataset   = datasets.ImageFolder("gender_dataset/val",   transform=val_transform)
test_dataset  = datasets.ImageFolder("gender_dataset/test",  transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

print(f"Train: {len(train_dataset)} images")
print(f"Val:   {len(val_dataset)} images")
print(f"Test:  {len(test_dataset)} images")
print(f"Classes: {train_dataset.classes}")

# Model
print("\nLoading MobileNetV2...")
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

for param in model.features.parameters():
    param.requires_grad = False

for param in model.features[-4:].parameters():
    param.requires_grad = True

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 2)
)

model = model.to(device)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params:     {total_params:,}")
print(f"Trainable params: {trainable_params:,}")

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CONFIG["lr"]
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# Training loop
history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
best_val_acc = 0.0

print("\nStarting training...")
print("="*60)

for epoch in range(CONFIG["epochs"]):
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss    += loss.item()
        _, predicted   = outputs.max(1)
        train_total   += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()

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

# Testing
print("\nEvaluating on test set...")
model.load_state_dict(torch.load(CONFIG["model_save"], map_location=device))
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
        all_probs.extend(probs[:,1].cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

test_acc  = 100.0 * np.mean(all_preds == all_labels)
auc_score = roc_auc_score(all_labels, all_probs)
cm        = confusion_matrix(all_labels, all_preds)

TP = cm[1][1]; TN = cm[0][0]
FP = cm[0][1]; FN = cm[1][0]

precision = TP / (TP + FP + 1e-8)
recall    = TP / (TP + FN + 1e-8)
f1        = 2 * precision * recall / (precision + recall + 1e-8)

print("\n" + "="*60)
print("GENDER CLASSIFIER TEST RESULTS")
print("="*60)
print(f"Test Accuracy:  {test_acc:.2f}%")
print(f"Precision:      {precision*100:.2f}%")
print(f"Recall:         {recall*100:.2f}%")
print(f"F1 Score:       {f1*100:.2f}%")
print(f"AUC-ROC:        {auc_score:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TP(Female)={TP}  FN={FN}")
print(f"  FP={FP}          TN(Male)={TN}")
print("="*60)

# Save metrics
metrics = {
    "test_accuracy":      round(test_acc, 2),
    "precision":          round(precision*100, 2),
    "recall":             round(recall*100, 2),
    "f1_score":           round(f1*100, 2),
    "auc_roc":            round(auc_score, 4),
    "best_val_acc":       round(best_val_acc, 2),
    "confusion_matrix":   cm.tolist(),
    "total_params":       total_params,
    "trainable_params":   trainable_params,
    "classes":            train_dataset.classes
}

with open("gender_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nMetrics saved to gender_metrics.json")

# Plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SafeWatch — Gender Classifier Training Results", fontsize=16, fontweight='bold')

axes[0,0].plot(history["train_acc"], 'b-o', label="Train", linewidth=2)
axes[0,0].plot(history["val_acc"],   'r-o', label="Val",   linewidth=2)
axes[0,0].set_title("Model Accuracy")
axes[0,0].set_xlabel("Epoch")
axes[0,0].set_ylabel("Accuracy (%)")
axes[0,0].legend(); axes[0,0].grid(True)

axes[0,1].plot(history["train_loss"], 'b-o', label="Train", linewidth=2)
axes[0,1].plot(history["val_loss"],   'r-o', label="Val",   linewidth=2)
axes[0,1].set_title("Model Loss")
axes[0,1].set_xlabel("Epoch")
axes[0,1].set_ylabel("Loss")
axes[0,1].legend(); axes[0,1].grid(True)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1,0],
            xticklabels=["Female","Male"], yticklabels=["Female","Male"])
axes[1,0].set_title("Confusion Matrix")
axes[1,0].set_ylabel("Actual")
axes[1,0].set_xlabel("Predicted")

fpr, tpr, _ = roc_curve(all_labels, all_probs)
axes[1,1].plot(fpr, tpr, 'b-', linewidth=2, label=f"AUC = {auc_score:.3f}")
axes[1,1].plot([0,1],[0,1],'r--')
axes[1,1].set_title("ROC Curve")
axes[1,1].set_xlabel("False Positive Rate")
axes[1,1].set_ylabel("True Positive Rate")
axes[1,1].legend(); axes[1,1].grid(True)

plt.tight_layout()
plt.savefig("gender_training_results.png", dpi=150, bbox_inches='tight')
print("Plots saved to gender_training_results.png")
print("\nDONE! Gender model ready.")