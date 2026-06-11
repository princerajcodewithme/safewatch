"""
Simple dataset creator — downloads and organizes images
for binary classification: SAFE vs DANGER
"""
import os
import urllib.request

# Create folder structure
os.makedirs("dataset/train/safe", exist_ok=True)
os.makedirs("dataset/train/danger", exist_ok=True)
os.makedirs("dataset/val/safe", exist_ok=True)
os.makedirs("dataset/val/danger", exist_ok=True)
os.makedirs("dataset/test/safe", exist_ok=True)
os.makedirs("dataset/test/danger", exist_ok=True)

print("Dataset folders created!")
print("Now add images manually:")
print("  dataset/train/safe/    → normal interactions (700 images)")
print("  dataset/train/danger/  → threatening scenes (700 images)")
print("  dataset/val/safe/      → validation safe (150 images)")
print("  dataset/val/danger/    → validation danger (150 images)")
print("  dataset/test/safe/     → test safe (150 images)")
print("  dataset/test/danger/   → test danger (150 images)")