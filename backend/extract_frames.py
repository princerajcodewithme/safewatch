"""
Video se frames extract karta hai
Violence → danger folder
NonViolence → safe folder
"""
import cv2
import os

# ── Paths ──────────────────────────────────────────
VIDEO_BASE  = r"C:\Users\PRINCE RAJ\Downloads\archive\violencereal"
OUTPUT_BASE = r"C:\Users\PRINCE RAJ\OneDrive\Desktop\safewatch\backend\dataset"

VIOLENCE_DIR    = os.path.join(VIDEO_BASE, "Violence")
NONVIOLENCE_DIR = os.path.join(VIDEO_BASE, "NonViolence")

FRAME_INTERVAL = 10   # har 10th frame lena
MAX_FRAMES_PER_VIDEO = 30  # max 30 frames per video

# ── Create folders ─────────────────────────────────
splits = {
    "train": 0.70,
    "val":   0.15,
    "test":  0.15
}

for split in splits:
    os.makedirs(f"{OUTPUT_BASE}/{split}/safe",   exist_ok=True)
    os.makedirs(f"{OUTPUT_BASE}/{split}/danger", exist_ok=True)

print("Folders created!")

def extract_frames(video_dir, class_name, label):
    videos = [f for f in os.listdir(video_dir)
              if f.endswith(('.mp4','.avi','.mov','.mkv'))]
    total  = len(videos)
    print(f"\nProcessing {total} {class_name} videos...")

    # Split videos into train/val/test
    train_end = int(total * 0.70)
    val_end   = int(total * 0.85)

    split_map = {}
    for i, v in enumerate(videos):
        if i < train_end:
            split_map[v] = "train"
        elif i < val_end:
            split_map[v] = "val"
        else:
            split_map[v] = "test"

    frame_counts = {"train": 0, "val": 0, "test": 0}

    for video_file in videos:
        split    = split_map[video_file]
        out_dir  = f"{OUTPUT_BASE}/{split}/{label}"
        video_path = os.path.join(video_dir, video_file)

        cap = cv2.VideoCapture(video_path)
        frame_num   = 0
        saved       = 0
        video_name  = os.path.splitext(video_file)[0]

        while saved < MAX_FRAMES_PER_VIDEO:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_num % FRAME_INTERVAL == 0:
                fname = f"{video_name}_f{frame_num:04d}.jpg"
                cv2.imwrite(os.path.join(out_dir, fname), frame)
                saved += 1
            frame_num += 1

        cap.release()
        frame_counts[split] += saved

    print(f"  Train: {frame_counts['train']} frames")
    print(f"  Val:   {frame_counts['val']} frames")
    print(f"  Test:  {frame_counts['test']} frames")
    return sum(frame_counts.values())

# Extract
total_danger = extract_frames(VIOLENCE_DIR,    "Violence",    "danger")
total_safe   = extract_frames(NONVIOLENCE_DIR, "NonViolence", "safe")

print(f"\nDONE!")
print(f"Total danger frames: {total_danger}")
print(f"Total safe frames:   {total_safe}")
print(f"Total dataset size:  {total_danger + total_safe}")
print(f"\nDataset ready at: {OUTPUT_BASE}")

# Show counts
print("\nFinal Dataset Structure:")
for split in ["train", "val", "test"]:
    for label in ["safe", "danger"]:
        path  = f"{OUTPUT_BASE}/{split}/{label}"
        count = len(os.listdir(path))
        print(f"  {split}/{label}: {count} images")