"""
UTKFace dataset organize karta hai gender ke hisaab se
Filename format: age_gender_race_date.jpg.chip
gender: 0 = Male, 1 = Female
"""
import os
import shutil

# ── Paths ──────────────────────────────────────────
UTK_DIR     = r"C:\Users\PRINCE RAJ\Downloads\archive (1)\UTKFace"
OUTPUT_BASE = r"C:\Users\PRINCE RAJ\OneDrive\Desktop\safewatch\backend\gender_dataset"

# ── Create folders ─────────────────────────────────
for split in ["train", "val", "test"]:
    for label in ["male", "female"]:
        os.makedirs(f"{OUTPUT_BASE}/{split}/{label}", exist_ok=True)

print("Folders created!")

# ── Read all files ─────────────────────────────────
all_files = [f for f in os.listdir(UTK_DIR)
             if f.endswith('.chip') or f.endswith('.jpg')]

print(f"Total files found: {len(all_files)}")

male_files   = []
female_files = []
skipped      = 0

for fname in all_files:
    try:
        parts = fname.split('_')
        gender = int(parts[1])
        if gender == 0:
            male_files.append(fname)
        elif gender == 1:
            female_files.append(fname)
        else:
            skipped += 1
    except:
        skipped += 1

print(f"Male files:   {len(male_files)}")
print(f"Female files: {len(female_files)}")
print(f"Skipped:      {skipped}")

# ── Balance dataset ────────────────────────────────
min_count = min(len(male_files), len(female_files))
male_files   = male_files[:min_count]
female_files = female_files[:min_count]
print(f"\nBalanced to {min_count} each")

# ── Split 70/15/15 ─────────────────────────────────
def split_files(files):
    n = len(files)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    return files[:train_end], files[train_end:val_end], files[val_end:]

m_train, m_val, m_test = split_files(male_files)
f_train, f_val, f_test = split_files(female_files)

# ── Copy files ─────────────────────────────────────
def copy_files(file_list, label, split):
    out_dir = f"{OUTPUT_BASE}/{split}/{label}"
    for fname in file_list:
        src = os.path.join(UTK_DIR, fname)
        # rename .chip to .jpg if needed
        dst_name = fname.replace('.chip', '.jpg')
        dst = os.path.join(out_dir, dst_name)
        shutil.copy2(src, dst)
    return len(file_list)

print("\nCopying files...")
copy_files(m_train, "male",   "train")
copy_files(m_val,   "male",   "val")
copy_files(m_test,  "male",   "test")
copy_files(f_train, "female", "train")
copy_files(f_val,   "female", "val")
copy_files(f_test,  "female", "test")

print("\nFinal Dataset Structure:")
for split in ["train", "val", "test"]:
    for label in ["male", "female"]:
        path  = f"{OUTPUT_BASE}/{split}/{label}"
        count = len(os.listdir(path))
        print(f"  {split}/{label}: {count} images")

print("\nDone! Dataset ready.")