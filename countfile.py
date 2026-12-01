import os
import math
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

REAL_DIR = 'dataset/real'
FAKE_DIR = 'dataset/fake'
BATCH_SIZE = 32

# --- Thu thập ---
real_paths = [f for f in os.listdir(REAL_DIR) if f.endswith(('.wav','.mp3','.flac'))]
fake_paths = [f for f in os.listdir(FAKE_DIR) if f.endswith(('.wav','.mp3','.flac'))]

print("=" * 45)
print("📊 THỐNG KÊ DATASET GỐC")
print(f"   File THẬT  : {len(real_paths):,}")
print(f"   File GIẢ   : {len(fake_paths):,}")
print(f"   Tổng gốc   : {len(real_paths) + len(fake_paths):,}")

# --- Cân bằng 1:1 ---
min_len = min(len(real_paths), len(fake_paths))
total_balanced = min_len * 2
file_paths = real_paths[:min_len] + fake_paths[:min_len]
labels = [1]*min_len + [0]*min_len
file_paths, labels = shuffle(file_paths, labels, random_state=42)

print("\n⚖️  SAU KHI CÂN BẰNG (1:1)")
print(f"   THẬT còn lại : {min_len:,}")
print(f"   GIẢ còn lại  : {min_len:,}")
print(f"   Tổng đưa vào : {total_balanced:,}")
if len(real_paths) != len(fake_paths):
    dropped = abs(len(real_paths) - len(fake_paths))
    print(f"   ⚠️  Đã bỏ đi  : {dropped:,} file (bên nhiều hơn)")

# --- Train/Val split ---
train_paths, val_paths, train_labels, val_labels = train_test_split(
    file_paths, labels, test_size=0.2, random_state=42
)

print("\n✂️  PHÂN CHIA TRAIN / VAL")
print(f"   Train (80%) : {len(train_paths):,} file")
print(f"   Val   (20%) : {len(val_paths):,} file")
print(f"   Test        : KHÔNG CÓ (code không tách test set)")

# --- Batch info ---
batch_train = math.ceil(len(train_paths) / BATCH_SIZE)
batch_val   = math.ceil(len(val_paths)   / BATCH_SIZE)
last_train  = len(train_paths) % BATCH_SIZE or BATCH_SIZE
last_val    = len(val_paths)   % BATCH_SIZE or BATCH_SIZE

print(f"\n🔢 THÔNG TIN BATCH (batch_size={BATCH_SIZE})")
print(f"   Batch/epoch (train) : {batch_train:,}")
print(f"   Batch/epoch (val)   : {batch_val:,}")
print(f"   Tổng batch/epoch    : {batch_train + batch_val:,}")
print(f"   Batch cuối (train)  : {last_train} file")
print(f"   Batch cuối (val)    : {last_val} file")
print("=" * 45)