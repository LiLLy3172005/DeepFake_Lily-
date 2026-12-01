import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, classification_report

print("📊 ĐANG KHỞI ĐỘNG CÔNG CỤ ĐÁNH GIÁ MÔ HÌNH...")

# 1. TÁI TẠO LẠI TẬP DỮ LIỆU THI THỬ (VALIDATION SET)
# (Phải dùng đúng random_state=42 để cắt ra giống hệt lúc Train)
REAL_DIR = 'dataset/real'
FAKE_DIR = 'dataset/fake'
real_paths, fake_paths = [], []

for file_name in os.listdir(REAL_DIR):
    if file_name.endswith(('.wav', '.mp3', '.flac')): real_paths.append(os.path.join(REAL_DIR, file_name))
for file_name in os.listdir(FAKE_DIR):
    if file_name.endswith(('.wav', '.mp3', '.flac')): fake_paths.append(os.path.join(FAKE_DIR, file_name))

# Cân bằng & Trộn (giống như trong code training)
real_paths = shuffle(real_paths, random_state=42)
fake_paths = shuffle(fake_paths, random_state=42)
min_len = min(len(real_paths), len(fake_paths))
real_paths = real_paths[:min_len]
fake_paths = fake_paths[:min_len]

file_paths = real_paths + fake_paths
labels = [1]*len(real_paths) + [0]*len(fake_paths)
file_paths, labels = shuffle(file_paths, labels, random_state=42)

# ==========================================
# QUAN TRỌNG: TÁCH 3 TẬP GIỐNG HỆT LÚC TRAIN
# Tỉ lệ: 70% train | 15% val | 15% test
# ==========================================
print("\n✂️ Đang tách tập validation (15%) từ dữ liệu gốc...")

# Lấy 30% cho temp (sẽ chia đôi thành val 15% và test 15%)
_, temp_paths, _, temp_labels = train_test_split(
    file_paths, labels, test_size=0.30, random_state=42, stratify=labels
)

# Chia đôi temp thành val (15%) và test (15%)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
)

print(f"✅ Đã tải xong danh sách {len(val_paths):,} file validation (15%)")
print(f"   Trong đó: REAL={sum(val_labels):,} | FAKE={len(val_labels)-sum(val_labels):,}")
print(f"   (Test set có {len(test_paths):,} file - không dùng để vẽ confusion matrix)")

# ==========================================
# TÙY CHỌN: LẤY MẪU NGẪU NHIÊN 15% TỪ VALIDATION
# (Nếu muốn giảm số lượng để vẽ nhanh hơn)
# ==========================================
USE_SAMPLE = False  # Đổi thành True nếu muốn lấy mẫu
SAMPLE_RATIO = 0.15  # Lấy 15% từ validation set

if USE_SAMPLE:
    from sklearn.utils import resample
    n_samples = int(len(val_paths) * SAMPLE_RATIO)
    val_paths_sample, val_labels_sample = resample(
        val_paths, val_labels, 
        n_samples=n_samples, 
        random_state=42, 
        stratify=val_labels
    )
    val_paths = val_paths_sample
    val_labels = val_labels_sample
    print(f"📊 Đã lấy mẫu {len(val_paths):,} file ({SAMPLE_RATIO*100}% từ validation set)")

# 2. HÀM TIỀN XỬ LÝ ÂM THANH
def preprocess_audio(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        if len(y) == 0: return np.zeros((128, 126, 1))
        y = librosa.util.normalize(y)
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        
        target_length = 64000
        if len(y_trimmed) > target_length: y_trimmed = y_trimmed[:target_length]
        else: y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))

        mel_spec = librosa.feature.melspectrogram(y=y_trimmed, sr=sr, n_mels=128, hop_length=512)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.reshape(128, 126, 1)
    except Exception:
        return np.zeros((128, 126, 1))

# 3. MÁY BƠM DỮ LIỆU ĐỂ PREDICT
class AudioDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, file_paths, labels, batch_size=32):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_paths = self.file_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        X = np.zeros((len(batch_paths), 128, 126, 1))
        for i, path in enumerate(batch_paths): 
            X[i] = preprocess_audio(path)
        return X

# Khởi tạo máy bơm
val_generator = AudioDataGenerator(val_paths, val_labels, batch_size=32)

# 4. LOAD MODEL ĐỈNH CAO VÀ DỰ ĐOÁN
print(f"\n🧠 Đang tải mô hình CRNN_90k_English_Vip.keras...")
model = load_model('CRNN_90k_English_Vip.keras')

print(f"⏳ Đang cho AI nghe và chấm điểm {len(val_paths):,} file validation...")
y_pred_probs = model.predict(val_generator, verbose=1)

# Ép xác suất về 0 (Fake) hoặc 1 (Real) với mốc 0.5
y_pred = (y_pred_probs > 0.5).astype(int).flatten()

# 5. TÍNH TOÁN VÀ VẼ BẢNG CONFUSION MATRIX
cm = confusion_matrix(val_labels, y_pred)

# Tính các chỉ số
tn, fp, fn, tp = cm.ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Giả (Fake)', 'Thật (Real)'], 
            yticklabels=['Giả (Fake)', 'Thật (Real)'],
            annot_kws={"size": 14})

plt.title(f'Ma Trận Nhầm Lẫn (Confusion Matrix) - Validation Set\n'
          f'(n={len(val_paths):,} files - 15% của dataset)', 
          fontsize=14, fontweight='bold')
plt.ylabel('Nhãn Thực Tế (Ground Truth)', fontsize=12)
plt.xlabel('AI Dự Đoán (Predicted Label)', fontsize=12)

# Thêm text box hiển thị metrics
metrics_text = f'Accuracy: {accuracy:.4f}\nPrecision: {precision:.4f}\nRecall: {recall:.4f}\nF1-Score: {f1:.4f}'
plt.text(1.15, 0.5, metrics_text, transform=plt.gca().transAxes, 
         fontsize=11, verticalalignment='center',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()

# Lưu ảnh ra máy
plt.savefig('Confusion_Matrix_Validation_15percent.png', dpi=150, bbox_inches='tight')
print(f"\n🎉 Đã lưu thành công biểu đồ vào file 'Confusion_Matrix_Validation_15percent.png'!")

# In thêm bảng báo cáo tóm tắt
print("\n📋 BẢNG BÁO CÁO CHI TIẾT (CLASSIFICATION REPORT):")
print("=" * 60)
print(classification_report(val_labels, y_pred, target_names=['Giả (Fake - 0)', 'Thật (Real - 1)']))

print("\n📊 THỐNG KÊ CHI TIẾT:")
print("=" * 60)
print(f"   Tổng số file validation: {len(val_paths):,}")
print(f"   - File THẬT (Real)  : {sum(val_labels):,}")
print(f"   - File GIẢ (Fake)   : {len(val_labels)-sum(val_labels):,}")
print(f"\n   ✅ Đúng THẬT (TP)    : {tp:,}")
print(f"   ❌ Sai THẬT (FN)    : {fn:,}")
print(f"   ✅ Đúng GIẢ (TN)    : {tn:,}")
print(f"   ❌ Sai GIẢ (FP)     : {fp:,}")
print(f"\n   📈 Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   📈 Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"   📈 Recall   : {recall:.4f} ({recall*100:.2f}%)")
print(f"   📈 F1-Score : {f1:.4f} ({f1*100:.2f}%)")
print("=" * 60)

plt.show()