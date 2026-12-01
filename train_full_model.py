import os
import numpy as np
import librosa
import tensorflow as tf

import keras
from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Reshape, LSTM, Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint, Callback

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

print("🚀 KHỞI ĐỘNG HỆ THỐNG HUẤN LUYỆN NÂNG CẤP (~90.000 FILE)...")

# ==========================================
# 1. CÀI ĐẶT ĐƯỜNG DẪN
# ==========================================
REAL_DIR   = 'dataset/real'
FAKE_DIR   = 'dataset/fake'
BATCH_SIZE = 32
EPOCHS     = 30

# ==========================================
# 2. QUÉT THƯ MỤC & THỐNG KÊ GỐC
# ==========================================
print("\n📂 Đang quét thư mục lấy danh sách file...")

real_paths = [
    os.path.join(REAL_DIR, f)
    for f in os.listdir(REAL_DIR)
    if f.endswith(('.wav', '.mp3', '.flac'))
]
fake_paths = [
    os.path.join(FAKE_DIR, f)
    for f in os.listdir(FAKE_DIR)
    if f.endswith(('.wav', '.mp3', '.flac'))
]

n_real_raw = len(real_paths)
n_fake_raw = len(fake_paths)
print(f"\n📊 THỐNG KÊ DATASET GỐC")
print(f"   File THẬT  : {n_real_raw:,}")
print(f"   File GIẢ   : {n_fake_raw:,}")
print(f"   Tổng gốc   : {n_real_raw + n_fake_raw:,}")

# ==========================================
# FIX #1: GIỮ TOÀN BỘ DỮ LIỆU — DÙNG class_weight THAY VÌ CẮT NGỌN
# Lý do: Cắt ngọn bỏ mất 8,147 file thật quý giá.
#         class_weight giải quyết mất cân bằng mà không lãng phí data.
# ==========================================
print("\n⚖️  Giữ nguyên toàn bộ dữ liệu, sẽ cân bằng bằng class_weight khi train...")

real_paths = shuffle(real_paths, random_state=42)
fake_paths = shuffle(fake_paths, random_state=42)

file_paths = real_paths + fake_paths
labels     = [1] * n_real_raw + [0] * n_fake_raw
file_paths, labels = shuffle(file_paths, labels, random_state=42)

print(f"✅ Tổng file giữ lại: {len(file_paths):,} ({n_real_raw:,} THẬT + {n_fake_raw:,} GIẢ)")

# ==========================================
# FIX #2: TÁCH 3 TẬP TRAIN / VAL / TEST
# Lý do: Không có test set riêng → val set bị "nhìn" suốt training
#         → accuracy báo cáo cao hơn thực tế khi deploy.
# Tỉ lệ: 70% train | 15% val | 15% test
# ==========================================
print("\n✂️  Đang tách 3 tập Train / Val / Test (70% / 15% / 15%)...")

train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    file_paths, labels, test_size=0.30, random_state=42, stratify=labels
)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
)

print(f"   Train  (70%) : {len(train_paths):,} file")
print(f"   Val    (15%) : {len(val_paths):,} file")
print(f"   Test   (15%) : {len(test_paths):,} file  ← chỉ dùng 1 lần sau cùng!")

# Tính class_weight dựa trên phân bố thực trong train set
n_train_real = sum(train_labels)
n_train_fake = len(train_labels) - n_train_real
# class 1 (THẬT) ít hơn → weight lớn hơn để bù
class_weight = {
    1: n_train_fake / n_train_real,   # ~0.826 nếu real > fake
    0: 1.0
}
print(f"\n   class_weight: THẬT={class_weight[1]:.3f}, GIẢ={class_weight[0]:.3f}")

# ==========================================
# FIX #3: TIỀN XỬ LÝ ÂM THANH — TÁCH AUGMENT KHỎI VAL/TEST
# Lý do: Noise injection ngẫu nhiên trên val set khiến val_accuracy
#         dao động mỗi epoch → EarlyStopping và ModelCheckpoint lưu sai model.
# ==========================================
def preprocess_audio(file_path, training=False):
    """
    training=True  → áp dụng augmentation (chỉ dùng cho train set)
    training=False → ảnh phổ sạch, cố định (dùng cho val, test, inference)
    """
    try:
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        if len(y) == 0:
            return np.zeros((128, 126, 1))

        # 1. Cân bằng âm lượng
        y = librosa.util.normalize(y)

        # 2. Cắt khoảng lặng 2 đầu
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)

        # 3. AUGMENTATION — chỉ khi training=True
        if training:
            # White noise (30%)
            if np.random.rand() < 0.30:
                noise = np.random.randn(len(y_trimmed))
                y_trimmed = y_trimmed + 0.005 * noise

            # Time stretch (20%) — giả lập tốc độ nói khác nhau
            if np.random.rand() < 0.20:
                rate = np.random.uniform(0.90, 1.10)
                y_trimmed = librosa.effects.time_stretch(y_trimmed, rate=rate)

            # Pitch shift (20%) — giả lập cao độ giọng khác nhau
            if np.random.rand() < 0.20:
                n_steps = np.random.randint(-2, 3)          # ±2 semitone
                y_trimmed = librosa.effects.pitch_shift(y_trimmed, sr=sr, n_steps=n_steps)

        # 4. Chuẩn hoá độ dài cố định 4 giây
        target_length = 64000   # 4s × 16000 Hz
        if len(y_trimmed) > target_length:
            y_trimmed = y_trimmed[:target_length]
        else:
            y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))

        # 5. Mel spectrogram — FIX: đặt cứng hop_length để shape luôn (128, 126)
        mel_spec = librosa.feature.melspectrogram(
            y=y_trimmed, sr=sr, n_mels=128, hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Kiểm tra shape sau khi tính để phát hiện bất thường sớm
        assert mel_spec_db.shape == (128, 126), \
            f"Shape lạ: {mel_spec_db.shape} — kiểm tra target_length và hop_length"

        return mel_spec_db.reshape(128, 126, 1)

    except Exception as e:
        print(f"⚠️  Lỗi đọc file {file_path}: {e}")
        return np.zeros((128, 126, 1))


# ==========================================
# FIX #4: DATA GENERATOR — THÊM SHUFFLE SAU MỖI EPOCH
# Lý do: Keras Sequence không tự shuffle → model có thể học thứ tự file.
# ==========================================
class AudioDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, file_paths, labels, batch_size=32, training=False):
        self.file_paths = list(file_paths)
        self.labels     = list(labels)
        self.batch_size = batch_size
        self.training   = training  # FIX: truyền vào preprocess_audio

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_paths  = self.file_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_labels = self.labels    [idx * self.batch_size:(idx + 1) * self.batch_size]

        X = np.zeros((len(batch_paths), 128, 126, 1))
        for i, path in enumerate(batch_paths):
            X[i] = preprocess_audio(path, training=self.training)

        return X, np.array(batch_labels)

    def on_epoch_end(self):
        """FIX: Shuffle sau mỗi epoch để tránh model học thứ tự file."""
        if self.training:
            indices = np.arange(len(self.file_paths))
            np.random.shuffle(indices)
            self.file_paths = [self.file_paths[i] for i in indices]
            self.labels     = [self.labels[i]     for i in indices]


train_generator = AudioDataGenerator(train_paths, train_labels, batch_size=BATCH_SIZE, training=True)
val_generator   = AudioDataGenerator(val_paths,   val_labels,   batch_size=BATCH_SIZE, training=False)
test_generator  = AudioDataGenerator(test_paths,  test_labels,  batch_size=BATCH_SIZE, training=False)

print(f"\n🔢 THÔNG TIN BATCH (batch_size={BATCH_SIZE})")
print(f"   Batch/epoch (train) : {len(train_generator):,}")
print(f"   Batch/epoch (val)   : {len(val_generator):,}")
print(f"   Batch/epoch (test)  : {len(test_generator):,}")

# ==========================================
# 5. XÂY DỰNG MODEL CRNN
# ==========================================
print("\n🛠️  Đang lắp ráp model CRNN...")

model = Sequential([
    Input(shape=(128, 126, 1)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Reshape((30, 1920)),
    BatchNormalization(),
    LSTM(64, return_sequences=False),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# ==========================================
# FIX #5: THÊM AUC METRIC — CHÍNH XÁC HƠN ACCURACY CHO BÀI TOÁN NÀY
# Lý do: Accuracy không phân biệt được false positive rate.
#         AUC-ROC là tiêu chuẩn trong anti-spoofing / deepfake detection.
# ==========================================
model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ]
)
model.summary()

# ==========================================
# FIX #6: MONITOR val_auc THAY VÌ val_accuracy
# ==========================================

# Callback tính F1 score cuối mỗi epoch (không có sẵn trong Keras)
class F1Callback(Callback):
    def __init__(self, generator, name='val'):
        self.generator = generator
        self.name = name

    def on_epoch_end(self, epoch, logs=None):
        y_true, y_pred = [], []
        for i in range(len(self.generator)):
            X_batch, y_batch = self.generator[i]
            pred = self.model.predict(X_batch, verbose=0).flatten()
            y_true.extend(y_batch)
            y_pred.extend(pred)

        y_pred_bin = (np.array(y_pred) >= 0.5).astype(int)
        f1  = f1_score(y_true, y_pred_bin, zero_division=0)
        auc = roc_auc_score(y_true, y_pred)
        print(f"   → {self.name}_f1={f1:.4f}  {self.name}_auc_full={auc:.4f}")
        if logs is not None:
            logs[f'{self.name}_f1'] = f1


early_stop = EarlyStopping(
    monitor='val_auc',
    patience=5,
    restore_best_weights=True,
    mode='max',
    verbose=1
)

checkpoint = ModelCheckpoint(
    'CRNN_90k_English_Vip.keras',
    monitor='val_auc',
    save_best_only=True,
    mode='max',
    verbose=1
)

f1_cb = F1Callback(val_generator, name='val')

# ==========================================
# 7. BẮT ĐẦU TRAINING
# ==========================================
print("\n🔥 BẮT ĐẦU HUẤN LUYỆN...\n")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weight,       # FIX #1: cân bằng không cắt ngọn
    callbacks=[early_stop, checkpoint, f1_cb],
   
)

# ==========================================
# 8. ĐÁNH GIÁ TRÊN TEST SET — CHỈ CHẠY 1 LẦN DUY NHẤT
# ==========================================
print("\n" + "=" * 50)
print("📋 ĐÁNH GIÁ CUỐI CÙNG TRÊN TEST SET (CHƯA TỪNG THẤY)")
print("=" * 50)

# Load lại model tốt nhất
best_model = tf.keras.models.load_model('CRNN_90k_English_Vip.keras')

y_true_test, y_pred_test = [], []
for i in range(len(test_generator)):
    X_batch, y_batch = test_generator[i]
    pred = best_model.predict(X_batch, verbose=0).flatten()
    y_true_test.extend(y_batch)
    y_pred_test.extend(pred)

y_pred_bin = (np.array(y_pred_test) >= 0.5).astype(int)

test_acc       = np.mean(np.array(y_true_test) == y_pred_bin)
test_auc       = roc_auc_score(y_true_test, y_pred_test)
test_f1        = f1_score(y_true_test, y_pred_bin, zero_division=0)

# EER (Equal Error Rate) — tiêu chuẩn anti-spoofing
from sklearn.metrics import roc_curve
fpr, tpr, thresholds = roc_curve(y_true_test, y_pred_test)
fnr = 1 - tpr
eer_idx = np.nanargmin(np.abs(fnr - fpr))
eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

print(f"   Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
print(f"   AUC-ROC  : {test_auc:.4f}")
print(f"   F1 Score : {test_f1:.4f}")
print(f"   EER      : {eer:.4f}  ({eer*100:.2f}%)  ← càng thấp càng tốt")
print("=" * 50)
print("🎉 HOÀN THÀNH! Model đã lưu tại CRNN_90k_English_Vip.keras")