import os
import numpy as np
import librosa
import tensorflow as tf

# Cách import CHUẨN cho TensorFlow 2.21.0
import keras
from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Reshape, LSTM, Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.utils import Sequence

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

print("🚀 KHỞI ĐỘNG HỆ THỐNG HUẤN LUYỆN SIÊU CẤP (~90.000 FILE)...")

# 1. Cài đặt đường dẫn dữ liệu
REAL_DIR = 'dataset/real'
FAKE_DIR = 'dataset/fake'

real_paths = []
fake_paths = []

print("📂 Đang quét thư mục lấy danh sách file...")

# Thu thập file THẬT
for file_name in os.listdir(REAL_DIR):
    if file_name.endswith(('.wav', '.mp3', '.flac')): 
        real_paths.append(os.path.join(REAL_DIR, file_name))

# Thu thập file GIẢ
for file_name in os.listdir(FAKE_DIR):
    if file_name.endswith(('.wav', '.mp3', '.flac')): 
        fake_paths.append(os.path.join(FAKE_DIR, file_name))

print(f"📊 Thu thập thô: {len(real_paths)} file THẬT và {len(fake_paths)} file GIẢ.")

# ==========================================
# 🌟 CHIẾN THUẬT CÂN BẰNG DỮ LIỆU (1:1) 🌟
# ==========================================
print("⚖️ Đang tiến hành cân bằng dữ liệu (Cắt ngọn)...")
# Xào ngẫu nhiên cả 2 tập trước khi cắt
real_paths = shuffle(real_paths, random_state=42)
fake_paths = shuffle(fake_paths, random_state=42)

# Tìm số lượng của bên ít hơn
min_len = min(len(real_paths), len(fake_paths))

# Cắt ngọn cả 2 bên cho bằng đúng min_len
real_paths = real_paths[:min_len]
fake_paths = fake_paths[:min_len]

# Gộp lại thành danh sách chung và tạo nhãn (1: THẬT, 0: GIẢ)
file_paths = real_paths + fake_paths
labels = [1]*len(real_paths) + [0]*len(fake_paths)

# Xào bài lần cuối
file_paths, labels = shuffle(file_paths, labels, random_state=42)

print(f"✅ Đã cân bằng xong! Tổng đưa vào huấn luyện: {labels.count(1)} THẬT và {labels.count(0)} GIẢ!")

# Cắt 20% danh sách ra làm đề thi thử
train_paths, val_paths, train_labels, val_labels = train_test_split(
    file_paths, labels, test_size=0.2, random_state=42
)
print(f"📚 Học trên {len(train_paths)} file và thi thử trên {len(val_paths)} file.")

# ==========================================
# 2. HÀM TIỀN XỬ LÝ ÂM THANH (CÓ CHUẨN HÓA ÂM LƯỢNG)
# ==========================================
# ==========================================
# 2. HÀM TIỀN XỬ LÝ ÂM THANH (ĐÃ NÂNG CẤP MÀNG LỌC NOISE INJECTION)
# ==========================================
def preprocess_audio(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        if len(y) == 0: return np.zeros((128, 126, 1))
        
        # 🌟 1. Cân bằng âm lượng
        y = librosa.util.normalize(y)
        
        # 🌟 2. Cắt sạch khoảng lặng 2 đầu
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        
        # 🌟 3. VŨ KHÍ TỐI THƯỢNG: Tiêm nhiễu trắng (White Noise) với tỷ lệ 30%
        # Chỉ 30% số file bị làm ồn để AI vừa học giọng sạch, vừa học giọng nhiễu
        if np.random.rand() < 0.3:
            # Tạo ra âm thanh xì xì ngẫu nhiên
            noise = np.random.randn(len(y_trimmed))
            # Trộn vào giọng nói với mức độ cực nhỏ (0.005)
            y_trimmed = y_trimmed + 0.005 * noise
            
        # 4. Chuẩn hóa độ dài 4 giây
        target_length = 64000
        if len(y_trimmed) > target_length:
            y_trimmed = y_trimmed[:target_length]
        else:
            y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))

        # 5. Xuất ảnh phổ Mel
        mel_spec = librosa.feature.melspectrogram(y=y_trimmed, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db.reshape(128, 126, 1)
        
    except Exception as e:
        print(f"Lỗi đọc file {file_path}: {e}")
        return np.zeros((128, 126, 1))
# ==========================================
# 3. MÁY BƠM DỮ LIỆU
# ==========================================
class AudioDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, file_paths, labels, batch_size=32):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_paths = self.file_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_labels = self.labels[idx * self.batch_size:(idx + 1) * self.batch_size]

        X = np.zeros((len(batch_paths), 128, 126, 1))
        for i, path in enumerate(batch_paths):
            X[i] = preprocess_audio(path)
            
        return X, np.array(batch_labels)

train_generator = AudioDataGenerator(train_paths, train_labels, batch_size=32)
val_generator = AudioDataGenerator(val_paths, val_labels, batch_size=32)

# ==========================================
# 4. LẮP RÁP SIÊU XE CRNN
# ==========================================
print("🛠️ Đang lắp ráp siêu xe CRNN...")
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

model.compile(optimizer=Adam(learning_rate=0.0005), loss='binary_crossentropy', metrics=['accuracy'])

# ==========================================
# 5. MỜI TRỌNG TÀI VÀ LƯU TRỮ
# ==========================================
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

# LƯU Ý: Đổi tên file model để không ghi đè mất model 60k cũ
checkpoint = ModelCheckpoint('CRNN_90k_English_Vip.keras', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)

# ==========================================
# 6. BẮT ĐẦU ĐUA 
# ==========================================
print("\n🔥 ĐỘNG CƠ ĐÃ MỞ! BẮT ĐẦU HUẤN LUYỆN...\n")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30, 
    callbacks=[early_stop, checkpoint]
)

print("🎉 XUẤT SẮC! Đã hoàn thành huấn luyện và lưu mô hình siêu cấp CRNN_90k_English_Vip.keras!")