import librosa
import numpy as np
import os
from keras.models import load_model

print("Đang tải mô hình siêu cấp...")
model = load_model('CRNN_40k_Vip_Model.keras')

def preprocess_audio_debug(file_path):
    # 1. Tải file âm thanh
    y, sr = librosa.load(file_path, sr=16000, mono=True)
    print(f"   🔍 GỐC: File có {len(y)} điểm âm thanh, Âm lượng Max: {np.max(np.abs(y)):.4f}")
    
    # 2. Cắt khoảng lặng
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    print(f"   ✂️ SAU KHI CẮT: Còn lại {len(y_trimmed)} điểm âm thanh")
    
    # 3. Ép khung 4 giây
    target_length = 64000
    if len(y_trimmed) > target_length:
        y_trimmed = y_trimmed[:target_length]
    else:
        y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))

    # 4. Chuyển thành ảnh phổ
    mel_spec = librosa.feature.melspectrogram(y=y_trimmed, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    print(f"   📊 ẢNH PHỔ: Giá trị Max: {np.max(mel_spec_db):.2f}, Min: {np.min(mel_spec_db):.2f}")
    
    return mel_spec_db.reshape(1, 128, 126, 1)

real_files = os.listdir('dataset/real')
fake_files = os.listdir('dataset/fake')

file_that = f"dataset/real/{real_files[0]}"
file_gia = f"dataset/fake/{fake_files[0]}"

print(f"\n🎧 ĐANG KHÁM FILE THẬT: {file_that}")
data_that = preprocess_audio_debug(file_that)
diem_that = model.predict(data_that, verbose=0)
print(f"👉 KẾT QUẢ GỐC TỪ AI: {diem_that}")

print(f"\n🎧 ĐANG KHÁM FILE GIẢ: {file_gia}")
data_gia = preprocess_audio_debug(file_gia)
diem_gia = model.predict(data_gia, verbose=0)
print(f"👉 KẾT QUẢ GỐC TỪ AI: {diem_gia}")