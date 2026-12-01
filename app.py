import gradio as gr
import numpy as np
import librosa
import tensorflow as tf

print("⏳ Đang gọi mô hình siêu cấp thức giấc...")
# 1. Tải mô hình đã được huấn luyện xong (File này sẽ có sau khi chạy xong train_full_model.py)
model = tf.keras.models.load_model('CRNN_90k_English_Vip.keras')
print("✅ Tải mô hình thành công! Sẵn sàng nhận diện.")

# 2. Hàm tiền xử lý (Bắt buộc phải giống hệt lúc đi học)
# 2. Hàm tiền xử lý (PHIÊN BẢN CẮT KHOẢNG LẶNG - Bắt buộc giống lúc train)
# 2. Hàm tiền xử lý (PHIÊN BẢN AN TOÀN TUYỆT ĐỐI)
def preprocess_audio(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        
        # 1. Kiểm tra xem mic có thu được tiếng không
        if len(y) == 0 or np.max(np.abs(y)) == 0:
            print("⚠️ [BÁO ĐỘNG] File âm thanh rỗng hoặc Mic không hoạt động!")
            return np.zeros((1, 128, 126, 1))

        # 2. Lưỡi dao cắt nhẹ nhàng hơn (top_db=60 thay vì 25)
        y_trimmed, _ = librosa.effects.trim(y, top_db=60)
        
        # 3. Nếu lỡ tay cắt cụt hết, lấy lại file gốc!
        if len(y_trimmed) < 16000: # Nếu file ngắn hơn 1 giây sau khi cắt
            print("⚠️ [GHI CHÚ] File quá nhỏ, bỏ qua bước cắt khoảng lặng!")
            y_trimmed = y
            
        target_length = 64000
        if len(y_trimmed) > target_length:
            y_trimmed = y_trimmed[:target_length]
        else:
            y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))

        mel_spec = librosa.feature.melspectrogram(y=y_trimmed, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db.reshape(1, 128, 126, 1) 
        
    except Exception as e:
        print(f"Lỗi đọc file {file_path}: {e}")
        return np.zeros((1, 128, 126, 1))

# 3. Hàm Bác sĩ chẩn đoán bệnh
# 3. Hàm Bác sĩ chẩn đoán bệnh
# 3. Hàm Bác sĩ chẩn đoán bệnh (Đã sửa lại từ điển dịch thuật)
def predict_audio(audio_path):
    if audio_path is None:
        return "⚠️ Vui lòng tải lên hoặc ghi âm một đoạn âm thanh!"
        
    try:
        # Xử lý file
        processed_data = preprocess_audio(audio_path)
        
        # Cho AI phán đoán
        prediction = model.predict(processed_data)[0][0]
        
        # In X-Quang để theo dõi (Sửa lại ghi chú cho đúng)
        print(f"\n[X-QUANG] Điểm AI chấm là: {prediction}")
        print(f"💡 (Ghi chú đúng: Sát 0 là GIẢ (Fake), Sát 1 là THẬT (Real))")
        
        # 🔄 ĐÃ ĐẢO NGƯỢC LẠI: Lớn hơn 0.5 là THẬT (Real=1), Nhỏ hơn 0.5 là GIẢ (Fake=0)
        if prediction >= 0.5:
            confidence = prediction * 100
            result = f"✅ AN TOÀN: GIỌNG NGƯỜI THẬT!\nĐộ chắc chắn: {confidence:.2f}%"
        else:
            confidence = (1 - prediction) * 100
            result = f"🚨 CẢNH BÁO: GIỌNG GIẢ (DEEPFAKE)!\nĐộ chắc chắn: {confidence:.2f}%"
            
        return result
    except Exception as e:
        return f"❌ Có lỗi xảy ra khi đọc file: {str(e)}"

# 4. Vẽ Giao diện trang Web
interface = gr.Interface(
    fn=predict_audio,
    inputs=gr.Audio(type="filepath", label="Tải file .wav lên hoặc Ghi âm trực tiếp"),
    outputs=gr.Textbox(label="Kết quả phân tích từ AI", lines=3),
    title="🕵️‍♂️ HỆ THỐNG PHÁT HIỆN DEEPFAKE AUDIO",
    description="Đồ án: Nhận diện giọng nói giả mạo bằng trí tuệ nhân tạo (Mô hình CRNN).\n👉 Vui lòng tải lên một đoạn âm thanh để AI kiểm tra xem đây là giọng thật hay giọng ghép nhé!",
    theme="default"
)

# 5. Khởi động Web
if __name__ == "__main__":
    interface.launch(share=False)