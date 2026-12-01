import gradio as gr
import numpy as np
import librosa
import tensorflow as tf

print("⏳ Đang gọi mô hình siêu cấp thức giấc...")
# 1. Tải mô hình đã được huấn luyện xong
try:
    model = tf.keras.models.load_model('CRNN_90k_English_Vip.keras')
    print("✅ Tải mô hình thành công! Sẵn sàng nhận diện.")
except Exception as e:
    print(f"❌ Lỗi: Không tìm thấy file model. Chi tiết: {e}")

# ==========================================
# 2. HÀM TIỀN XỬ LÝ ÂM THANH (PHIÊN BẢN ÉP KHÔ DỮ LIỆU TỐI THƯỢNG)
# ==========================================
def preprocess_audio_robust(file_path):
    try:
        # Tải file
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        
        # Kiểm tra lỗi mic rỗng
        if len(y) == 0 or np.max(np.abs(y)) == 0:
            print("⚠️ File âm thanh rỗng!")
            return np.zeros((1, 128, 126, 1))

        # 🌟 BƯỚC 1: Kéo âm lượng lên mức chuẩn để mic nhỏ cũng nghe rõ
        y = librosa.util.normalize(y)

        # 🌟 BƯỚC 2: "MÁY ÉP" - CHỈ GIỮ LẠI TIẾNG NGƯỜI, VỨT BỎ MỌI KHOẢNG LẶNG
        # top_db=30: Chỉ lấy những âm thanh rõ ràng, gạt bỏ tiếng thở, tiếng rè, quạt máy
        intervals = librosa.effects.split(y, top_db=30)
        
        # Nối tất cả các đoạn "có tiếng" lại với nhau thành 1 dải âm thanh liên tục
        if len(intervals) > 0:
            y_speech = np.concatenate([y[start:end] for start, end in intervals])
        else:
            y_speech = y # Nếu lỗi không tìm thấy, giữ nguyên

        # Đề phòng trường hợp cắt gắt quá file chỉ còn dưới 0.5 giây (8000 sample)
        if len(y_speech) < 8000:
            y_speech, _ = librosa.effects.trim(y, top_db=40) # Cắt nhẹ lại
            
        # 🌟 BƯỚC 3: Ép về chuẩn 4 giây (64000 samples) để đút vào AI
        target_length = 64000
        if len(y_speech) > target_length:
            y_speech = y_speech[:target_length]
        else:
            y_speech = np.pad(y_speech, (0, target_length - len(y_speech)))

        # 🌟 BƯỚC 4: Xuất ảnh phổ Mel-Spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y_speech, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db.reshape(1, 128, 126, 1) 
        
    except Exception as e:
        print(f"❌ Lỗi tiền xử lý {file_path}: {e}")
        return np.zeros((1, 128, 126, 1))

# ==========================================
# 3. HÀM CHẨN ĐOÁN
# ==========================================
def predict_audio(audio_path, source_type):
    if audio_path is None:
        return "⚠️ Vui lòng tải lên hoặc ghi âm một đoạn âm thanh!"
        
    try:
        # Tiền xử lý (Dùng chung 1 hàm siêu lọc cho cả Upload và Mic)
        processed_data = preprocess_audio_robust(audio_path)
        
        if source_type == "upload":
            print("\n[X-QUANG] Đang phân tích file UPLOAD...")
        else:
            print("\n[X-QUANG] Đang phân tích file GHI ÂM TỪ MIC...")
            
        prediction = model.predict(processed_data)[0][0]
        
        print(f"Điểm AI chấm là: {prediction:.4f}")
        
        # Phân tích kết quả
        if prediction >= 0.5:
            confidence = prediction * 100
            return f"✅ AN TOÀN: GIỌNG NGƯỜI THẬT!\nĐộ chắc chắn: {confidence:.2f}%"
        else:
            confidence = (1 - prediction) * 100
            return f"🚨 CẢNH BÁO: GIỌNG GIẢ (DEEPFAKE)!\nĐộ chắc chắn: {confidence:.2f}%"
            
    except Exception as e:
        return f"❌ Có lỗi xảy ra trong quá trình nhận diện: {str(e)}"

# Hàm bọc để Gradio dễ gọi
def predict_upload_wrapper(audio_path):
    return predict_audio(audio_path, source_type="upload")

def predict_mic_wrapper(audio_path):
    return predict_audio(audio_path, source_type="mic")

# ==========================================
# 4. GIAO DIỆN WEB HIỆN ĐẠI
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as interface:
    gr.Markdown("<h1 style='text-align: center;'>🕵️‍♂️ HỆ THỐNG PHÁT HIỆN DEEPFAKE AUDIO</h1>")
    gr.Markdown("<p style='text-align: center;'>Đồ án: Nhận diện giọng nói giả mạo bằng trí tuệ nhân tạo (Mô hình CRNN).</p>")
    
    with gr.Tabs():
        # --- TAB 1: FILE TẢI LÊN ---
        with gr.TabItem("📂 Tải file âm thanh"):
            with gr.Row():
                with gr.Column():
                    upload_input = gr.Audio(sources=["upload"], type="filepath", label="Tải lên file .wav hoặc .mp3")
                    upload_btn = gr.Button("🔍 Bắt đầu Phân tích", variant="primary")
                with gr.Column():
                    upload_output = gr.Textbox(label="Kết quả Chẩn đoán", lines=4)
            
            upload_btn.click(fn=predict_upload_wrapper, inputs=upload_input, outputs=upload_output)
            
        # --- TAB 2: GHI ÂM TỪ MIC ---
        with gr.TabItem("🎤 Ghi âm trực tiếp"):
            gr.Markdown("*(Hệ thống đã bật chế độ tự động lọc tiếng ồn và cắt bỏ khoảng lặng. Hãy nói tự nhiên!)*")
            with gr.Row():
                with gr.Column():
                    mic_input = gr.Audio(sources=["microphone"], type="filepath", label="Nhấn vào Micro để nói")
                    mic_btn = gr.Button("🔍 Phân tích Giọng nói", variant="primary")
                with gr.Column():
                    mic_output = gr.Textbox(label="Kết quả Chẩn đoán", lines=4)
            
            mic_btn.click(fn=predict_mic_wrapper, inputs=mic_input, outputs=mic_output)

# ==========================================
# 5. KHỞI ĐỘNG HỆ THỐNG
# ==========================================
if __name__ == "__main__":
    interface.launch(share=False)