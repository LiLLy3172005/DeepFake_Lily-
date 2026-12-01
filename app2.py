import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')

import gradio as gr
import numpy as np
import librosa
import tensorflow as tf

print("⏳ Đang tải mô hình...")
try:
    model = tf.keras.models.load_model('CRNN_90k_English_Vip.keras')
    print("✅ Tải mô hình thành công! Sẵn sàng nhận diện.")
except Exception as e:
    print(f"❌ Không tìm thấy file model. Chi tiết: {e}")
    model = None

# ══════════════════════════════════════════════════════════
# HÀM TIỀN XỬ LÝ — PHẢI GIỐNG Y HỆT HÀM TRONG FILE TRAIN
# (training=False vì đây là inference, không augment)
# ══════════════════════════════════════════════════════════
def preprocess_audio(file_path):
    """
    Bản sao chính xác của preprocess_audio(training=False) trong file train.
    KHÔNG được thêm/bớt bất kỳ bước nào so với lúc train.
    """
    try:
        # Bước 1: Load về 16kHz mono — GIỐNG TRAIN
        y, sr = librosa.load(file_path, sr=16000, mono=True)

        if len(y) == 0 or np.max(np.abs(y)) == 0:
            print("⚠️ File âm thanh rỗng hoặc không có tín hiệu!")
            return None

        # Bước 2: Cân bằng âm lượng — GIỐNG TRAIN
        y = librosa.util.normalize(y)

        # Bước 3: Cắt khoảng lặng 2 ĐẦU VÀ CUỐI — GIỐNG TRAIN
        # ⚠️ Dùng TRIM (cắt 2 đầu), KHÔNG dùng split+concatenate
        # top_db=25 — GIỐNG TRAIN (không đổi thành 30, 40...)
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)

        # Bước 4: Chuẩn hóa độ dài 4 giây — GIỐNG TRAIN
        target_length = 64000
        if len(y_trimmed) > target_length:
            # Lấy đoạn giữa (ổn định hơn lấy đầu cho mic)
            start = (len(y_trimmed) - target_length) // 2
            y_trimmed = y_trimmed[start:start + target_length]
        else:
            y_trimmed = np.pad(y_trimmed,
                               (0, target_length - len(y_trimmed)))

        # Bước 5: Mel spectrogram — GIỐNG TRAIN (hop_length=512 cố định)
        mel_spec = librosa.feature.melspectrogram(
            y=y_trimmed, sr=sr, n_mels=128, hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Kiểm tra shape
        if mel_spec_db.shape != (128, 126):
            print(f"⚠️ Shape bất thường: {mel_spec_db.shape}, expected (128, 126)")
            return None

        return mel_spec_db.reshape(1, 128, 126, 1)

    except Exception as e:
        print(f"❌ Lỗi tiền xử lý: {e}")
        return None


# ══════════════════════════════════════════════════════════
# HÀM DỰ ĐOÁN CHUNG CHO CẢ UPLOAD LẪN MIC
# ══════════════════════════════════════════════════════════
def predict_audio(audio_path, source_label="file"):
    if audio_path is None:
        return "⚠️ Vui lòng tải lên hoặc ghi âm một đoạn âm thanh!", None

    if model is None:
        return "❌ Model chưa được tải. Kiểm tra file CRNN_90k_English_Vip.keras", None

    print(f"\n[PHÂN TÍCH] Nguồn: {source_label} — {audio_path}")

    # Tiền xử lý (y hệt train)
    processed = preprocess_audio(audio_path)
    if processed is None:
        return "❌ Không đọc được âm thanh. Thử file khác!", None

    # Dự đoán
    raw_score = float(model.predict(processed, verbose=0)[0][0])
    print(f"Raw score: {raw_score:.6f}")

    # ── Calibrate ngưỡng ──────────────────────────────────
    # Nếu model bias về phía THẬT, hạ ngưỡng xuống.
    # Điều chỉnh THRESHOLD dựa trên kết quả thực tế:
    #   - Model hay đoán THẬT sai → giảm THRESHOLD (vd: 0.45, 0.40)
    #   - Model hay đoán GIẢ sai  → tăng THRESHOLD (vd: 0.55, 0.60)
    THRESHOLD = 0.45   # ← Chỉnh con số này nếu model lệch

    # Tính confidence rõ ràng hơn
    if raw_score >= THRESHOLD:
        label      = "THẬT"
        confidence = raw_score * 100
        icon       = "✅"
        color_tag  = "green"
        detail     = f"Điểm mô hình: {raw_score:.4f} (ngưỡng: {THRESHOLD})"
    else:
        label      = "GIẢ (DEEPFAKE)"
        confidence = (1 - raw_score) * 100
        icon       = "🚨"
        color_tag  = "red"
        detail     = f"Điểm mô hình: {raw_score:.4f} (ngưỡng: {THRESHOLD})"

    result = (
        f"{icon} KẾT QUẢ: GIỌNG {label}\n"
        f"Độ chắc chắn : {confidence:.2f}%\n"
        f"Nguồn đầu vào: {source_label}\n"
        f"{detail}"
    )
    print(result)
    return result, raw_score


# ── Wrapper cho Gradio ────────────────────────────────────
def predict_upload(audio_path):
    result, _ = predict_audio(audio_path, source_label="File tải lên")
    return result

def predict_mic(audio_path):
    result, _ = predict_audio(audio_path, source_label="Ghi âm Mic")
    return result


# ══════════════════════════════════════════════════════════
# GIAO DIỆN GRADIO
# ══════════════════════════════════════════════════════════
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as interface:
    gr.Markdown("<h1 style='text-align:center'>🕵️‍♂️ HỆ THỐNG PHÁT HIỆN DEEPFAKE AUDIO</h1>")
    gr.Markdown(
        "<p style='text-align:center'>"
        "Đồ án: Nhận diện giọng nói giả mạo bằng AI — Mô hình CRNN"
        "</p>"
    )

    with gr.Tabs():
        # ── TAB 1: Upload file ────────────────────────────
        with gr.TabItem("📂 Tải file âm thanh"):
            with gr.Row():
                with gr.Column():
                    upload_input = gr.Audio(
                        sources=["upload"],
                        type="filepath",
                        label="Tải lên file .wav / .mp3 / .flac"
                    )
                    upload_btn = gr.Button("🔍 Phân tích", variant="primary")
                with gr.Column():
                    upload_output = gr.Textbox(
                        label="Kết quả", lines=6)

            upload_btn.click(
                fn=predict_upload,
                inputs=upload_input,
                outputs=upload_output
            )

        # ── TAB 2: Ghi âm Mic ────────────────────────────
        with gr.TabItem("🎤 Ghi âm trực tiếp"):
            gr.Markdown(
                "**Lưu ý**: Nói liên tục ít nhất **3-4 giây** để model có đủ thông tin."
            )
            with gr.Row():
                with gr.Column():
                    mic_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        label="Nhấn REC để ghi âm"
                    )
                    mic_btn = gr.Button("🔍 Phân tích giọng nói", variant="primary")
                with gr.Column():
                    mic_output = gr.Textbox(
                        label="Kết quả", lines=6)

            mic_btn.click(
                fn=predict_mic,
                inputs=mic_input,
                outputs=mic_output
            )

        # ── TAB 3: Hướng dẫn ─────────────────────────────
        with gr.TabItem("ℹ️ Hướng dẫn"):
            gr.Markdown("""
## Hướng dẫn sử dụng

**Tab "Tải file"**: Upload file .wav, .mp3, .flac để kiểm tra.

**Tab "Ghi âm"**: Nhấn nút micro, đọc một đoạn văn bản bình thường 
(3-5 giây), nhấn Stop rồi nhấn Phân tích.

## Đọc kết quả

| Kết quả | Ý nghĩa |
|---|---|
| ✅ THẬT | Model tin đây là giọng người thật |
| 🚨 GIẢ (DEEPFAKE) | Model phát hiện dấu hiệu giọng AI/TTS |

**Điểm mô hình**: Gần 1.0 = chắc THẬT, gần 0.0 = chắc GIẢ.

## Giới hạn
- Model được train trên giọng tiếng Anh — tiếng Việt có thể kém chính xác hơn.
- Ghi âm qua mic thêm nhiễu môi trường → độ chính xác thấp hơn file sạch.
- Nói ít nhất 3 giây để có kết quả tốt hơn.
            """)

if __name__ == "__main__":
    interface.launch(share=False)