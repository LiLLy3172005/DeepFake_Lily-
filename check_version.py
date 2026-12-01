import sys
import tensorflow as tf
import keras

print("=" * 50)
print("🐍 PYTHON VERSION")
print("=" * 50)
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")
print()

print("=" * 50)
print("🧠 TENSORFLOW INFO")
print("=" * 50)
print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"TensorFlow location: {tf.__file__}")
print()

print("=" * 50)
print("📦 CHECK MODEL FILE (if exists)")
print("=" * 50)

import os
model_path = "models/CRNN_90k_English_Vip.keras"
if os.path.exists(model_path):
    print(f"✅ Model file exists: {model_path}")
    print(f"   File size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    
    # Thử đọc config của model
    try:
        import json
        import zipfile
        
        with zipfile.ZipFile(model_path, 'r') as zip_ref:
            if 'config.json' in zip_ref.namelist():
                config = json.loads(zip_ref.read('config.json'))
                keras_version = config.get('keras_version', 'Unknown')
                print(f"   Model Keras version: {keras_version}")
    except Exception as e:
        print(f"   Cannot read model config: {e}")
else:
    print(f"❌ Model file not found at {model_path}")

print()

print("=" * 50)
print("💻 SYSTEM INFO")
print("=" * 50)
print(f"Platform: {sys.platform}")