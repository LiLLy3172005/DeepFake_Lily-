import tensorflow as tf
print("Số lượng GPU nhận được:", len(tf.config.list_physical_devices('GPU')))