import tensorflow as tf
import numpy as np
import pandas as pd
import cv2

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))
