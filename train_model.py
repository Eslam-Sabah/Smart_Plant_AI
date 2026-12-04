import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

IMG = (224, 224)
BATCH = 32
EPOCHS = 5

train = tf.keras.utils.image_dataset_from_directory(
    "dataset/train", image_size=IMG, batch_size=BATCH)
val = tf.keras.utils.image_dataset_from_directory(
    "dataset/val", image_size=IMG, batch_size=BATCH)

classes = train.class_names
print("Classes:", len(classes))
with open("class_names.json", "w", encoding="utf-8") as f:
    json.dump(classes, f, ensure_ascii=False, indent=2)

train = train.prefetch(tf.data.AUTOTUNE)
val = val.prefetch(tf.data.AUTOTUNE)

base = MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

model = models.Sequential([
    layers.Input(shape=IMG + (3,)),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.Rescaling(1.0 / 127.5, offset=-1),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(len(classes), activation="softmax"),
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.fit(train, validation_data=val, epochs=EPOCHS)
model.save("plant_model.keras")
print("Saved plant_model.keras")
