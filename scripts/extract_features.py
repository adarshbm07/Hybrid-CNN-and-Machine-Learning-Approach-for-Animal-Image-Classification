import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)
DATASET_PATH = "dataset"
#MODEL_PATH = "models/cnn_model.h5"   # Your existing model
#FEATURES_PATH = "features/cnn_features_basic.csv"
MODEL_PATH = "models/cnn_model_deeper.h5"
FEATURES_PATH = "features/cnn_features_deeper.csv"


os.makedirs("features", exist_ok=True)

print("Loading trained CNN model...")
model = load_model(MODEL_PATH)

# 🔹 IMPORTANT FIX: Build model graph by calling it once
dummy = np.zeros((1, 224, 224, 3))
model.predict(dummy)

# 🔹 Create feature extractor (Dense(128) layer output)
feature_extractor = Model(inputs=model.inputs, outputs=model.layers[-3].output)

datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=1,
    class_mode='binary',
    shuffle=False
)

print("Extracting features...")
features = feature_extractor.predict(data, verbose=1)
labels = data.classes

print("Saving feature matrix...")
df = pd.DataFrame(features)
df['label'] = labels
df.to_csv(FEATURES_PATH, index=False)

print(f"✅ Done! Features saved to {FEATURES_PATH}")
print("Feature shape:", features.shape)
