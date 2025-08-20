import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import csv
import pickle

# Set paths
DATASET_PATH = "dataset_landmarks"
MODEL_SAVE_PATH = "marathi_sign_model.h5"
LABEL_ENCODER_PATH = "label_encoder.pkl"
CONFUSION_MATRIX_PATH = "confusion_matrix.png"
TRAINING_PLOT_PATH = "training_plot.png"
SUMMARY_LOG = "training_summary.csv"

# Load data
X = []
y = []

for label in os.listdir(DATASET_PATH):
    label_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(label_path):
        continue
    for file in os.listdir(label_path):
        if file.endswith(".csv"):
            file_path = os.path.join(label_path, file)
            data = pd.read_csv(file_path, header=None).values.flatten()
            if data.shape[0] == 63:  # 21 points * (x, y, z)
                X.append(data)
                y.append(label)

X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save label encoder
import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
print("✅ Re-saved label_encoder.pkl with correct class mapping")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(label_encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train
history = model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1)

# Save model
model.save(MODEL_SAVE_PATH)
print(f"✅ Model saved to {MODEL_SAVE_PATH}")

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {accuracy*100:.2f}%")

# Predict
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Classification report
print("\n🧾 Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(14, 10))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            cmap="YlGnBu")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH)
plt.show()

# Accuracy & loss plots
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Train Acc")
plt.plot(history.history['val_accuracy'], label="Val Acc")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Val Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(TRAINING_PLOT_PATH)
plt.show()

# Save summary
file_exists = os.path.exists(SUMMARY_LOG)

with open(SUMMARY_LOG, mode='a', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["model_name", "date", "test_accuracy", "num_classes", "num_samples"])
    writer.writerow([
        MODEL_SAVE_PATH,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        round(float(accuracy), 4),
        len(label_encoder.classes_),
        len(X)
    ])

print(f"📊 Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")
print(f"📈 Saved training plot to: {TRAINING_PLOT_PATH}")
print(f"📄 Appended summary to: {SUMMARY_LOG}")
