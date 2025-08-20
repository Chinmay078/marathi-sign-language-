import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import csv
import pickle
import joblib

# Set paths
DATASET_PATH = "dataset_landmarks"
MODEL_SAVE_PATH = "marathi_sign_random_forest.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"
CONFUSION_MATRIX_PATH = "confusion_matrix_rf.png"
FEATURE_IMPORTANCE_PATH = "feature_importance_rf.png"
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

print(f"📊 Loaded {len(X)} samples with {len(np.unique(y))} classes")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save label encoder
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
print("✅ Re-saved label_encoder.pkl with correct class mapping")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

print(f"📦 Training set: {len(X_train)} samples")
print(f"🧪 Test set: {len(X_test)} samples")

# Build Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,          # Number of trees
    max_depth=10,              # Maximum depth of trees
    min_samples_split=5,       # Minimum samples to split
    min_samples_leaf=2,        # Minimum samples in leaf
    random_state=42,           # For reproducibility
    n_jobs=-1                 # Use all CPU cores
)

print("🌲 Training Random Forest model...")

# Train the model
rf_model.fit(X_train, y_train)

# Save model
joblib.dump(rf_model, MODEL_SAVE_PATH)
print(f"✅ Random Forest model saved to {MODEL_SAVE_PATH}")

# Evaluate
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Test Accuracy: {accuracy*100:.2f}%")

# Cross-validation score
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)
print(f"✅ Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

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
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH)
plt.show()

# Feature importance
feature_importance = rf_model.feature_importances_
feature_names = [f"Landmark_{i//3}_{['x','y','z'][i%3]}" for i in range(63)]

# Plot feature importance
plt.figure(figsize=(15, 8))
top_features = 20  # Show top 20 features
top_indices = np.argsort(feature_importance)[-top_features:]
plt.barh(range(top_features), feature_importance[top_indices])
plt.yticks(range(top_features), [feature_names[i] for i in top_indices])
plt.xlabel('Feature Importance')
plt.title(f'Random Forest - Top {top_features} Feature Importance')
plt.tight_layout()
plt.savefig(FEATURE_IMPORTANCE_PATH)
plt.show()

# Print top 10 most important features
print("\n🔝 Top 10 Most Important Features:")
for i in top_indices[-10:]:
    print(f"  {feature_names[i]}: {feature_importance[i]:.4f}")

# Save summary
file_exists = os.path.exists(SUMMARY_LOG)

with open(SUMMARY_LOG, mode='a', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["model_name", "date", "test_accuracy", "cv_accuracy", "num_classes", "num_samples", "algorithm"])
    writer.writerow([
        MODEL_SAVE_PATH,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        round(float(accuracy), 4),
        round(float(cv_scores.mean()), 4),
        len(label_encoder.classes_),
        len(X),
        "Random Forest"
    ])

print(f"📊 Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")
print(f"📈 Saved feature importance to: {FEATURE_IMPORTANCE_PATH}")
print(f"📄 Appended summary to: {SUMMARY_LOG}")

# Model comparison summary
print("\n" + "="*50)
print("🌲 RANDOM FOREST MODEL SUMMARY")
print("="*50)
print(f"📊 Test Accuracy: {accuracy*100:.2f}%")
print(f"🔄 Cross-validation Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
print(f"📏 Number of Trees: {rf_model.n_estimators}")
print(f"📏 Max Depth: {rf_model.max_depth}")
print(f"🎯 Classes: {len(label_encoder.classes_)}")
print(f"📦 Samples: {len(X)}")
print("="*50) 