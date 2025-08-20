import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
import time

# Load model and label encoder
model = tf.keras.models.load_model("marathi_sign_model.h5")
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Debug info
print("📝 Loaded classes from encoder:")
print(label_encoder.classes_)
print("🔢 Total classes:", len(label_encoder.classes_))

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Normalize landmarks relative to wrist
def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    normalized = []
    for lm in landmarks:
        normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return np.array(normalized)

# Start webcam
cap = cv2.VideoCapture(0)
print("🔍 Starting real-time gesture prediction... (Press 'q' to quit)")

last_prediction_label = "Prediction: ???"
last_prediction_time = 0
prediction_interval = 2.0  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            current_time = time.time()
            if current_time - last_prediction_time > prediction_interval:
                norm_lm = normalize_landmarks(hand_landmarks.landmark)
                if norm_lm.shape[0] == 63:
                    pred = model.predict(norm_lm.reshape(1, -1), verbose=0)
                    pred_class = int(np.argmax(pred))
                    pred_confidence = float(np.max(pred))

                    print(f"\n🧪 Raw prediction: {pred}")
                    print(f"🔢 Predicted index: {pred_class}, confidence: {pred_confidence:.4f}")

                    if pred_confidence > 0.6:
                        if pred_class < len(label_encoder.classes_):
                            label = label_encoder.classes_[pred_class]
                            last_prediction_label = f"Prediction: {label}"
                            last_prediction_time = current_time
                            print(f"✅ Predicted Character: {label}")
                        else:
                            print("⚠️ Index out of range:", pred_class)
                    else:
                        print("ℹ️ Low confidence, keeping last prediction.")

    # Display last valid prediction with larger, more prominent text
    cv2.putText(frame, last_prediction_label, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    
    # Add instruction text
    cv2.putText(frame, "Show your hand sign", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Real-Time Sign Prediction", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
