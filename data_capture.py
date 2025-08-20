
import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Dataset directories
BASE_DIR_CSV = "dataset_landmarks"
BASE_DIR_IMG = "dataset_images"

# Ensure dataset directories exist
os.makedirs(BASE_DIR_CSV, exist_ok=True)
os.makedirs(BASE_DIR_IMG, exist_ok=True)

marathi_labels = [
    # Vowels and consonants
    'अ', 'आ', 'इ', 'ई', 'उ', 'ऊ', 'ए', 'ऐ', 'ओ', 'औ',
    'अं', 'अः', 'ऋ',
    'क', 'ख', 'ग', 'घ', 'ङ',
    'च', 'छ', 'ज', 'झ', 'ञ',
    'ट', 'ठ', 'ड', 'ढ', 'ण',
    'त', 'थ', 'द', 'ध', 'न',
    'प', 'फ', 'ब', 'भ', 'म',
    'य', 'र', 'ल', 'व',
    'श', 'ष', 'स', 'ह',
    'ळ', 'क्ष', 'ज्ञ',
    # Common phrases
    'नमस्कार', 'माझं नाव', 'तुम्ही कसे आहात', 'मला तुम्ही आवडता', 'मी छान आहे',
    'तुमचं नाव काय?', 'तुम्हाला भेटून आनंद झाला'
]
# Normalize landmarks relative to the wrist (landmark 0)
def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    normalized = []
    for lm in landmarks:
        normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return normalized

# Save landmark CSV file
def save_landmark_to_csv(label, data, index):
    folder = os.path.join(BASE_DIR_CSV, label)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{label}_{index}.csv")
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(data)

# Save skeleton image
def save_greenstick_image(frame, label, index):
    folder = os.path.join(BASE_DIR_IMG, label)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{label}_{index}.jpg")
    cv2.imwrite(path, frame)

# Count existing files to start numbering from correct index
def get_existing_count(label):
    folder = os.path.join(BASE_DIR_IMG, label)
    if not os.path.exists(folder):
        return 0
    return len([name for name in os.listdir(folder) if name.endswith('.jpg')])

# Capture gesture data for a single label
def capture_for_label(label):
    cap = cv2.VideoCapture(0)
    count = get_existing_count(label)  # Resume from last count
    print(f"[INFO] Capturing for '{label}'. Press 'c' to capture, 'q' to quit. Starting at count {count}")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Display current label and count on webcam feed
        display_text = f"Capturing: {label} | Count: {count}"
        cv2.putText(frame, display_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Skeleton Capture", frame)
        key = cv2.waitKey(1)

        if key == ord('c') and result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                normalized = normalize_landmarks(hand_landmarks.landmark)
                save_landmark_to_csv(label, normalized, count)
                save_greenstick_image(frame, label, count)
                print(f"Saved {label}_{count}")
                count += 1
                break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Finished '{label}' at count {count}.")

# Main loop to capture all labels
if __name__ == "__main__":
    print("📷 Marathi Alphabet & Phrase Dataset Capture Tool")
    for label in marathi_labels:
        print(f"[STARTING] '{label}'")
        capture_for_label(label)
    print("✅ Dataset collection complete.")
