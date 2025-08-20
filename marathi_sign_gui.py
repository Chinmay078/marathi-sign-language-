import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import pyttsx3
import os
import time

class MarathiSignLanguageApp:
    def __init__(self):
        # Load model and label encoder
        try:
            self.model = tf.keras.models.load_model("marathi_sign_model.h5")
            with open("label_encoder.pkl", "rb") as f:
                self.label_encoder = pickle.load(f)
            print("✅ Model and encoder loaded successfully")
            print(f"📝 Available classes: {self.label_encoder.classes_}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Initialize text-to-speech
        self.speak_engine = pyttsx3.init()
        self.speak_engine.setProperty("rate", 150)
        self.speak_engine.setProperty("volume", 1.0)
        self.voices = self.speak_engine.getProperty("voices")
        self.current_voice = self.voices[0]
        self.speak_engine.setProperty("voice", self.current_voice.id)

        # Initialize variables
        self.str = ""
        self.current_symbol = "अ"
        self.prev_char = ""
        self.count = 0
        self.ten_prev_char = [" "] * 10
        self.word1 = " "
        self.word2 = " "
        self.word3 = " "
        self.word4 = " "
        self.last_pred_label = None
        self.last_pred_time = time.time()
        self.settle_seconds = 1  # Debounce time in seconds

        # --- ADDED: Matra mapping and consonant list for Marathi ---
        self.vowel_to_matra = {
            'अ': '',   # No matra for 'अ'
            'आ': 'ा',
            'इ': 'ि',
            'ई': 'ी',
            'उ': 'ु',
            'ऊ': 'ू',
            'ऋ': 'ृ',
            'ए': 'े',
            'ऐ': 'ै',
            'ओ': 'ो',
            'औ': 'ौ',
            'अं': 'ं',
            'अः': 'ः'
        }
        self.consonants = [
            'क', 'ख', 'ग', 'घ', 'ङ',
            'च', 'छ', 'ज', 'झ', 'ञ',
            'ट', 'ठ', 'ड', 'ढ', 'ण',
            'त', 'थ', 'द', 'ध', 'न',
            'प', 'फ', 'ब', 'भ', 'म',
            'य', 'र', 'ल', 'व',
            'श', 'ष', 'स', 'ह',
            'ळ', 'क्ष', 'ज्ञ'
        ]
        # --- END ADDED ---

        # Marathi word suggestions dictionary
        self.marathi_suggestions = {
            'अ': ['अच्छा', 'अभिनंदन', 'अच्छे', 'आपण'],
            'आ': ['आपण', 'आज', 'आता', 'आम्ही'],
            'इ': ['इथे', 'इतर', 'इच्छा', 'इतिहास'],
            'ई': ['ईश्वर', 'ईमान', 'ईच्छा', 'ईश्वर'],
            'उ': ['उत्तम', 'उदाहरण', 'उपयोग', 'उत्तर'],
            'ऊ': ['ऊर्जा', 'ऊंच', 'ऊब', 'ऊर्जा'],
            'ए': ['एक', 'एकदम', 'एकत्र', 'एकदा'],
            'ऐ': ['ऐकणे', 'ऐकत', 'ऐकल', 'ऐकतो'],
            'ओ': ['ओळख', 'ओळखत', 'ओळखणे', 'ओळखीत'],
            'औ': ['और', 'औरत', 'औरत', 'औरत'],
            'क': ['कसे', 'काय', 'कधी', 'कुठे'],
            'ख': ['खूप', 'खरा', 'खात्री', 'खूपच'],
            'ग': ['गेला', 'गेलो', 'गेली', 'गेले'],
            'घ': ['घेत', 'घेतो', 'घेणे', 'घेतात'],
            'च': ['चिन्मय','चांगला', 'चालत', 'चालतो', 'चालतात'],
            'छ': ['छान', 'छोटा', 'छोटी', 'छोटे'],
            'ज': ['जात', 'जातो', 'जातात', 'जाणे'],
            'झ': ['झाला', 'झालो', 'झाली', 'झाले'],
            'ट': ['टाकत', 'टाकतो', 'टाकतात', 'टाकणे'],
            'ठ': ['ठीक', 'ठीक आहे', 'ठीक आहे', 'ठीक आहे'],
            'ड': ['डोळे', 'डोळ्यात', 'डोळ्यांत', 'डोळ्यांनी'],
            'ढ': ['ढकलत', 'ढकलतो', 'ढकलतात', 'ढकलणे'],
            'ण': ['णकार', 'णकारी', 'णकारे', 'णकारी'],
            'त': ['तुम्ही', 'तुमचा', 'तुमची', 'तुमचे'],
            'थ': ['थोडा', 'थोडी', 'थोडे', 'थोडेच'],
            'द': ['देत', 'देतो', 'देतात', 'देणे'],
            'ध': ['धन्यवाद', 'धन्य', 'धन्य आहे', 'धन्यवाद'],
            'न': ['नमस्कार', 'नमस्ते', 'नमस्कार', 'नमस्ते'],
            'प': ['पण', 'परंतु', 'पण तरी', 'पण तरीही'],
            'फ': ['फक्त', 'फार', 'फारच', 'फक्तच'],
            'ब': ['बरोबर', 'बरोबर आहे', 'बरोबर आहे', 'बरोबर आहे'],
            'भ': ['भला', 'भल्या', 'भले', 'भल्या'],
            'म': ['मी', 'माझा', 'माझी', 'माझे'],
            'य': ['येथे', 'येथील', 'येथीलच', 'येथीलच'],
            'र': ['राहत', 'राहतो', 'राहतात', 'राहणे'],
            'ल': ['लागत', 'लागतो', 'लागतात', 'लागणे'],
            'व': ['वाटत', 'वाटतो', 'वाटतात', 'वाटणे'],
            'श': ['शकत', 'शकतो', 'शकतात', 'शकणे'],
            'ष': ['षट्कोन', 'षट्कोनी', 'षट्कोने', 'षट्कोनी'],
            'स': ['सांगत', 'सांगतो', 'सांगतात', 'सांगणे'],
            'ह': ['हर्षा','होत', 'होतो', 'होतात', 'होणे'],
            'ळ': ['ळकार', 'ळकारी', 'ळकारे', 'ळकारी'],
            'क्ष': ['क्षमा', 'क्षमा करा', 'क्षमा करा', 'क्षमा करा'],
            'ज्ञ': ['ज्ञान', 'ज्ञानी', 'ज्ञानी', 'ज्ञानी'],
            'नमस्कार': ['नमस्कार', 'नमस्ते', 'स्वागत आहे', 'स्वागत आहे'],
            'माझं नाव': ['माझं नाव', 'मी आहे', 'माझं नाव आहे', 'माझं नाव आहे'],
            'तुम्ही कसे आहात': ['तुम्ही कसे आहात', 'कसे आहात', 'कसे आहात', 'कसे आहात'],
            'मला तुम्ही आवडता': ['मला तुम्ही आवडता', 'मला तुम्ही आवडता', 'मला तुम्ही आवडता', 'मला तुम्ही आवडता'],
            'मी छान आहे': ['मी छान आहे', 'मी बरे आहे', 'मी ठीक आहे', 'मी ठीक आहे']
        }

        # Setup GUI
        self.setup_gui()
        
        # Initialize video capture
        self.vs = cv2.VideoCapture(0)
        
        # Start video loop
        self.video_loop()

    def setup_gui(self):
        # Main window
        self.root = tk.Tk()
        self.root.title("Marathi Sign Language Recognition System")
        self.root.protocol('WM_DELETE_WINDOW', self.destructor)
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')

        # Title
        title_frame = tk.Frame(self.root, bg='#f0f0f0')
        title_frame.pack(fill='x', padx=10, pady=5)
        
        self.title_label = tk.Label(
            title_frame, 
            text="Marathi Sign Language Recognition System", 
            font=("Arial", 24, "bold"), 
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        self.title_label.pack(pady=5)

        # Main content frame
        content_frame = tk.Frame(self.root, bg='#f0f0f0')
        content_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Left frame - Camera feed
        left_frame = tk.Frame(content_frame, bg='#f0f0f0', relief='ridge', bd=2)
        left_frame.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        camera_label = tk.Label(left_frame, text="Camera Feed", font=("Arial", 16, "bold"), bg='#f0f0f0')
        camera_label.pack(pady=5)
        
        self.panel = tk.Label(left_frame, width=400, height=300, bg='black')
        self.panel.pack(padx=10, pady=5)

        # Right frame - Hand skeleton and controls
        right_frame = tk.Frame(content_frame, bg='#f0f0f0', relief='ridge', bd=2)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        skeleton_label = tk.Label(right_frame, text="Hand Skeleton", font=("Arial", 16, "bold"), bg='#f0f0f0')
        skeleton_label.pack(pady=5)
        
        self.panel2 = tk.Label(right_frame, width=400, height=300, bg='black')
        self.panel2.pack(padx=10, pady=5)

        # Character detection frame
        char_frame = tk.Frame(right_frame, bg='#f0f0f0')
        char_frame.pack(fill='x', padx=10, pady=5)
        
        self.char_label = tk.Label(char_frame, text="Detected:", font=("Arial", 20, "bold"), bg='#f0f0f0')
        self.char_label.pack(side='left', padx=5)
        
        self.panel3 = tk.Label(char_frame, font=("Arial", 24), bg='#f0f0f0', fg='#e74c3c')
        self.panel3.pack(side='left')

        # Bottom frame - Controls and output
        bottom_frame = tk.Frame(self.root, bg='#f0f0f0', relief='ridge', bd=2)
        bottom_frame.pack(fill='x', padx=10, pady=5)

        # Voice settings
        voice_frame = tk.Frame(bottom_frame, bg='#f0f0f0')
        voice_frame.pack(fill='x', padx=10, pady=5)
        
        # Voice selector
        voice_label = tk.Label(voice_frame, text="Voice:", font=("Arial", 14, "bold"), bg='#f0f0f0')
        voice_label.pack(side='left', padx=5)
        
        self.voice_var = tk.StringVar()
        self.voice_dropdown = ttk.Combobox(
            voice_frame, 
            textvariable=self.voice_var, 
            state="readonly", 
            font=("Arial", 12), 
            width=30
        )
        voice_names = [f"{v.name} ({v.gender})" for v in self.voices]
        self.voice_dropdown['values'] = voice_names
        self.voice_dropdown.set(voice_names[0])
        self.voice_dropdown.pack(side='left', padx=5)
        self.voice_dropdown.bind('<<ComboboxSelected>>', self.on_voice_change)
        
        # Speech rate control
        rate_label = tk.Label(voice_frame, text="Rate:", font=("Arial", 14, "bold"), bg='#f0f0f0')
        rate_label.pack(side='left', padx=5)
        
        self.rate_scale = ttk.Scale(
            voice_frame, 
            from_=50, 
            to=300, 
            orient='horizontal',
            length=150, 
            value=150
        )
        self.rate_scale.pack(side='left', padx=5)
        self.rate_scale.bind("<ButtonRelease-1>", self.on_rate_change)
        
        # Volume control
        volume_label = tk.Label(voice_frame, text="Volume:", font=("Arial", 14, "bold"), bg='#f0f0f0')
        volume_label.pack(side='left', padx=5)
        
        self.volume_scale = ttk.Scale(
            voice_frame, 
            from_=0, 
            to=1, 
            orient='horizontal',
            length=150, 
            value=1.0
        )
        self.volume_scale.pack(side='left', padx=5)
        self.volume_scale.bind("<ButtonRelease-1>", self.on_volume_change)

        # Marathi text frame
        marathi_frame = tk.Frame(bottom_frame, bg='#f0f0f0')
        marathi_frame.pack(fill='x', padx=10, pady=5)
        
        self.marathi_label = tk.Label(marathi_frame, text="मराठी:", font=("Arial", 20, "bold"), bg='#f0f0f0')
        self.marathi_label.pack(side='left', padx=5)
        
        self.panel6 = tk.Label(
            marathi_frame, 
            font=("Arial", 20), 
            bg='#f0f0f0', 
            wraplength=800,
            fg='#e74c3c'
        )
        self.panel6.pack(side='left', padx=5)

        # Control buttons
        button_frame = tk.Frame(bottom_frame, bg='#f0f0f0')
        button_frame.pack(fill='x', padx=10, pady=5)
        
        button_style = {
            'font': ("Arial", 14, "bold"),
            'width': 15,
            'height': 2,
            'relief': 'raised',
            'bd': 2
        }
        
        self.speak_btn = tk.Button(
            button_frame, 
            text="Speak", 
            command=self.speak_fun, 
            bg='#3498db',
            fg='white',
            **button_style
        )
        self.speak_btn.pack(side='left', padx=5)
        
        self.clear_btn = tk.Button(
            button_frame, 
            text="Clear", 
            command=self.clear_fun, 
            bg='#95a5a6',
            fg='white',
            **button_style
        )
        self.clear_btn.pack(side='left', padx=5)

        self.backspace_btn = tk.Button(
            button_frame,
            text="Backspace",
            command=self.backspace_fun,
            bg='#e67e22',
            fg='white',
            **button_style
        )
        self.backspace_btn.pack(side='left', padx=5)

        # Suggestions frame
        suggest_frame = tk.Frame(bottom_frame, bg='#f0f0f0')
        suggest_frame.pack(fill='x', padx=10, pady=5)
        
        self.suggest_label = tk.Label(
            suggest_frame, 
            text="Suggestions:", 
            fg="#e74c3c",
            font=("Arial", 20, "bold"), 
            bg='#f0f0f0'
        )
        self.suggest_label.pack(side='left', padx=5)
        
        # Suggestion buttons
        suggestion_style = {
            'font': ("Arial", 16),
            'bg': '#ecf0f1',
            'relief': 'raised',
            'width': 15,
            'height': 1,
            'bd': 2
        }
        
        self.b1 = tk.Button(suggest_frame, command=self.action1, **suggestion_style)
        self.b1.pack(side='left', padx=5)
        
        self.b2 = tk.Button(suggest_frame, command=self.action2, **suggestion_style)
        self.b2.pack(side='left', padx=5)
        
        self.b3 = tk.Button(suggest_frame, command=self.action3, **suggestion_style)
        self.b3.pack(side='left', padx=5)
        
        self.b4 = tk.Button(suggest_frame, command=self.action4, **suggestion_style)
        self.b4.pack(side='left', padx=5)

    def normalize_landmarks(self, landmarks):
        """Normalize landmarks relative to wrist"""
        wrist = landmarks[0]
        normalized = []
        for lm in landmarks:
            normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
        return np.array(normalized)

    def video_loop(self):
        """Main video processing loop"""
        try:
            ret, frame = self.vs.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)

            # Update camera feed
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.current_image = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=self.current_image)
            self.panel.imgtk = imgtk
            self.panel.config(image=imgtk)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Create skeleton image
                    skeleton_img = np.zeros((400, 400, 3), dtype=np.uint8)
                    skeleton_img.fill(255)  # White background
                    
                    # Draw skeleton
                    for connection in self.mp_hands.HAND_CONNECTIONS:
                        start_idx = connection[0]
                        end_idx = connection[1]
                        
                        start_point = hand_landmarks.landmark[start_idx]
                        end_point = hand_landmarks.landmark[end_idx]
                        
                        # Convert to pixel coordinates
                        start_x = int(start_point.x * 400)
                        start_y = int(start_point.y * 400)
                        end_x = int(end_point.x * 400)
                        end_y = int(end_point.y * 400)
                        
                        cv2.line(skeleton_img, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
                    
                    # Draw landmarks
                    for landmark in hand_landmarks.landmark:
                        x = int(landmark.x * 400)
                        y = int(landmark.y * 400)
                        cv2.circle(skeleton_img, (x, y), 3, (0, 0, 255), -1)
                    
                    # Update skeleton display
                    self.current_image2 = Image.fromarray(skeleton_img)
                    imgtk2 = ImageTk.PhotoImage(image=self.current_image2)
                    self.panel2.imgtk = imgtk2
                    self.panel2.config(image=imgtk2)
                    
                    # Predict character
                    norm_lm = self.normalize_landmarks(hand_landmarks.landmark)
                    if norm_lm.shape[0] == 63:
                        pred = self.model.predict(norm_lm.reshape(1, -1), verbose=0)
                        pred_class = int(np.argmax(pred))
                        pred_confidence = float(np.max(pred))
                        label = self.label_encoder.classes_[pred_class]
                        current_time = time.time()
                        if pred_confidence > 0.7 and pred_class < len(self.label_encoder.classes_):
                            if label == self.last_pred_label:
                                if current_time - self.last_pred_time >= self.settle_seconds:
                                    self.current_symbol = label
                                    self.panel3.config(text=label, font=("Arial", 30))
                                    # --- CHANGED: Matra merging logic ---
                                    if label != self.prev_char:
                                        if label == " ":
                                            if self.str and self.str[-1] != " ":
                                                self.str += " "
                                        elif label == "Backspace":
                                            self.str = self.str[:-1] if len(self.str) > 0 else self.str
                                        elif label in self.vowel_to_matra and len(self.str) > 0 and self.str[-1] in self.consonants:
                                            # Merge consonant + vowel using matra
                                            consonant = self.str[-1]
                                            matra = self.vowel_to_matra[label]
                                            self.str = self.str[:-1] + consonant + matra
                                        else:
                                            self.str += label
                                            if label in ['नमस्कार', 'माझं नाव', 'तुम्ही कसे आहात', 'मला तुम्ही आवडता', 'मी छान आहे']:
                                                self.str += " "
                                        self.prev_char = label
                                    # --- END CHANGED ---
                                    self.panel6.config(text=self.str, font=("Arial", 20), wraplength=800)
                                    self.update_suggestions(label)
                            else:
                                self.last_pred_label = label
                                self.last_pred_time = current_time

        except Exception as e:
            print(f"Error in video loop: {e}")
        finally:
            self.root.after(10, self.video_loop)

    def update_suggestions(self, label):
        """Update suggestion buttons based on detected character"""
        if label in self.marathi_suggestions:
            suggestions = self.marathi_suggestions[label]
        else:
            # Default suggestions for unknown characters
            suggestions = [f"{label} शब्द", f"{label} वापर", f"{label} म्हणणे", f"{label} बोलणे"]
        
        self.word1 = suggestions[0] if len(suggestions) > 0 else " "
        self.word2 = suggestions[1] if len(suggestions) > 1 else " "
        self.word3 = suggestions[2] if len(suggestions) > 2 else " "
        self.word4 = suggestions[3] if len(suggestions) > 3 else " "
        
        self.b1.config(text=self.word1)
        self.b2.config(text=self.word2)
        self.b3.config(text=self.word3)
        self.b4.config(text=self.word4)

    def action1(self):
        """Action for suggestion button 1"""
        if self.word1 != " ":
            self.str += self.word1 + " "
            self.panel6.config(text=self.str)

    def action2(self):
        """Action for suggestion button 2"""
        if self.word2 != " ":
            self.str += self.word2 + " "
            self.panel6.config(text=self.str)

    def action3(self):
        """Action for suggestion button 3"""
        if self.word3 != " ":
            self.str += self.word3 + " "
            self.panel6.config(text=self.str)

    def action4(self):
        """Action for suggestion button 4"""
        if self.word4 != " ":
            self.str += self.word4 + " "
            self.panel6.config(text=self.str)

    def speak_fun(self):
        """Speak the Marathi text"""
        if len(self.str.strip()) > 0:
            try:
                # For Marathi text, we'll use gTTS for better pronunciation
                from gtts import gTTS
                import pygame
                
                tts = gTTS(text=self.str, lang='mr')
                tts.save("marathi_speech.mp3")
                
                pygame.mixer.init()
                pygame.mixer.music.load("marathi_speech.mp3")
                pygame.mixer.music.play()
                
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
                    
                pygame.mixer.quit()
                os.remove("marathi_speech.mp3")
            except Exception as e:
                print("Speech Error:", str(e))
                # Fallback to pyttsx3 if gTTS fails
                try:
                    self.speak_engine.say(self.str)
                    self.speak_engine.runAndWait()
                except Exception as e2:
                    print("Fallback Speech Error:", str(e2))

    def clear_fun(self):
        """Clear all text and suggestions"""
        self.str = ""
        self.word1 = " "
        self.word2 = " "
        self.word3 = " "
        self.word4 = " "
        self.panel6.config(text="")
        self.panel3.config(text="")

    def backspace_fun(self):
        """Delete the last character (or matra+consonant) from the string."""
        if len(self.str) > 0:
            self.str = self.str[:-1]
            self.panel6.config(text=self.str)

    def on_voice_change(self, event=None):
        """Update voice when selection changes"""
        selected_idx = self.voice_dropdown.current()
        self.current_voice = self.voices[selected_idx]
        self.speak_engine.setProperty("voice", self.current_voice.id)

    def on_rate_change(self, event=None):
        """Update speech rate"""
        new_rate = self.rate_scale.get()
        self.speak_engine.setProperty("rate", new_rate)

    def on_volume_change(self, event=None):
        """Update speech volume"""
        new_volume = self.volume_scale.get()
        self.speak_engine.setProperty("volume", new_volume)

    def destructor(self):
        """Clean up resources"""
        print("Closing application...")
        self.root.destroy()
        self.vs.release()
        cv2.destroyAllWindows()

# Start the application
if __name__ == "__main__":
    print("🚀 Starting Marathi Sign Language Recognition System...")
    app = MarathiSignLanguageApp()
    app.root.mainloop() 