# Marathi Sign Language Recognition System - GUI Application

A comprehensive GUI application for real-time Marathi sign language recognition with translation and speech synthesis capabilities.

## 🚀 Features

### Core Functionality
- **Real-time Hand Tracking**: Uses MediaPipe for accurate hand landmark detection
- **Marathi Character Recognition**: Recognizes all Marathi alphabet characters (अ to ज्ञ)
- **Phrase Recognition**: Supports common Marathi phrases and words
- **Live Video Feed**: Dual camera views (raw feed + hand skeleton)
- **Character Display**: Shows detected characters in real-time

### Advanced Features
- **Multi-language Translation**: Translate to 10+ Indian languages
- **Text-to-Speech**: English and regional language speech synthesis
- **Voice Controls**: Adjustable speech rate and volume
- **Word Suggestions**: Smart word completion system
- **Modern UI**: Clean, intuitive interface with color-coded elements

### Supported Languages
- मराठी (Marathi)
- हिंदी (Hindi)
- ગુજરાતી (Gujarati)
- বাংলা (Bengali)
- ਪੰਜਾਬੀ (Punjabi)
- தமிழ் (Tamil)
- తెలుగు (Telugu)
- ಕನ್ನಡ (Kannada)
- മലയാളം (Malayalam)
- ଓଡ଼ିଆ (Odia)

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- Webcam
- Good lighting for accurate hand detection
- 4GB RAM minimum (8GB recommended)

### Dependencies
All dependencies are listed in `requirements.txt`:
- OpenCV for computer vision
- MediaPipe for hand tracking
- TensorFlow for model inference
- Tkinter for GUI (included with Python)
- PIL for image processing
- pyttsx3 for text-to-speech
- googletrans for translation
- gTTS for regional speech synthesis
- pygame for audio playback

## 🛠️ Installation

### 1. Clone/Download Project
```bash
# If using git
git clone <repository-url>
cd marathi_sign_lang

# Or download and extract the project files
```

### 2. Create Virtual Environment
```bash
# Create virtual environment
python -m venv marathi_sign_env

# Activate virtual environment
# On Windows:
marathi_sign_env\Scripts\activate

# On macOS/Linux:
source marathi_sign_env/bin/activate
```

### 3. Install Dependencies
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install setuptools and wheel
pip install setuptools wheel

# Install all dependencies
pip install -r requirements.txt
```

### 4. Verify Model Files
Ensure you have the following files in your project directory:
- `marathi_sign_model.h5` - Trained TensorFlow model
- `label_encoder.pkl` - Label encoder for character mapping

## 🎯 Usage

### Starting the Application
```bash
# Make sure your virtual environment is activated
python marathi_sign_gui.py
```

### Using the Interface

#### 1. Camera Setup
- Position your hand clearly in the camera view
- Ensure good lighting for accurate detection
- Keep your hand within the frame

#### 2. Sign Language Recognition
- Show Marathi sign language gestures
- The system will detect and display characters in real-time
- Characters appear in the "Detected" section

#### 3. Text Building
- Detected characters automatically build up text
- Use the "Clear" button to reset text
- Text appears in both English and Marathi sections

#### 4. Translation
- Select target language from dropdown
- Click "Translate" to convert text
- Translated text appears in the regional language section

#### 5. Speech Synthesis
- **English Speech**: Click "English Speak" to hear English text
- **Regional Speech**: Click "Regional Speak" to hear translated text
- Adjust speech rate and volume using sliders

#### 6. Word Suggestions
- Four suggestion buttons appear below
- Click suggestions to add words to text
- Suggestions update based on detected characters

### Interface Layout

```
┌─────────────────────────────────────────────────────────────┐
│              Marathi Sign Language Recognition System       │
├─────────────────────┬───────────────────────────────────────┤
│   Camera Feed       │   Hand Skeleton                     │
│                     │                                      │
│   [Live Video]      │   [Skeleton View]                   │
│                     │                                      │
│                     │   Detected: [Character]              │
├─────────────────────┴───────────────────────────────────────┤
│ Language: [Dropdown] Voice: [Dropdown] Rate: [Slider]     │
├─────────────────────────────────────────────────────────────┤
│ English: [Text Display]                                   │
│ मराठी: [Translated Text]                                  │
├─────────────────────────────────────────────────────────────┤
│ [Speak] [Translate] [Regional Speak] [Clear]              │
├─────────────────────────────────────────────────────────────┤
│ Suggestions: [Btn1] [Btn2] [Btn3] [Btn4]                 │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

### Model Files
- Place your trained model as `marathi_sign_model.h5`
- Place your label encoder as `label_encoder.pkl`
- Ensure these files are in the same directory as the script

### Camera Settings
- Default camera index is 0 (first camera)
- To use a different camera, modify `cv2.VideoCapture(0)` in the code

### Voice Settings
- Adjust speech rate (50-300 words per minute)
- Control volume (0-1)
- Select from available system voices

## 🐛 Troubleshooting

### Common Issues

#### 1. Model Loading Error
```
❌ Error loading model: [file not found]
```
**Solution**: Ensure `marathi_sign_model.h5` and `label_encoder.pkl` are in the project directory.

#### 2. Camera Not Working
```
Error: Could not open camera
```
**Solution**: 
- Check if camera is connected
- Try different camera index (0, 1, 2)
- Ensure no other application is using the camera

#### 3. Hand Detection Issues
```
No hand landmarks detected
```
**Solution**:
- Improve lighting conditions
- Keep hand clearly visible in frame
- Ensure hand is not too close or far from camera
- Check MediaPipe installation

#### 4. Translation Errors
```
Translation error
```
**Solution**:
- Check internet connection
- Verify googletrans installation
- Try different language selection

#### 5. Speech Synthesis Issues
```
Speech Error: [error message]
```
**Solution**:
- Install system text-to-speech voices
- Check pyttsx3 installation
- Verify audio output device

### Performance Optimization

#### For Better Performance:
1. **Reduce Video Resolution**: Modify camera capture settings
2. **Lower Frame Rate**: Increase delay in video loop
3. **Close Other Applications**: Free up system resources
4. **Use GPU**: Install TensorFlow-GPU for faster inference

#### For Better Accuracy:
1. **Good Lighting**: Ensure even, bright lighting
2. **Clean Background**: Minimize background clutter
3. **Hand Position**: Keep hand centered and clearly visible
4. **Calibration**: Train model with similar lighting conditions

## 📊 Model Information

### Supported Characters
The system recognizes all Marathi alphabet characters:
- Vowels: अ, आ, इ, ई, उ, ऊ, ए, ऐ, ओ, औ, अं, अः, ऋ
- Consonants: क, ख, ग, घ, ङ, च, छ, ज, झ, ञ, ट, ठ, ड, ढ, ण, त, थ, द, ध, न, प, फ, ब, भ, म, य, र, ल, व, श, ष, स, ह, ळ, क्ष, ज्ञ

### Supported Phrases
- नमस्कार (Hello)
- माझं नाव (My name)
- तुम्ही कसे आहात (How are you)
- मला तुम्ही आवडता (I like you)
- मी छान आहे (I am fine)

## 🔄 Updates and Maintenance

### Regular Updates
- Keep dependencies updated: `pip install --upgrade -r requirements.txt`
- Monitor model performance and retrain if needed
- Update language support as needed

### Backup
- Regularly backup your trained model files
- Keep copies of label encoder
- Document any custom configurations

## 🤝 Contributing

### Adding New Features
1. Fork the repository
2. Create feature branch
3. Implement changes
4. Test thoroughly
5. Submit pull request

### Reporting Issues
1. Check existing issues
2. Provide detailed error description
3. Include system information
4. Attach relevant logs

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- MediaPipe for hand tracking technology
- TensorFlow for machine learning framework
- Google Translate API for translation services
- OpenCV for computer vision capabilities
- Tkinter for GUI framework

## 📞 Support

For technical support or questions:
- Check the troubleshooting section
- Review the documentation
- Open an issue on the repository
- Contact the development team

---

**Note**: This application requires a trained Marathi sign language model. Ensure you have the necessary model files before running the application. 