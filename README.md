# Marathi Sign Language Dataset Capture Tool

This project captures hand landmarks and images for Marathi alphabet and common phrases using MediaPipe hand tracking.

## Features

- Captures hand landmarks for Marathi alphabet (अ to ज्ञ)
- Captures common Marathi phrases
- Saves both CSV landmark data and skeleton images
- Real-time hand tracking with MediaPipe
- Normalized landmark coordinates relative to wrist

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv marathi_sign_env

# Activate virtual environment
# On Windows:
marathi_sign_env\Scripts\activate

# On macOS/Linux:
source marathi_sign_env/bin/activate
```

### 2. Install Dependencies

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install setuptools and wheel
pip install setuptools wheel

# Install project dependencies
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python data_capture.py
```

## Quick Setup (Windows)

Simply run the automated setup script:
```bash
setup.bat
```

## Troubleshooting

### Python 3.12 Compatibility Issues

If you encounter `ModuleNotFoundError: No module named 'distutils'`:

1. Make sure you're using the latest pip:
   ```bash
   python -m pip install --upgrade pip
   ```

2. Install setuptools first:
   ```bash
   pip install setuptools wheel
   ```

3. Then install the requirements:
   ```bash
   pip install -r requirements.txt
   ```

### Alternative: Use Python 3.11

If issues persist, consider using Python 3.11 which has better compatibility with MediaPipe.

## Usage

1. Run the script
2. For each Marathi character/phrase:
   - Position your hand in the camera view
   - Press 'c' to capture the hand pose
   - Press 'q' to move to the next character/phrase
3. Data will be saved in:
   - `dataset_landmarks/` - CSV files with normalized landmarks
   - `dataset_images/` - Skeleton images

## Project Structure

```
marathi_sign_lang/
├── data_capture.py      # Main capture script
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── setup.bat           # Windows setup script
├── .gitignore          # Git ignore rules
├── dataset_landmarks/  # Generated CSV files
└── dataset_images/     # Generated skeleton images
```

## Dependencies

- **opencv-python**: Computer vision library for camera capture and image processing
- **mediapipe**: Google's hand tracking solution
- **numpy**: Numerical computing library
- **setuptools**: Required for building packages

## Notes

- Ensure good lighting for accurate hand detection
- Keep your hand clearly visible in the camera frame
- The system captures one hand at a time
- Landmarks are normalized relative to the wrist position 