# 👤 Face Recognition Attendance System

একটি সম্পূর্ণ Python-based Face Recognition Attendance System যাতে আধুনিক GUI frontend আছে।

## ✨ Features

- **Real-time Face Detection** - OpenCV এবং face_recognition library ব্যবহার করে
- **Automatic Attendance** - মুখ চিনলেই স্বয়ংক্রিয়ভাবে উপস্থিতি নথিভুক্ত হয়
- **Duplicate Prevention** - একই দিনে একই ব্যক্তির ডুপ্লিকেট এন্ট্রি হয় না
- **CSV Storage** - প্রতিদিনের উপস্থিতি আলাদা CSV ফাইলে সংরক্ষিত
- **Modern GUI** - সুন্দর Tkinter-based graphical interface
- **Face Registration** - ক্যামেরা বা ইমেজ থেকে নতুন মুখ রেজিস্টার করুন
- **Reports & Export** - উপস্থিতি রিপোর্ট দেখুন এবং CSV-তে এক্সপোর্ট করুন

## 📁 Project Structure

```
AI FACE DETECTION/
│
├── main.py                    # Main GUI Application
├── config.py                  # Configuration settings
├── face_recognition_module.py # Face detection & recognition
├── attendance_manager.py      # Attendance & CSV management
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── known_faces/               # Registered face images & encodings
│   └── encodings.pkl          # Face encoding database
│
└── attendance_records/        # Daily attendance CSV files
    └── attendance_YYYY-MM-DD.csv
```

## 🛠️ Installation

### Step 1: Prerequisites

**Windows-এ প্রথমে এগুলো install করুন:**

1. **Python 3.8+** - [Download Python](https://www.python.org/downloads/)

2. **Visual Studio Build Tools** (C++ compiler needed for dlib):
   - Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Install "Desktop development with C++"

3. **CMake**:
   ```bash
   pip install cmake
   ```

### Step 2: Install Dependencies

```bash
# Navigate to project directory
cd "c:\Users\SWAPAN JANA\OneDrive\Desktop\AI FACE DETECTION"

# Install required packages
pip install -r requirements.txt
```

**Note:** `face_recognition` library install করতে কিছু সময় লাগতে পারে কারণ এটি `dlib` compile করে।

### Alternative Installation (if face_recognition fails):

```bash
# Install dlib first
pip install dlib

# Then install face_recognition
pip install face_recognition

# Install other packages
pip install opencv-python Pillow numpy
```

## 🚀 How to Run

```bash
# Navigate to project folder
cd "c:\Users\SWAPAN JANA\OneDrive\Desktop\AI FACE DETECTION"

# Run the application
python main.py
```

## 📖 Usage Guide

### 1. Start the Application
- `python main.py` চালান
- একটি GUI window ওপেন হবে

### 2. Start Camera
- **"▶ Start Camera"** বাটনে ক্লিক করুন
- Webcam ফিড দেখা যাবে

### 3. Register New Faces
1. **"📝 Register Face"** tab-এ যান
2. **Person's Name** ফিল্ডে নাম লিখুন
3. দুইটি option আছে:
   - **📸 Capture & Register**: ক্যামেরা থেকে সরাসরি ছবি নিন
   - **📁 Upload Image**: কম্পিউটার থেকে ছবি আপলোড করুন

### 4. Start Face Recognition
- **"🔍 Start Recognition"** বাটনে ক্লিক করুন
- সিস্টেম স্বয়ংক্রিয়ভাবে মুখ চিনবে এবং attendance mark করবে

### 5. View Attendance
- **"📋 Today's Attendance"** tab-এ আজকের উপস্থিতি দেখুন
- প্রতিটি এন্ট্রিতে Name, Time, এবং Confidence দেখা যাবে

### 6. Manage Registered Faces
- **"👥 Manage Faces"** tab-এ সব রেজিস্টার্ড মুখের লিস্ট দেখুন
- অপ্রয়োজনীয় এন্ট্রি Delete করতে পারবেন

### 7. Reports & Export
- **"📊 Reports"** tab-এ যেকোনো তারিখের attendance দেখুন
- **Export to CSV** বাটন দিয়ে ডেটা এক্সপোর্ট করুন

## ⚙️ Configuration

`config.py` ফাইলে সেটিংস পরিবর্তন করতে পারবেন:

```python
# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE = 0.6  # Lower = stricter matching
FACE_DETECTION_MODEL = "hog"       # "hog" (faster) or "cnn" (accurate)

# Camera Settings
CAMERA_INDEX = 0                   # Camera device index
FRAME_WIDTH = 640                  # Video width
FRAME_HEIGHT = 480                 # Video height

# Attendance Settings
ATTENDANCE_COOLDOWN_SECONDS = 5    # Gap between same person's detection
```

## 📊 CSV Output Format

প্রতিদিনের attendance এইরকম CSV ফাইলে save হয়:

| Name | Date | Time | Day | Confidence | Status |
|------|------|------|-----|------------|--------|
| John | 2026-02-27 | 09:15:23 | Friday | 85.50% | Present |
| Jane | 2026-02-27 | 09:16:45 | Friday | 92.30% | Present |

## 🔧 Troubleshooting

### Camera not working?
- অন্য applications-এ camera বন্ধ করুন
- `config.py`-তে `CAMERA_INDEX` পরিবর্তন করুন (0, 1, 2...)

### face_recognition install error?
- Visual Studio Build Tools install আছে কিনা দেখুন
- Python 64-bit ব্যবহার করুন

### Slow recognition?
- `config.py`-তে `FACE_DETECTION_MODEL = "hog"` রাখুন
- Window resolution কমান

## 🛡️ Requirements

- Python 3.8 or higher
- Webcam
- Windows 10/11 (tested)

## 📄 License

This project is for educational purposes.

## 👨‍💻 Developer

Created with ❤️ using Python, OpenCV, and face_recognition.
