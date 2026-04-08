"""
Configuration settings for Face Recognition Attendance System
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance_records")

# Create directories if they don't exist
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE = 0.55  # Lower = more strict (0.55 = stricter matching)
FACE_DETECTION_MODEL = "hog"  # "hog" (faster) or "cnn" (more accurate, requires GPU)

# Face Verification Settings (STRICT - Accurate matching)
VERIFICATION_CONFIDENCE_THRESHOLD = 48.0  # Balanced strictness for real webcam conditions
VERIFICATION_DISTANCE_THRESHOLD = 90.0    # Slightly relaxed to reduce false UNKNOWN cases
UNKNOWN_FACE_LABEL = "UNKNOWN"            # Label for unverified/unknown faces
SHOW_VERIFICATION_STATUS = True           # Show VERIFIED/UNVERIFIED status

# Camera Settings
CAMERA_INDEX = 0  # Default camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# GUI Settings
WINDOW_TITLE = "🎯 Smart Face Recognition Attendance System"
WINDOW_WIDTH = 1300
WINDOW_HEIGHT = 750

# Modern Color Palette (Dark Theme)
PRIMARY_COLOR = "#6C63FF"      # Purple accent
SECONDARY_COLOR = "#5A52D5"    # Darker purple
SUCCESS_COLOR = "#00D9A5"      # Mint green
ERROR_COLOR = "#FF6B6B"        # Coral red
WARNING_COLOR = "#FFB347"      # Orange
BG_COLOR = "#0F0F1A"           # Dark background
CARD_COLOR = "#1A1A2E"         # Dark card
TEXT_COLOR = "#FFFFFF"         # White text
TEXT_SECONDARY = "#8B8B9A"     # Gray text
ACCENT_GRADIENT_1 = "#6C63FF"  # Gradient start
ACCENT_GRADIENT_2 = "#00D9A5"  # Gradient end

# Attendance Settings
ATTENDANCE_COOLDOWN_SECONDS = 5  # Minimum seconds between marking attendance for same person
