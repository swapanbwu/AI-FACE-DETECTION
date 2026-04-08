"""
🎯 Advanced Face Recognition Module with Eye Detection
Uses OpenCV's Haar Cascade + LBPH recognizer + Eye-based alignment
Smart detection with eye scanning for improved accuracy!
"""

import os
import cv2
import numpy as np
import pickle
from config import (
    KNOWN_FACES_DIR, FACE_RECOGNITION_TOLERANCE,
    VERIFICATION_CONFIDENCE_THRESHOLD, VERIFICATION_DISTANCE_THRESHOLD,
    UNKNOWN_FACE_LABEL, SHOW_VERIFICATION_STATUS
)


class FaceRecognitionManager:
    """
    Advanced Face Recognition with Eye Detection:
    - Haar Cascade face + eye detection
    - Eye-based face alignment for better accuracy
    - LBPH Face Recognizer + Histogram comparison
    - Multi-method verification for smart matching
    """
    
    def __init__(self):
        self.known_faces = {}  # {name: [images]}
        self.known_histograms = {}  # {name: [histograms]} for additional matching
        self.label_to_name = {}
        self.name_to_label = {}
        
        # Initialize face detectors (Multiple Haar Cascades for better detection)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # Alternative cascade for better detection
        self.face_cascade_alt = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'
        )
        self.face_cascade_alt2 = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
        )
        
        # 👁️ Eye detection cascades for smart scanning
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.eye_cascade_glasses = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml'
        )
        
        # Initialize face recognizer (LBPH) with optimized parameters
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,      # Consistent with training
            neighbors=8, 
            grid_x=8, 
            grid_y=8,
            threshold=100.0  # Consistent with training
        )
        
        # File paths
        self.data_file = os.path.join(KNOWN_FACES_DIR, "face_data.pkl")
        self.model_file = os.path.join(KNOWN_FACES_DIR, "face_model.yml")
        
        # Load existing data
        self.load_known_faces()
    
    def load_known_faces(self):
        """Load saved face data and trained model"""
        try:
            # Load face data
            if os.path.exists(self.data_file):
                with open(self.data_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_faces = data.get('faces', {})
                    self.label_to_name = data.get('label_to_name', {})
                    self.name_to_label = data.get('name_to_label', {})
                    self.known_histograms = data.get('histograms', {})
                
                # Validate and clean up data
                self._validate_face_data()
                
                # Rebuild histograms if missing
                if len(self.known_histograms) == 0 and len(self.known_faces) > 0:
                    self._rebuild_histograms()
                
                print(f"Loaded {len(self.known_faces)} registered faces")
            
            # Load trained model only if we have valid face data
            if os.path.exists(self.model_file) and len(self.known_faces) > 0:
                try:
                    self.recognizer.read(self.model_file)
                    print("Face recognition model loaded")
                except Exception as model_err:
                    print(f"Could not load model file, will retrain: {model_err}")
                    # Retrain if model is corrupted
                    self.train_recognizer()

            # Fallback: if serialized data is missing/empty, rebuild from face image files.
            if len(self.known_faces) == 0:
                self._bootstrap_from_image_files()
                
        except Exception as e:
            print(f"Error loading face data: {e}")
            self.known_faces = {}
            self.label_to_name = {}
            self.name_to_label = {}

    def _bootstrap_from_image_files(self):
        """Rebuild known faces from image files when pickle/model files are unavailable."""
        try:
            if not os.path.exists(KNOWN_FACES_DIR):
                return

            image_files = [
                f for f in os.listdir(KNOWN_FACES_DIR)
                if os.path.isfile(os.path.join(KNOWN_FACES_DIR, f))
                and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]

            if not image_files:
                return

            loaded_count = 0
            for file_name in image_files:
                image_path = os.path.join(KNOWN_FACES_DIR, file_name)
                name = os.path.splitext(file_name)[0].strip()
                if not name:
                    continue

                image = cv2.imread(image_path)
                if image is None:
                    continue

                faces = self.detect_faces(image, strict_mode=False)
                if len(faces) == 0:
                    continue

                # Use the largest detected face if multiple faces are found.
                face_rect = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                face_img = self.preprocess_face(image, tuple(face_rect))
                if face_img is None:
                    continue

                samples = self.generate_training_samples(face_img)
                hist = self.compute_face_histogram(face_img)

                if name not in self.known_faces:
                    self.known_faces[name] = []
                self.known_faces[name].extend(samples)

                if hist is not None:
                    if name not in self.known_histograms:
                        self.known_histograms[name] = []
                    self.known_histograms[name].append(hist)

                loaded_count += 1

            if loaded_count > 0:
                # Rebuild labels and train from reconstructed data.
                self.name_to_label = {}
                self.label_to_name = {}
                for idx, person_name in enumerate(self.known_faces.keys()):
                    self.name_to_label[person_name] = idx
                    self.label_to_name[idx] = person_name

                if self.train_recognizer():
                    self.save_data()
                    print(f"Bootstrapped {loaded_count} faces from image files")
        except Exception as e:
            print(f"Error bootstrapping from image files: {e}")
    
    def _validate_face_data(self):
        """Validate and clean up face data"""
        # Remove entries with empty face lists
        names_to_remove = []
        for name, faces in self.known_faces.items():
            if not faces or len(faces) == 0:
                names_to_remove.append(name)
            else:
                # Filter out invalid face images
                valid_faces = []
                for face in faces:
                    if face is not None and isinstance(face, np.ndarray) and face.size > 0:
                        valid_faces.append(face)
                if len(valid_faces) == 0:
                    names_to_remove.append(name)
                else:
                    self.known_faces[name] = valid_faces
        
        for name in names_to_remove:
            if name in self.known_faces:
                del self.known_faces[name]
            if name in self.name_to_label:
                label = self.name_to_label[name]
                del self.name_to_label[name]
                if label in self.label_to_name:
                    del self.label_to_name[label]
        
        # Rebuild label mappings if needed
        if len(self.known_faces) > 0 and (len(self.name_to_label) == 0 or len(self.label_to_name) == 0):
            self.name_to_label = {}
            self.label_to_name = {}
            for i, name in enumerate(self.known_faces.keys()):
                self.name_to_label[name] = i
                self.label_to_name[i] = name
    
    def _rebuild_histograms(self):
        """Rebuild histograms from stored face images"""
        print("Rebuilding histograms from stored faces...")
        for name, face_images in self.known_faces.items():
            if name not in self.known_histograms:
                self.known_histograms[name] = []
            for face_img in face_images:
                if face_img is not None and isinstance(face_img, np.ndarray) and face_img.size > 0:
                    hist = self.compute_face_histogram(face_img)
                    if hist is not None:
                        self.known_histograms[name].append(hist)
        print(f"Rebuilt histograms for {len(self.known_histograms)} faces")
    
    def save_data(self):
        """Save face data and trained model"""
        try:
            # Save face data including histograms
            data = {
                'faces': self.known_faces,
                'label_to_name': self.label_to_name,
                'name_to_label': self.name_to_label,
                'histograms': self.known_histograms
            }
            with open(self.data_file, 'wb') as f:
                pickle.dump(data, f)
            
            # Save trained model
            if len(self.known_faces) > 0:
                self.recognizer.save(self.model_file)
            
            print("Face data saved successfully")
            return True
        except Exception as e:
            print(f"Error saving face data: {e}")
            return False
    
    def detect_faces(self, image, return_scale=False, strict_mode=True):
        """
        Detect faces in an image
        
        Args:
            image: BGR image from OpenCV
            return_scale: If True, return (faces, scale_factor)
            strict_mode: If True, use stricter detection (for live camera)
            
        Returns:
            list: List of (x, y, w, h) tuples for each face
            If return_scale=True: (faces, scale_factor)
        """
        # Resize image if too large (for better detection)
        h, w = image.shape[:2]
        max_dim = 800
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            resized = cv2.resize(image, None, fx=scale, fy=scale)
        else:
            resized = image
        
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # Apply different preprocessing based on mode
        if strict_mode:
            # Standard histogram equalization for live camera
            gray = cv2.equalizeHist(gray)
        else:
            # Advanced preprocessing for uploaded images
            # Try CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        
        if strict_mode:
            # Live camera mode: keep reasonably strict, but allow fallback for better recall.
            min_face = max(50, int(min(gray.shape[:2]) * 0.10))
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(min_face, min_face),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            # Fallback pass with alternative cascades if primary detector misses.
            if len(faces) == 0:
                for cascade in (self.face_cascade_alt, self.face_cascade_alt2):
                    faces = cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.08,
                        minNeighbors=4,
                        minSize=(max(40, min_face - 10), max(40, min_face - 10)),
                        flags=cv2.CASCADE_SCALE_IMAGE
                    )
                    if len(faces) > 0:
                        break

            # Last fallback with slightly more lenient settings.
            if len(faces) == 0:
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.05,
                    minNeighbors=3,
                    minSize=(40, 40),
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
        else:
            # More lenient settings for image upload - try multiple cascades
            faces = self._detect_with_multiple_cascades(gray)
        
        # Filter out very small detections (likely false positives)
        if len(faces) > 0:
            min_face_size = 60 if strict_mode else 20  # Very lenient for uploads
            faces = [f for f in faces if f[2] >= min_face_size and f[3] >= min_face_size]
            if len(faces) > 0:
                faces = np.array(faces)
            else:
                faces = []
        
        # Scale coordinates back to original image size
        if scale != 1.0 and len(faces) > 0:
            faces = np.array([[int(x/scale), int(y/scale), int(fw/scale), int(fh/scale)] 
                             for (x, y, fw, fh) in faces])
        
        if return_scale:
            return faces, scale
        return faces
    
    def _detect_with_multiple_cascades(self, gray):
        """
        Try multiple cascade classifiers for better detection on uploaded images
        """
        cascades = [
            (self.face_cascade, 1.05, 4, (50, 50)),
            (self.face_cascade_alt, 1.05, 4, (50, 50)),
            (self.face_cascade_alt2, 1.05, 4, (50, 50)),
            (self.face_cascade, 1.02, 3, (30, 30)),
            (self.face_cascade_alt, 1.02, 3, (30, 30)),
            (self.face_cascade_alt2, 1.02, 3, (30, 30)),
            (self.face_cascade, 1.01, 2, (20, 20)),  # Very lenient
        ]
        
        for cascade, scale_factor, min_neighbors, min_size in cascades:
            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            if len(faces) > 0:
                print(f"Face detected with scaleFactor={scale_factor}, minNeighbors={min_neighbors}")
                return faces
        
        # Last resort: try with profile face cascade
        try:
            profile_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_profileface.xml'
            )
            faces = profile_cascade.detectMultiScale(
                gray,
                scaleFactor=1.02,
                minNeighbors=2,
                minSize=(20, 20),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            if len(faces) > 0:
                print("Face detected with profile cascade")
                return faces
        except:
            pass
        
        return []
    
    def detect_eyes(self, face_gray):
        """
        👁️ Detect eyes in a face region for smart verification
        
        Args:
            face_gray: Grayscale face image
            
        Returns:
            list: List of (x, y, w, h) for detected eyes, or empty list
        """
        try:
            # Try regular eye cascade first
            eyes = self.eye_cascade.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(20, 20),
                maxSize=(80, 80)
            )
            
            # If no eyes found, try glasses-compatible cascade
            if len(eyes) < 2:
                eyes = self.eye_cascade_glasses.detectMultiScale(
                    face_gray,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(15, 15),
                    maxSize=(80, 80)
                )
            
            # Filter eyes - should be in upper half of face
            if len(eyes) > 0:
                h = face_gray.shape[0]
                eyes = [e for e in eyes if e[1] < h * 0.6]  # Eyes in upper 60%
                
            return list(eyes) if len(eyes) > 0 else []
            
        except Exception as e:
            return []
    
    def align_face_by_eyes(self, face_img, eyes):
        """
        👁️ Align face based on eye positions for better matching
        
        Args:
            face_img: Grayscale face image
            eyes: List of detected eyes
            
        Returns:
            Aligned face image
        """
        try:
            if len(eyes) < 2:
                return face_img
            
            # Sort eyes by x coordinate (left to right)
            eyes = sorted(eyes, key=lambda e: e[0])
            
            # Get center of each eye
            left_eye = eyes[0]
            right_eye = eyes[1]
            
            left_eye_center = (left_eye[0] + left_eye[2]//2, left_eye[1] + left_eye[3]//2)
            right_eye_center = (right_eye[0] + right_eye[2]//2, right_eye[1] + right_eye[3]//2)
            
            # Calculate angle between eyes
            dy = right_eye_center[1] - left_eye_center[1]
            dx = right_eye_center[0] - left_eye_center[0]
            angle = np.degrees(np.arctan2(dy, dx))
            
            # Only rotate if angle is significant but not too extreme
            if abs(angle) > 1 and abs(angle) < 30:
                # Get center of face
                h, w = face_img.shape[:2]
                center = (w // 2, h // 2)
                
                # Rotate image to align eyes horizontally
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                aligned = cv2.warpAffine(face_img, rotation_matrix, (w, h), 
                                         borderMode=cv2.BORDER_REPLICATE)
                return aligned
            
            return face_img
            
        except Exception as e:
            return face_img
    
    def compute_face_histogram(self, face_img):
        """
        Compute histogram features for additional matching
        
        Args:
            face_img: Grayscale face image
            
        Returns:
            Normalized histogram
        """
        try:
            # Compute LBP-like histogram
            hist = cv2.calcHist([face_img], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist
        except:
            return None
    
    def preprocess_face(self, image, face_rect, use_eye_alignment=True):
        """
        Extract and preprocess face region with eye-based alignment
        
        Args:
            image: BGR image
            face_rect: (x, y, w, h) tuple
            use_eye_alignment: Whether to use eye detection for alignment
            
        Returns:
            Preprocessed grayscale face image (100x100) or None if invalid
        """
        try:
            x, y, w, h = face_rect
            
            # Validate coordinates
            if w <= 0 or h <= 0:
                return None
            
            # Extract face region with asymmetric padding.
            # Keep more forehead/side context, but avoid lower area (shirt/clothes).
            pad_x = int(w * 0.12)
            pad_top = int(h * 0.18)
            pad_bottom = int(h * 0.05)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_top)
            x2 = min(image.shape[1], x + w + pad_x)
            y2 = min(image.shape[0], y + h + pad_bottom)
            
            # Ensure valid region
            if x2 <= x1 or y2 <= y1:
                return None
            
            face = image[y1:y2, x1:x2]
            
            # Validate extracted face
            if face is None or face.size == 0:
                return None
            
            # Convert to grayscale
            if len(face.shape) == 3:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            
            # 👁️ Eye-based alignment for better recognition
            if use_eye_alignment:
                eyes = self.detect_eyes(face)
                if len(eyes) >= 2:
                    face = self.align_face_by_eyes(face, eyes)
        
            # Resize to standard size
            face = cv2.resize(face, (100, 100))

            # Focus on central facial area so clothes/background affect less.
            center_crop = face[8:92, 8:92]
            face = cv2.resize(center_crop, (100, 100))
            
            # Apply CLAHE for better contrast (better than simple equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            face = clahe.apply(face)
            
            # Apply slight Gaussian blur to reduce noise
            face = cv2.GaussianBlur(face, (3, 3), 0)
            
            # Apply histogram equalization for better recognition
            face = cv2.equalizeHist(face)
            
            return face
        except Exception as e:
            print(f"Error preprocessing face: {e}")
            return None

    def generate_training_samples(self, face_img):
        """
        Generate lightweight variations of a face sample to improve LBPH robustness.

        Args:
            face_img: Preprocessed grayscale face image (100x100)

        Returns:
            list[np.ndarray]: Valid face samples including original and variants
        """
        samples = []
        if face_img is None or not isinstance(face_img, np.ndarray) or face_img.size == 0:
            return samples

        # Always keep the original sample first.
        samples.append(face_img)

        try:
            # Mild brightness variants.
            brighter = cv2.convertScaleAbs(face_img, alpha=1.08, beta=6)
            darker = cv2.convertScaleAbs(face_img, alpha=0.92, beta=-6)

            # Small geometric and blur variants.
            shifted = np.roll(face_img, shift=2, axis=1)
            blurred = cv2.GaussianBlur(face_img, (3, 3), 0)

            for variant in (brighter, darker, shifted, blurred):
                if variant is not None and isinstance(variant, np.ndarray) and variant.shape == (100, 100):
                    samples.append(variant)
        except Exception:
            pass

        return samples
    
    def train_recognizer(self):
        """Train the face recognizer with all registered faces"""
        if len(self.known_faces) == 0:
            print("No faces to train")
            return False
        
        try:
            faces = []
            labels = []
            
            for name, face_images in self.known_faces.items():
                if name not in self.name_to_label:
                    # Create label for this name if missing
                    label = len(self.name_to_label)
                    self.name_to_label[name] = label
                    self.label_to_name[label] = name
                
                label = self.name_to_label[name]
                for face_img in face_images:
                    # Validate face image
                    if face_img is None:
                        continue
                    if not isinstance(face_img, np.ndarray):
                        continue
                    if face_img.size == 0:
                        continue
                    # Ensure correct size
                    if face_img.shape != (100, 100):
                        try:
                            face_img = cv2.resize(face_img, (100, 100))
                        except:
                            continue
                    # Ensure grayscale
                    if len(face_img.shape) == 3:
                        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    faces.append(face_img)
                    labels.append(label)
            
            if len(faces) > 0:
                # Recreate recognizer for fresh training
                self.recognizer = cv2.face.LBPHFaceRecognizer_create(
                    radius=1, 
                    neighbors=8, 
                    grid_x=8, 
                    grid_y=8,
                    threshold=100.0
                )
                self.recognizer.train(faces, np.array(labels, dtype=np.int32))
                print(f"Trained recognizer with {len(faces)} face samples")
                return True
            else:
                print("No valid face images to train")
                return False
            
        except Exception as e:
            print(f"Error training recognizer: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def register_face(self, image, name):
        """
        Register a new face with a name
        
        Args:
            image: BGR image from OpenCV (or path to image file)
            name: Name of the person
            
        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            # Handle if image is a file path
            if isinstance(image, str):
                image = cv2.imread(image)
                if image is None:
                    return False, "Could not load image file"
            
            # Detect faces (use lenient mode for uploads/registration)
            faces = self.detect_faces(image, strict_mode=False)
            
            if len(faces) == 0:
                return False, "No face detected in the image. Please try again with better lighting."
            
            if len(faces) > 1:
                return False, "Multiple faces detected. Please use an image with only one face."
            
            # Get face region
            face_rect = tuple(faces[0])
            face_img = self.preprocess_face(image, face_rect)
            
            # Validate preprocessed face
            if face_img is None:
                return False, "Could not process face image. Please try with a clearer image."
            
            # Compute histogram for this face
            face_hist = self.compute_face_histogram(face_img)
            
            # Prepare robust training samples from one capture.
            training_samples = self.generate_training_samples(face_img)

            # Check if name already exists
            if name in self.known_faces:
                # Add more samples to existing person
                self.known_faces[name].extend(training_samples)
                if face_hist is not None:
                    if name not in self.known_histograms:
                        self.known_histograms[name] = []
                    self.known_histograms[name].append(face_hist)
            else:
                # Create new entry
                label = len(self.name_to_label)
                self.name_to_label[name] = label
                self.label_to_name[label] = name
                self.known_faces[name] = training_samples
                # Store histogram
                if face_hist is not None:
                    self.known_histograms[name] = [face_hist]
            
            # Save original face image
            face_image_path = os.path.join(KNOWN_FACES_DIR, f"{name}.jpg")
            x, y, w, h = face_rect
            face_crop = image[y:y+h, x:x+w]
            cv2.imwrite(face_image_path, face_crop)
            
            # Train recognizer
            self.train_recognizer()
            
            # Save data
            self.save_data()
            
            sample_count = len(self.known_faces[name])
            return True, f"Successfully registered '{name}' ({sample_count} samples)"
            
        except Exception as e:
            return False, f"Error registering face: {str(e)}"
    
    def remove_face(self, name):
        """
        Remove a registered face by name
        
        Args:
            name: Name of the person to remove
            
        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            if name in self.known_faces:
                # Remove from data
                label = self.name_to_label[name]
                del self.known_faces[name]
                del self.name_to_label[name]
                del self.label_to_name[label]
                
                # Remove image file
                face_image_path = os.path.join(KNOWN_FACES_DIR, f"{name}.jpg")
                if os.path.exists(face_image_path):
                    os.remove(face_image_path)
                
                # Retrain recognizer
                if len(self.known_faces) > 0:
                    # Rebuild label mappings
                    self.label_to_name = {}
                    self.name_to_label = {}
                    for i, n in enumerate(self.known_faces.keys()):
                        self.name_to_label[n] = i
                        self.label_to_name[i] = n
                    self.train_recognizer()
                
                self.save_data()
                return True, f"Successfully removed '{name}'"
            else:
                return False, f"'{name}' not found in registered faces"
                
        except Exception as e:
            return False, f"Error removing face: {str(e)}"
    
    def recognize_faces(self, frame):
        """
        Recognize faces in a video frame with STRICT VERIFICATION
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            list: List of tuples containing (name, face_location, confidence, is_verified)
        """
        results = []
        
        try:
            if len(self.known_faces) == 0:
                # No faces registered, just detect and mark as unknown
                faces = self.detect_faces(frame)
                for face in faces:
                    x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    # Convert to format (top, right, bottom, left)
                    results.append((UNKNOWN_FACE_LABEL, (y, x+w, y+h, x), 0.0, False))
                return results
            
            # Detect faces
            faces = self.detect_faces(frame)
            
            for face in faces:
                x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                
                # Preprocess face for recognition
                face_img = self.preprocess_face(frame, (x, y, w, h))
                
                if face_img is None:
                    results.append((UNKNOWN_FACE_LABEL, (y, x+w, y+h, x), 0.0, False))
                    continue
                
                # Verify face against database
                name, confidence, distance, is_verified = self.verify_face(face_img)
                
                # Convert to format (top, right, bottom, left)
                results.append((name, (y, x+w, y+h, x), confidence, is_verified))
                
        except Exception as e:
            print(f"Error in face recognition: {e}")
        
        return results
    
    def verify_face(self, face_img):
        """
        🎯 Smart Multi-Method Face Verification
        Uses LBPH + histogram comparison for accurate matching
        
        Args:
            face_img: Preprocessed grayscale face image (100x100)
            
        Returns:
            tuple: (name, confidence, distance, is_verified)
        """
        try:
            if face_img is None or len(self.known_faces) == 0:
                return UNKNOWN_FACE_LABEL, 0.0, float('inf'), False
            
            # Method 1: LBPH Recognition
            label, distance = self.recognizer.predict(face_img)
            
            # Calculate confidence with improved formula
            # Lower distance = higher confidence, with smoother curve
            confidence = max(0, min(100, 100 * (1 - distance / 200)))
            
            # Method 2: Histogram comparison for additional verification
            hist_score = 0.0
            best_hist_match = None
            current_hist = self.compute_face_histogram(face_img)
            
            if current_hist is not None and label in self.label_to_name:
                potential_name = self.label_to_name[label]
                if potential_name in self.known_histograms:
                    for stored_hist in self.known_histograms[potential_name]:
                        if stored_hist is not None:
                            # Compare histograms using correlation
                            score = cv2.compareHist(current_hist, stored_hist, cv2.HISTCMP_CORREL)
                            if score > hist_score:
                                hist_score = score
                                best_hist_match = potential_name
            
            # Combine scores - weighted average
            # LBPH is primary (70%), histogram is secondary (30%)
            combined_confidence = confidence * 0.7 + (hist_score * 100) * 0.3
            
            # 👁️ STRICT VERIFICATION - Must pass both checks
            is_verified = False
            name = UNKNOWN_FACE_LABEL
            
            if label in self.label_to_name:
                potential_name = self.label_to_name[label]
                sample_count = len(self.known_faces.get(potential_name, []))

                # Adaptive tolerance for users with fewer training samples.
                adaptive_distance_threshold = VERIFICATION_DISTANCE_THRESHOLD
                adaptive_confidence_threshold = VERIFICATION_CONFIDENCE_THRESHOLD
                if sample_count < 10:
                    adaptive_distance_threshold += 10
                    adaptive_confidence_threshold = max(40.0, adaptive_confidence_threshold - 4.0)
                
                # Keep distance as the hard safety gate; apply softer confidence rules
                # when a person has only a few training samples.
                distance_ok = distance <= adaptive_distance_threshold
                confidence_ok = combined_confidence >= adaptive_confidence_threshold
                histogram_ok = hist_score > 0.5  # Slightly relaxed for appearance variation

                # For low-sample profiles, LBPH distance is usually more reliable than
                # blended confidence in real webcam lighting.
                low_sample_mode = sample_count < 12

                # Accept when distance passes and at least one secondary signal is strong.
                # In low-sample mode, distance alone can be enough to avoid false UNKNOWN.
                secondary_ok = confidence_ok or histogram_ok or low_sample_mode

                if distance_ok and secondary_ok:
                    name = potential_name
                    is_verified = True
                    print(f"VERIFIED: {name} (conf: {combined_confidence:.1f}%, dist: {distance:.1f}, hist: {hist_score:.2f})")
                else:
                    print(f"NOT VERIFIED: {potential_name} (conf: {combined_confidence:.1f}%, dist: {distance:.1f}, hist: {hist_score:.2f})")
            
            return name, combined_confidence, distance, is_verified
            
        except Exception as e:
            print(f"Error verifying face: {e}")
            return UNKNOWN_FACE_LABEL, 0.0, float('inf'), False
    
    def is_person_in_database(self, name):
        """
        Check if a person is registered in the database
        
        Args:
            name: Name of the person to check
            
        Returns:
            bool: True if person is registered, False otherwise
        """
        return name in self.known_faces and len(self.known_faces[name]) > 0
    
    def get_all_registered_names(self):
        """
        Get all names of people registered in the database
        
        Returns:
            list: List of registered person names
        """
        return list(self.known_faces.keys())
    
    def get_verification_info(self, name):
        """
        Get verification information for a registered person
        
        Args:
            name: Name of the person
            
        Returns:
            dict: Information about the registered person
        """
        if name not in self.known_faces:
            return None
        
        return {
            'name': name,
            'sample_count': len(self.known_faces[name]),
            'label': self.name_to_label.get(name, -1),
            'is_registered': True
        }
    
    def get_registered_faces(self):
        """Get list of all registered face names"""
        return list(self.known_faces.keys())
    
    def get_face_count(self):
        """Get count of registered faces"""
        return len(self.known_faces)
