

import mediapipe as mp
import numpy as np

class FaceLandmarkExtractor:
    """ Google's MediaPipe library- to handleHandles facial landmark detection"""
    
    def __init__(self, confidence=0.5):
        """
        Setup MediaPipe face mesh
        confidence: detection confidence threshold
        """
        self.confidence = confidence
        
        # Import MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = None
        
        self.setup_detector()
    
    def setup_detector(self):
        """Initialize the face landmark detector"""
        try:
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=self.confidence
            )
            print("Face landmark detector ready")
        except Exception as e:
            print(f"Error setting up detector: {e}")
    
    def extract_landmarks(self, image):
        """
        Get facial landmarks from image
        Returns 1434 features (478 points * 3 x y z coordinates)
        """
        if self.face_mesh is None:
            print("Detector not initialized")
            return None
        
        # Process image
        results = self.face_mesh.process(image)
        
        # Check if face found
        if not results.multi_face_landmarks:
            print("No face detected")
            return None
        
        # Extract landmarks
        landmarks_list = []
        face_landmarks = results.multi_face_landmarks[0]  # First face
        
        for landmark in face_landmarks.landmark:
            # Get x, y, z coordinates
            landmarks_list.append(landmark.x)
            landmarks_list.append(landmark.y)
            landmarks_list.append(landmark.z)
        
        # Should have 478 points * 3 = 1434 values
        num_points = len(landmarks_list)
        
        if num_points != 1434:
            # Fix length if needed
            if num_points < 1434:
                # Add zeros if missing
                landmarks_list.extend([0.0] * (1434 - num_points))
            else:
                # Trim if too many
                landmarks_list = landmarks_list[:1434]
        
        return np.array(landmarks_list)
    
    def process_images(self, images):
     
        all_landmarks = []
        failed_indices = []
        
        print(f"Extracting landmarks from {len(images)} images...")
        
        for i, img in enumerate(images):
            if i % 100 == 0:
                print(f"  Processing image {i}/{len(images)}")
            
            landmarks = self.extract_landmarks(img)
            
            if landmarks is not None:
                all_landmarks.append(landmarks)
            else:
                failed_indices.append(i)
        
        print(f"Extracted landmarks from {len(all_landmarks)} images")
        print(f"Failed on {len(failed_indices)} images")
        
        return np.array(all_landmarks), failed_indices