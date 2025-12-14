"""
Image preprocessing utilities for mood detection
"""

import cv2
import numpy as np
import logging
from typing import Tuple
from config import FACE_SIZE

logger = logging.getLogger(__name__)

def preprocess_face_image(face_image: np.ndarray, target_size: Tuple[int, int] = FACE_SIZE) -> np.ndarray:
    """
    Preprocess face image for emotion classification
    
    Args:
        face_image: Input face image (BGR format from OpenCV)
        target_size: Target size for the face image
        
    Returns:
        Preprocessed grayscale face image with shape (height, width)
    """
    try:
        # Convert BGR to grayscale
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image
        
        # Resize to target size
        resized = cv2.resize(gray, target_size)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(resized, (3, 3), 0)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        
        # Apply additional contrast enhancement
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=10)
        
        # Return as float32 but don't normalize here (will be done in classifier)
        normalized = enhanced.astype(np.float32)
        
        return normalized
        
    except Exception as e:
        logger.error(f"Error preprocessing face image: {e}")
        # Return a default processed image
        return np.zeros(target_size, dtype=np.float32)

def enhance_face_image(face_image: np.ndarray) -> np.ndarray:
    """
    Enhance face image quality for better emotion detection
    
    Args:
        face_image: Input face image
        
    Returns:
        Enhanced face image
    """
    try:
        # Convert to grayscale if needed
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        
        return enhanced
        
    except Exception as e:
        logger.error(f"Error enhancing face image: {e}")
        return face_image

def detect_face_landmarks(face_image: np.ndarray) -> np.ndarray:
    """
    Detect facial landmarks (optional enhancement)
    
    Args:
        face_image: Input face image
        
    Returns:
        Array of facial landmark points
    """
    try:
        # This would use dlib or MediaPipe for landmark detection
        # For now, return empty array as placeholder
        return np.array([])
        
    except Exception as e:
        logger.error(f"Error detecting landmarks: {e}")
        return np.array([])

def normalize_face_orientation(face_image: np.ndarray, landmarks: np.ndarray = None) -> np.ndarray:
    """
    Normalize face orientation based on landmarks
    
    Args:
        face_image: Input face image
        landmarks: Facial landmarks (optional)
        
    Returns:
        Orientation-normalized face image
    """
    try:
        # This would implement face alignment based on landmarks
        # For now, return the original image
        return face_image
        
    except Exception as e:
        logger.error(f"Error normalizing face orientation: {e}")
        return face_image

def augment_face_image(face_image: np.ndarray) -> list:
    """
    Generate augmented versions of face image for training
    
    Args:
        face_image: Input face image
        
    Returns:
        List of augmented face images
    """
    try:
        augmented_images = [face_image]
        
        # Horizontal flip
        flipped = cv2.flip(face_image, 1)
        augmented_images.append(flipped)
        
        # Rotation (small angles)
        for angle in [-5, 5]:
            h, w = face_image.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(face_image, rotation_matrix, (w, h))
            augmented_images.append(rotated)
        
        return augmented_images
        
    except Exception as e:
        logger.error(f"Error augmenting face image: {e}")
        return [face_image]
