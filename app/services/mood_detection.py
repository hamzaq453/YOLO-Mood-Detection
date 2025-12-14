"""
Mood Detection Service
Main service for processing mood detection requests
"""

import asyncio
import logging
import cv2
import numpy as np
from PIL import Image
import io
from typing import Dict, List, Optional, Tuple
import time

from app.models.yolo_detector import YOLOFaceDetector
from app.models.emotion_classifier import EmotionClassifier
from app.utils.preprocessing import preprocess_face_image
from config import EMOTION_LABELS, CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)

class MoodDetectionService:
    """Main service for mood detection using YOLO and emotion classification"""
    
    def __init__(self):
        self.yolo_detector = None
        self.emotion_classifier = None
        self.initialized = False
        
    async def initialize(self):
        """Initialize the mood detection service"""
        try:
            logger.info("Initializing Mood Detection Service...")
            
            # Initialize YOLO face detector
            self.yolo_detector = YOLOFaceDetector()
            await self.yolo_detector.load_model()
            
            # Initialize emotion classifier
            self.emotion_classifier = EmotionClassifier()
            await self.emotion_classifier.load_model()
            
            self.initialized = True
            logger.info("Mood Detection Service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Mood Detection Service: {e}")
            raise
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            if self.yolo_detector:
                await self.yolo_detector.cleanup()
            if self.emotion_classifier:
                await self.emotion_classifier.cleanup()
            logger.info("Mood Detection Service cleaned up")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    async def detect_mood_from_bytes(self, image_bytes: bytes) -> Dict:
        """Detect mood from image bytes (for WebSocket)"""
        try:
            start_time = time.time()
            
            # Convert bytes to OpenCV image
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {"error": "Invalid image data"}
            
            # Detect faces and emotions
            result = await self._process_image(image)
            result["processing_time"] = time.time() - start_time
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing image bytes: {e}")
            return {"error": str(e)}
    
    async def detect_mood_from_image(self, image: np.ndarray) -> Dict:
        """Detect mood from OpenCV image"""
        try:
            start_time = time.time()
            
            result = await self._process_image(image)
            result["processing_time"] = time.time() - start_time
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            return {"error": str(e)}
    
    async def _process_image(self, image: np.ndarray) -> Dict:
        """Process image to detect faces and emotions"""
        if not self.initialized:
            return {"error": "Service not initialized"}
        
        try:
            # Detect faces using YOLO
            faces = await self.yolo_detector.detect_faces(image)
            
            if not faces:
                return {
                    "faces": [],
                    "total_faces": 0,
                    "message": "No faces detected"
                }
            
            # Process each detected face
            face_results = []
            for face in faces:
                # Extract face region
                x1, y1, x2, y2, confidence = face
                
                # Crop face from image
                face_crop = image[y1:y2, x1:x2]
                
                # Preprocess face for emotion classification
                processed_face = preprocess_face_image(face_crop)
                
                # Classify emotion
                emotion_result = await self.emotion_classifier.classify_emotion(processed_face)
                
                face_results.append({
                    "bounding_box": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(confidence),
                    "emotion": emotion_result["emotion"],
                    "emotion_confidence": emotion_result["confidence"]
                })
            
            return {
                "faces": face_results,
                "total_faces": len(face_results),
                "message": f"Detected {len(face_results)} face(s)"
            }
            
        except Exception as e:
            logger.error(f"Error in _process_image: {e}")
            return {"error": str(e)}
    
    async def get_service_status(self) -> Dict:
        """Get current service status"""
        return {
            "initialized": self.initialized,
            "yolo_loaded": self.yolo_detector is not None,
            "emotion_classifier_loaded": self.emotion_classifier is not None,
            "available_emotions": list(EMOTION_LABELS.values())
        }
