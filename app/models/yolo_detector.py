"""
YOLO Face Detection Model
Handles face detection using YOLO
"""

import cv2
import numpy as np
from ultralytics import YOLO
import logging
from typing import List, Tuple
import asyncio
from pathlib import Path

logger = logging.getLogger(__name__)

class YOLOFaceDetector:
    """YOLO-based face detector"""
    
    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path or "models/yolo_face_detection.pt"
        self.confidence_threshold = 0.5
        self.loaded = False
    
    async def load_model(self):
        """Load YOLO model for face detection"""
        try:
            logger.info("Loading YOLO face detection model...")
            
            # Check if custom model exists, otherwise use pre-trained YOLOv8
            model_file = Path(self.model_path)
            if model_file.exists():
                self.model = YOLO(self.model_path)
                logger.info(f"Loaded custom YOLO model from {self.model_path}")
            else:
                # Use pre-trained YOLOv8n model (will detect faces as 'person' class)
                self.model = YOLO('yolov8n.pt')
                logger.info("Loaded pre-trained YOLOv8n model")
            
            self.loaded = True
            logger.info("YOLO model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    async def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect faces in image
        Returns list of (x1, y1, x2, y2, confidence) tuples
        """
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Run YOLO inference
            results = self.model(image, conf=self.confidence_threshold)
            
            faces = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        
                        # Filter for person class (class 0) - we'll treat this as face detection
                        # In a real implementation, you'd want a face-specific YOLO model
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        if class_id == 0 and confidence >= self.confidence_threshold:  # Person class
                            faces.append((int(x1), int(y1), int(x2), int(y2), float(confidence)))
            
            logger.debug(f"Detected {len(faces)} faces")
            return faces
            
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    async def cleanup(self):
        """Cleanup model resources"""
        try:
            if self.model:
                del self.model
                self.model = None
            self.loaded = False
            logger.info("YOLO model cleaned up")
        except Exception as e:
            logger.error(f"Error cleaning up YOLO model: {e}")
    
    def set_confidence_threshold(self, threshold: float):
        """Set confidence threshold for face detection"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        logger.info(f"Confidence threshold set to {self.confidence_threshold}")
