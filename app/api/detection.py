"""
Mood detection API endpoints
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import List, Optional
import logging
import io
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)
router = APIRouter()

class MoodDetectionResponse(BaseModel):
    emotion: str
    confidence: float
    bounding_box: Optional[List[int]] = None
    processing_time: float

class BatchDetectionResponse(BaseModel):
    detections: List[MoodDetectionResponse]
    total_faces: int
    processing_time: float

@router.post("/detect-mood", response_model=MoodDetectionResponse)
async def detect_mood_from_image(file: UploadFile = File(...)):
    """
    Detect mood from a single uploaded image
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image data
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # TODO: Implement actual mood detection
        # For now, return a placeholder response
        return MoodDetectionResponse(
            emotion="Happy",
            confidence=0.85,
            bounding_box=[100, 100, 200, 200],
            processing_time=0.1
        )
        
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@router.post("/detect-mood-batch", response_model=BatchDetectionResponse)
async def detect_mood_batch(files: List[UploadFile] = File(...)):
    """
    Detect mood from multiple uploaded images
    """
    try:
        if len(files) > 10:  # Limit batch size
            raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
        
        detections = []
        
        for file in files:
            if not file.content_type.startswith('image/'):
                continue  # Skip non-image files
            
            # Process each image
            image_data = await file.read()
            image = Image.open(io.BytesIO(image_data))
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # TODO: Implement actual mood detection
            detections.append(MoodDetectionResponse(
                emotion="Neutral",
                confidence=0.75,
                bounding_box=[50, 50, 150, 150],
                processing_time=0.05
            ))
        
        return BatchDetectionResponse(
            detections=detections,
            total_faces=len(detections),
            processing_time=0.2
        )
        
    except Exception as e:
        logger.error(f"Error processing batch: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing batch: {str(e)}")

@router.get("/emotion-labels")
async def get_emotion_labels():
    """
    Get available emotion labels
    """
    from config import EMOTION_LABELS
    return {"emotions": EMOTION_LABELS}

@router.get("/camera-status")
async def check_camera_status():
    """
    Check if camera is available
    """
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            return {
                "camera_available": True,
                "camera_working": ret
            }
        else:
            return {
                "camera_available": False,
                "camera_working": False
            }
    except Exception as e:
        logger.error(f"Error checking camera: {e}")
        return {
            "camera_available": False,
            "camera_working": False,
            "error": str(e)
        }
