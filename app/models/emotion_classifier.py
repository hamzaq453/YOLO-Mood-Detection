"""
Emotion Classification Model
Handles emotion classification from face images
"""

import numpy as np
import cv2
import logging
from typing import Dict
import asyncio
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from config import EMOTION_LABELS, FACE_SIZE

logger = logging.getLogger(__name__)

class EmotionClassifier:
    """CNN-based emotion classifier"""
    
    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path or "models/emotion_classifier.h5"
        self.loaded = False
        self.input_size = FACE_SIZE
    
    async def load_model(self):
        """Load emotion classification model"""
        try:
            logger.info("Loading emotion classification model...")
            
            model_file = Path(self.model_path)
            if model_file.exists():
                # Load pre-trained model
                self.model = keras.models.load_model(self.model_path)
                logger.info(f"Loaded emotion model from {self.model_path}")
            else:
                # Create a simple CNN model for emotion classification
                # This will be trained on the FER2013 dataset
                self.model = self._create_model()
                logger.info("Created new emotion classification model")
            
            self.loaded = True
            logger.info("Emotion classification model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load emotion model: {e}")
            raise
    
    def _create_model(self):
        """Create a simple CNN model for emotion classification"""
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.input_size, 1)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(128, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(len(EMOTION_LABELS), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    async def classify_emotion(self, face_image: np.ndarray) -> Dict:
        """
        Classify emotion from face image
        Args:
            face_image: Preprocessed face image (grayscale, normalized)
        Returns:
            Dict with emotion and confidence
        """
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Ensure image is the correct size and format
            if face_image.shape[:2] != self.input_size:
                face_image = cv2.resize(face_image, self.input_size)
            
            # Ensure we have the right shape: (height, width, channels)
            if len(face_image.shape) == 2:
                # Grayscale image: add channel dimension
                face_image = np.expand_dims(face_image, axis=-1)
            
            # Add batch dimension: (batch, height, width, channels)
            face_image = np.expand_dims(face_image, axis=0)
            
            # Normalize to [0, 1]
            face_image = face_image.astype(np.float32) / 255.0
            
            # Make prediction
            predictions = self.model.predict(face_image, verbose=0)
            
            # Get the predicted emotion
            emotion_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][emotion_idx])
            emotion = EMOTION_LABELS.get(emotion_idx, "Unknown")
            
            # Apply confidence threshold - if confidence is too low, mark as uncertain
            min_confidence = 0.3  # Minimum confidence threshold
            if confidence < min_confidence:
                emotion = "Uncertain"
                confidence = 0.0
            
            logger.debug(f"Predicted emotion: {emotion} (confidence: {confidence:.3f})")
            logger.debug(f"All predictions: {predictions[0]}")
            
            return {
                "emotion": emotion,
                "confidence": confidence,
                "all_predictions": {
                    EMOTION_LABELS[i]: float(predictions[0][i]) 
                    for i in range(len(EMOTION_LABELS))
                }
            }
            
        except Exception as e:
            logger.error(f"Error classifying emotion: {e}")
            return {
                "emotion": "Unknown",
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def train_model(self, train_data, validation_data=None):
        """Train the emotion classification model"""
        if not self.loaded:
            await self.load_model()
        
        try:
            logger.info("Starting model training...")
            
            # This would be implemented with actual training data
            # For now, we'll just save the model structure
            self.model.save(self.model_path)
            logger.info(f"Model saved to {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    async def cleanup(self):
        """Cleanup model resources"""
        try:
            if self.model:
                del self.model
                self.model = None
            self.loaded = False
            logger.info("Emotion classification model cleaned up")
        except Exception as e:
            logger.error(f"Error cleaning up emotion model: {e}")
