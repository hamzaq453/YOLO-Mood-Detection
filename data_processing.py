"""
Data processing script for FER2013 dataset
Prepares the dataset for training the emotion classification model
"""

import pandas as pd
import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FER2013Processor:
    """Process FER2013 dataset for emotion classification training"""
    
    def __init__(self, dataset_path: str = r"C:\Users\MMT\fer2013\fer2013\fer2013.csv"):
        self.dataset_path = dataset_path
        self.data = None
        self.emotion_labels = {
            0: "Angry",
            1: "Disgust", 
            2: "Fear",
            3: "Happy",
            4: "Sad",
            5: "Surprise",
            6: "Neutral"
        }
        
    def load_dataset(self):
        """Load the FER2013 dataset"""
        try:
            logger.info("Loading FER2013 dataset...")
            self.data = pd.read_csv(self.dataset_path)
            logger.info(f"Dataset loaded: {self.data.shape[0]} samples")
            return True
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            return False
    
    def explore_dataset(self):
        """Explore dataset characteristics"""
        if self.data is None:
            logger.error("Dataset not loaded")
            return
        
        logger.info("Dataset Info:")
        logger.info(f"Shape: {self.data.shape}")
        logger.info(f"Columns: {self.data.columns.tolist()}")
        
        # Check emotion distribution
        emotion_counts = self.data['emotion'].value_counts().sort_index()
        logger.info("\nEmotion Distribution:")
        for emotion_id, count in emotion_counts.items():
            emotion_name = self.emotion_labels.get(emotion_id, "Unknown")
            logger.info(f"{emotion_name} ({emotion_id}): {count} samples")
        
        # Check usage distribution
        usage_counts = self.data['Usage'].value_counts()
        logger.info(f"\nUsage Distribution:")
        for usage, count in usage_counts.items():
            logger.info(f"{usage}: {count} samples")
        
        return emotion_counts, usage_counts
    
    def visualize_dataset(self, save_path: str = "data/visualizations"):
        """Create visualizations of the dataset"""
        if self.data is None:
            logger.error("Dataset not loaded")
            return
        
        os.makedirs(save_path, exist_ok=True)
        
        # Emotion distribution plot
        plt.figure(figsize=(12, 6))
        emotion_counts = self.data['emotion'].value_counts().sort_index()
        emotion_names = [self.emotion_labels[i] for i in emotion_counts.index]
        
        plt.subplot(1, 2, 1)
        plt.bar(emotion_names, emotion_counts.values)
        plt.title('Emotion Distribution')
        plt.xlabel('Emotion')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        # Usage distribution plot
        plt.subplot(1, 2, 2)
        usage_counts = self.data['Usage'].value_counts()
        plt.pie(usage_counts.values, labels=usage_counts.index, autopct='%1.1f%%')
        plt.title('Dataset Split')
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/dataset_overview.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Sample images for each emotion
        self._plot_sample_images(save_path)
        
        logger.info(f"Visualizations saved to {save_path}")
    
    def _plot_sample_images(self, save_path: str):
        """Plot sample images for each emotion"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for emotion_id in range(7):
            # Get a sample image for this emotion
            sample = self.data[self.data['emotion'] == emotion_id].iloc[0]
            
            # Convert pixels to image
            pixels = np.array(sample['pixels'].split(), dtype=np.uint8)
            image = pixels.reshape(48, 48)
            
            # Plot
            axes[emotion_id].imshow(image, cmap='gray')
            axes[emotion_id].set_title(f"{self.emotion_labels[emotion_id]} ({emotion_id})")
            axes[emotion_id].axis('off')
        
        # Remove the last subplot
        fig.delaxes(axes[7])
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/sample_images.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def preprocess_data(self):
        """Preprocess the dataset for training"""
        if self.data is None:
            logger.error("Dataset not loaded")
            return None
        
        logger.info("Preprocessing dataset...")
        
        # Convert pixels to images
        images = []
        labels = []
        
        for _, row in self.data.iterrows():
            # Convert pixel string to numpy array
            pixels = np.array(row['pixels'].split(), dtype=np.uint8)
            image = pixels.reshape(48, 48)
            
            # Normalize to [0, 1]
            image = image.astype(np.float32) / 255.0
            
            images.append(image)
            labels.append(row['emotion'])
        
        images = np.array(images)
        labels = np.array(labels)
        
        # Add channel dimension for CNN
        images = np.expand_dims(images, axis=-1)
        
        logger.info(f"Preprocessed data shape: {images.shape}")
        logger.info(f"Labels shape: {labels.shape}")
        
        return images, labels
    
    def split_dataset(self, images, labels, test_size=0.2, val_size=0.1):
        """Split dataset into train, validation, and test sets"""
        logger.info("Splitting dataset...")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        # Convert labels to categorical
        y_train_cat = to_categorical(y_train, num_classes=7)
        y_val_cat = to_categorical(y_val, num_classes=7)
        y_test_cat = to_categorical(y_test, num_classes=7)
        
        logger.info(f"Train set: {X_train.shape[0]} samples")
        logger.info(f"Validation set: {X_val.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")
        
        return (X_train, y_train_cat), (X_val, y_val_cat), (X_test, y_test_cat)
    
    def save_processed_data(self, data_splits, save_path: str = "data/processed"):
        """Save processed data splits"""
        os.makedirs(save_path, exist_ok=True)
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_splits
        
        # Save as numpy arrays
        np.save(f"{save_path}/X_train.npy", X_train)
        np.save(f"{save_path}/y_train.npy", y_train)
        np.save(f"{save_path}/X_val.npy", X_val)
        np.save(f"{save_path}/y_val.npy", y_val)
        np.save(f"{save_path}/X_test.npy", X_test)
        np.save(f"{save_path}/y_test.npy", y_test)
        
        logger.info(f"Processed data saved to {save_path}")
    
    def create_data_generators(self, data_splits, batch_size=32):
        """Create data generators with augmentation"""
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_splits
        
        # Data augmentation for training
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        # No augmentation for validation and test
        val_datagen = keras.preprocessing.image.ImageDataGenerator()
        
        train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
        val_generator = val_datagen.flow(X_val, y_val, batch_size=batch_size)
        
        return train_generator, val_generator

def main():
    """Main processing function"""
    processor = FER2013Processor()
    
    # Load and explore dataset
    if not processor.load_dataset():
        return
    
    processor.explore_dataset()
    processor.visualize_dataset()
    
    # Preprocess data
    images, labels = processor.preprocess_data()
    if images is None:
        return
    
    # Split dataset
    data_splits = processor.split_dataset(images, labels)
    
    # Save processed data
    processor.save_processed_data(data_splits)
    
    logger.info("Dataset processing completed successfully!")

if __name__ == "__main__":
    main()
