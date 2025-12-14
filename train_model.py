"""
Training script for emotion classification model
Trains a CNN model on the FER2013 dataset
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import matplotlib.pyplot as plt
import os
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmotionModelTrainer:
    """Trainer for emotion classification model"""
    
    def __init__(self, data_path: str = "data/processed"):
        self.data_path = data_path
        self.model = None
        self.history = None
        
    def load_data(self):
        """Load preprocessed data"""
        try:
            logger.info("Loading preprocessed data...")
            
            X_train = np.load(f"{self.data_path}/X_train.npy")
            y_train = np.load(f"{self.data_path}/y_train.npy")
            X_val = np.load(f"{self.data_path}/X_val.npy")
            y_val = np.load(f"{self.data_path}/y_val.npy")
            X_test = np.load(f"{self.data_path}/X_test.npy")
            y_test = np.load(f"{self.data_path}/y_test.npy")
            
            logger.info(f"Train set: {X_train.shape}")
            logger.info(f"Validation set: {X_val.shape}")
            logger.info(f"Test set: {X_test.shape}")
            
            return (X_train, y_train), (X_val, y_val), (X_test, y_test)
            
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return None
    
    def create_model(self, input_shape=(48, 48, 1), num_classes=7):
        """Create CNN model for emotion classification"""
        logger.info("Creating CNN model...")
        
        model = keras.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fully connected layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        logger.info("Model created successfully")
        return model
    
    def create_callbacks(self, model_save_path: str = "models/emotion_classifier.h5"):
        """Create training callbacks"""
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        
        callbacks_list = [
            # Model checkpoint
            callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV logger
            callbacks.CSVLogger('training_log.csv')
        ]
        
        return callbacks_list
    
    def train_model(self, epochs=100, batch_size=32):
        """Train the emotion classification model"""
        # Load data
        data = self.load_data()
        if data is None:
            return False
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = data
        
        # Create model
        self.model = self.create_model()
        
        # Print model summary
        self.model.summary()
        
        # Create callbacks
        callbacks_list = self.create_callbacks()
        
        # Train model
        logger.info("Starting training...")
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        logger.info("Training completed!")
        
        # Evaluate on test set
        test_loss, test_acc, test_top_k = self.model.evaluate(X_test, y_test, verbose=1)
        logger.info(f"Test accuracy: {test_acc:.4f}")
        logger.info(f"Test top-3 accuracy: {test_top_k:.4f}")
        
        return True
    
    def plot_training_history(self, save_path: str = "training_history.png"):
        """Plot training history"""
        if self.history is None:
            logger.error("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training history plot saved to {save_path}")
    
    def evaluate_model(self):
        """Evaluate model performance"""
        if self.model is None:
            logger.error("Model not trained")
            return
        
        # Load test data
        data = self.load_data()
        if data is None:
            return
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = data
        
        # Make predictions
        predictions = self.model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_test, axis=1)
        
        # Calculate accuracy
        accuracy = np.mean(predicted_classes == true_classes)
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix, classification_report
        
        cm = confusion_matrix(true_classes, predicted_classes)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=emotion_labels, yticklabels=emotion_labels)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Classification report
        report = classification_report(true_classes, predicted_classes, 
                                     target_names=emotion_labels)
        logger.info("Classification Report:")
        logger.info(report)
        
        return accuracy, cm

def main():
    """Main training function"""
    trainer = EmotionModelTrainer()
    
    # Train model
    if trainer.train_model(epochs=50):
        # Plot training history
        trainer.plot_training_history()
        
        # Evaluate model
        trainer.evaluate_model()
        
        logger.info("Training completed successfully!")
    else:
        logger.error("Training failed!")

if __name__ == "__main__":
    main()
