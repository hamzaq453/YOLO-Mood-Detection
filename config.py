# Mood Detection API Configuration

# Server Configuration
HOST = "localhost"
PORT = 8001
DEBUG = True

# Model Configuration
YOLO_MODEL_PATH = "models/yolo_face_detection.pt"
EMOTION_MODEL_PATH = "models/emotion_classifier.h5"
CONFIDENCE_THRESHOLD = 0.5
FACE_SIZE = (48, 48)

# Camera Configuration
CAMERA_INDEX = 0  # Default camera index
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# Emotion Labels (FER2013 dataset mapping)
EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust", 
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# API Configuration
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]
CORS_ORIGINS = ["*"]

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
