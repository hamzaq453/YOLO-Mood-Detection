# 🎭 Mood Detection API

A real-time mood detection system using FastAPI, YOLO, and deep learning for facial expression recognition. This application captures facial expressions from your laptop's camera and predicts emotional states such as happy, sad, angry, or neutral.

## ✨ Features

- **Real-time Mood Detection**: Live camera feed with instant emotion analysis
- **YOLO Face Detection**: Accurate face detection using YOLOv8
- **Deep Learning Classification**: CNN-based emotion recognition trained on FER2013 dataset
- **Web Interface**: Beautiful, responsive web UI for real-time interaction
- **WebSocket Support**: Low-latency real-time communication
- **RESTful API**: Complete API endpoints for integration

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Webcam/Camera access
- Windows/Linux/macOS

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd mood-detection-api
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset** (if not already done)
   ```bash
   kaggle datasets download -d ashishpatel26/facial-expression-recognitionferchallenge --unzip
   ```

4. **Process the dataset**
   ```bash
   python data_processing.py
   ```

5. **Train the emotion model**
   ```bash
   python train_model.py
   ```

6. **Run the application**
   ```bash
   python main.py
   ```

7. **Open your browser**
   Navigate to `http://localhost:8000` to access the web interface.

## 📁 Project Structure

```
mood-detection-api/
├── app/
│   ├── api/                    # API endpoints
│   │   ├── detection.py        # Mood detection endpoints
│   │   └── health.py          # Health check endpoints
│   ├── models/                 # ML models
│   │   ├── yolo_detector.py   # YOLO face detection
│   │   └── emotion_classifier.py # Emotion classification
│   ├── services/               # Business logic
│   │   └── mood_detection.py  # Main detection service
│   └── utils/                  # Utilities
│       └── preprocessing.py   # Image preprocessing
├── static/                     # Static files
│   └── index.html             # Web interface
├── models/                     # Saved models
├── data/                       # Dataset and processed data
├── main.py                     # FastAPI application
├── config.py                   # Configuration
├── requirements.txt           # Dependencies
├── data_processing.py          # Dataset processing
└── train_model.py             # Model training
```

## 🔧 Configuration

Edit `config.py` to customize:

- **Server settings**: Host, port, debug mode
- **Model paths**: YOLO and emotion model locations
- **Camera settings**: Resolution, FPS, camera index
- **Detection parameters**: Confidence thresholds, face size
- **Emotion labels**: Available emotion categories

## 📡 API Endpoints

### Health Check
- `GET /api/v1/health` - Basic health check
- `GET /api/v1/health/detailed` - Detailed service status
- `GET /api/v1/health/ready` - Readiness probe

### Mood Detection
- `POST /api/v1/detect-mood` - Detect mood from uploaded image
- `POST /api/v1/detect-mood-batch` - Batch mood detection
- `GET /api/v1/emotion-labels` - Get available emotion labels
- `GET /api/v1/camera-status` - Check camera availability

### WebSocket
- `WS /ws/live-detection` - Real-time mood detection stream

## 🎯 Usage Examples

### Single Image Detection
```python
import requests

# Upload image for mood detection
with open('face_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/v1/detect-mood',
        files={'file': f}
    )
    
result = response.json()
print(f"Detected emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2f}")
```

### WebSocket Real-time Detection
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/live-detection');

ws.onmessage = function(event) {
    const data = JSON.parse(event.data);
    console.log('Detected emotion:', data.faces[0].emotion);
};
```

## 🧠 Model Architecture

### Two-Stage Detection Pipeline

1. **Face Detection**: YOLOv8 for real-time face detection
2. **Emotion Classification**: CNN model trained on FER2013 dataset

### Emotion Categories
- 😠 Angry
- 🤢 Disgust  
- 😨 Fear
- 😊 Happy
- 😢 Sad
- 😲 Surprise
- 😐 Neutral

## 📊 Training Process

1. **Data Processing**: Convert FER2013 pixel data to images
2. **Data Augmentation**: Rotation, flipping, shifting for robustness
3. **Model Training**: CNN with batch normalization and dropout
4. **Evaluation**: Confusion matrix and classification metrics

## 🎨 Web Interface Features

- **Real-time Camera Feed**: Live video display
- **Mood Overlay**: Dynamic emotion labels
- **Confidence Scores**: Visual confidence indicators
- **Emotion Grid**: All emotion predictions with confidence bars
- **Responsive Design**: Works on desktop and mobile
- **WebSocket Integration**: Low-latency real-time updates

## 🔧 Development

### Running in Development Mode
```bash
# Enable debug mode
export DEBUG=True

# Run with auto-reload
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Testing
```bash
# Test API endpoints
curl http://localhost:8000/api/v1/health

# Test camera status
curl http://localhost:8000/api/v1/camera-status
```

## 🚀 Deployment

### Docker Deployment
```bash
# Build Docker image
docker build -t mood-detection-api .

# Run container
docker run -p 8000:8000 mood-detection-api
```

### Production Considerations
- Use HTTPS for secure camera access
- Configure CORS for your domain
- Set up proper logging and monitoring
- Use GPU acceleration for better performance
- Implement rate limiting for API endpoints

## 📈 Performance Optimization

- **Model Quantization**: Reduce model size for faster inference
- **Batch Processing**: Process multiple faces simultaneously
- **GPU Acceleration**: Use CUDA for faster model inference
- **Connection Pooling**: Optimize database connections
- **Caching**: Cache model predictions for repeated requests

## 🐛 Troubleshooting

### Common Issues

1. **Camera not accessible**
   - Check camera permissions
   - Verify camera is not used by other applications
   - Try different camera index in config

2. **Model loading errors**
   - Ensure model files exist in `models/` directory
   - Check file permissions
   - Verify model compatibility

3. **WebSocket connection issues**
   - Check firewall settings
   - Verify WebSocket support in browser
   - Check server logs for errors

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For support and questions:
- Create an issue on GitHub
- Check the documentation
- Review the troubleshooting section

## 🙏 Acknowledgments

- FER2013 dataset for emotion recognition training
- Ultralytics for YOLO implementation
- FastAPI for the web framework
- OpenCV for computer vision capabilities
