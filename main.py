"""
FastAPI Mood Detection Application
Main application entry point
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn
import logging
from contextlib import asynccontextmanager

from app.api import detection, health
from app.services.mood_detection import MoodDetectionService
from config import HOST, PORT, DEBUG, CORS_ORIGINS, LOG_LEVEL, LOG_FORMAT

# Configure logging
logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# Global mood detection service
mood_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global mood_service
    
    # Startup
    logger.info("Starting Mood Detection API...")
    try:
        mood_service = MoodDetectionService()
        await mood_service.initialize()
        logger.info("Mood Detection Service initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Mood Detection Service: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Mood Detection API...")
    if mood_service:
        await mood_service.cleanup()
    logger.info("Mood Detection API shutdown complete")

# Create FastAPI application
app = FastAPI(
    title="Mood Detection API",
    description="Real-time mood detection using YOLO and facial expression recognition",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(detection.router, prefix="/api/v1", tags=["detection"])

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="""
        <html>
            <head><title>Mood Detection API</title></head>
            <body>
                <h1>Mood Detection API</h1>
                <p>API is running! Visit <a href="/docs">/docs</a> for API documentation.</p>
            </body>
        </html>
        """)

@app.websocket("/ws/live-detection")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time mood detection"""
    await websocket.accept()
    logger.info("WebSocket connection established")
    
    try:
        while True:
            # Receive frame data from client
            data = await websocket.receive_bytes()
            
            if mood_service:
                # Process frame and detect mood
                result = await mood_service.detect_mood_from_bytes(data)
                await websocket.send_json(result)
            else:
                await websocket.send_json({"error": "Mood detection service not available"})
                
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=DEBUG,
        log_level=LOG_LEVEL.lower()
    )
