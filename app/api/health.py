"""
Health check API endpoints
"""

from fastapi import APIRouter
from pydantic import BaseModel
import psutil
import os
from datetime import datetime

router = APIRouter()

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    uptime: float
    memory_usage: float
    cpu_usage: float
    disk_usage: float

class ServiceStatus(BaseModel):
    camera_available: bool
    yolo_model_loaded: bool
    emotion_model_loaded: bool

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Basic health check endpoint"""
    process = psutil.Process(os.getpid())
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        uptime=process.create_time(),
        memory_usage=process.memory_info().rss / 1024 / 1024,  # MB
        cpu_usage=process.cpu_percent(),
        disk_usage=psutil.disk_usage('/').percent
    )

@router.get("/health/detailed", response_model=ServiceStatus)
async def detailed_health_check():
    """Detailed health check including service status"""
    # This will be implemented when we have the mood detection service
    return ServiceStatus(
        camera_available=True,  # Placeholder
        yolo_model_loaded=True,  # Placeholder
        emotion_model_loaded=True  # Placeholder
    )

@router.get("/health/ready")
async def readiness_check():
    """Kubernetes readiness probe"""
    # Check if all required services are ready
    return {"status": "ready"}
