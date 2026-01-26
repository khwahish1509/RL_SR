"""
Test endpoint to verify API is working without running full pipeline
"""

from fastapi import APIRouter
import time
import random

router = APIRouter()

@router.post("/test/quick-job")
async def create_test_job():
    """Create a quick test job that completes in 10 seconds"""
    job_id = "test-" + str(random.randint(1000, 9999))
    
    # Simulate progress
    for i in range(10):
        time.sleep(1)
        progress = (i + 1) * 10
        print(f"Progress: {progress}%")
    
    return {
        "job_id": job_id,
        "status": "completed",
        "result": {
            "best_affinity": -54.2,
            "r2_score": 0.95
        }
    }


@router.get("/test/status")
async def test_status():
    """Test endpoint to verify API is responsive"""
    return {
        "status": "ok",
        "message": "Backend API is running",
        "celery_available": True
    }
