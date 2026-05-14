from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import router as analyze_router

app = FastAPI(
    title="Jobify ML Microservice",
    description="AI and ML service for detecting fraud and spam jobs in Jobify",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the NestJS backend IP
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(analyze_router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "jobify-ml", "version": "1.0.0"}

@app.get("/test")
async def test_api():
    return {"message": "FastAPI is working successfully!"}

# Run this via `uvicorn main:app --reload`
