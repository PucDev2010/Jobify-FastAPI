from fastapi import APIRouter, Depends, HTTPException, status
from app.schemas import (
    JobAnalysisRequest, AnalysisResult,
    ScreenResumeRequest, ScreenResumeResponse,
    EvaluateInterviewRequest, EvaluateInterviewResponse,
    ParseResumeRequest, ParseResumeResponse,
    GenerateEmbeddingRequest, GenerateEmbeddingResponse,
)
# from app.services.fraud_detector import fraud_detector
from app.services.resume_screener import resume_screener
from app.services.interview_evaluator import interview_evaluator
from app.core.security import get_api_key

router = APIRouter()

@router.post("/analyze-job", response_model=AnalysisResult)
async def analyze_job(request: JobAnalysisRequest, api_key: str = Depends(get_api_key)):
    """
    Analyzes a job posting based on title and description 
    to calculate fraud/spam probability.
    """
    # Temporary mock response to bypass scikit-learn dependency
    return AnalysisResult(
        fraud_probability=0.0,
        is_suspicious=False,
        sentiment="neutral",
        spam_patterns_detected=[],
        language_quality_score=0.8,
        reason="Fraud detection is temporarily disabled."
    )

@router.post("/screen-cv", response_model=ScreenResumeResponse)
async def screen_cv(request: ScreenResumeRequest, api_key: str = Depends(get_api_key)):
    """
    Screens a CV against a Job Description using Generative AI.
    """
    try:
        result = resume_screener.screen_resume(
            cv_url=request.cv_url,
            job_title=request.job_title,
            job_description=request.job_description
        )
        return ScreenResumeResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error during AI screening.")

@router.post("/evaluate-interview", response_model=EvaluateInterviewResponse)
async def evaluate_interview(request: EvaluateInterviewRequest, api_key: str = Depends(get_api_key)):
    """
    Evaluates an interview session based on STT transcript and chat messages.
    Returns a structured AI assessment with score, strengths, weaknesses, and warnings.
    """
    try:
        result = interview_evaluator.evaluate(
            job_title=request.job_title,
            job_description=request.job_description,
            transcript=request.transcript,
            chat=request.chat,
        )
        return EvaluateInterviewResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error during interview evaluation.")

@router.post("/parse-resume", response_model=ParseResumeResponse)
async def parse_resume(request: ParseResumeRequest, api_key: str = Depends(get_api_key)):
    """
    Parses a CV from URL to extract skills, experience, title, summary, and generates a vector embedding.
    """
    try:
        result = resume_screener.parse_resume(cv_url=request.cv_url)
        return ParseResumeResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error during CV parsing.")

@router.post("/generate-embedding", response_model=GenerateEmbeddingResponse)
async def generate_embedding(request: GenerateEmbeddingRequest, api_key: str = Depends(get_api_key)):
    """
    Generates a vector embedding for the given text.
    """
    try:
        import os
        import google.generativeai as genai
        from dotenv import load_dotenv
        
        # Force load .env from the current directory or parent directory
        load_dotenv(override=True)
        
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            print("WARNING: GEMINI_API_KEY is not set in environment!")
            raise ValueError("GEMINI_API_KEY is missing. Please check your .env file.")
            
        genai.configure(api_key=gemini_api_key)

        # Truncate text to avoid token limit errors (gemini embeddings max tokens)
        text_to_embed = request.text
        if len(text_to_embed) > 5000:
            text_to_embed = text_to_embed[:5000]

        embedding_result = genai.embed_content(
            model='models/gemini-embedding-001',
            content=text_to_embed,
            task_type="retrieval_document"
        )
        return GenerateEmbeddingResponse(embedding=embedding_result.get('embedding', []))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to generate embedding: {str(e)}")
