from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class JobAnalysisRequest(BaseModel):
    title: str = Field(..., description="Job title")
    description: str = Field(..., description="Job description text")
    company_name: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    
    # Context features that might be passed from NestJS
    company_verified: Optional[bool] = False
    company_jobs_last_week: Optional[int] = 0

class AnalysisResult(BaseModel):
    fraud_probability: float = Field(..., description="0 to 1 score indicating probability of spam/fraud")
    is_suspicious: bool = Field(..., description="Flag if the job crosses the fraud threshold")
    sentiment: str = Field(..., description="Sentiment of the job posing")
    spam_patterns_detected: List[str] = Field(default_factory=list)
    language_quality_score: float = Field(..., description="0 to 1 score of text quality")
    reason: str = Field(..., description="Explanation of the verdict")

class ScreenResumeRequest(BaseModel):
    cv_url: str = Field(..., description="URL of the CV file (PDF)")
    job_title: str = Field(..., description="Title of the job")
    job_description: str = Field(..., description="Full description of the job")

class ScreenResumeResponse(BaseModel):
    match_score: float = Field(..., description="0 to 100 score indicating how well the CV matches the job")
    matched_skills: List[str] = Field(default_factory=list, description="Skills found in CV that match JD")
    missing_skills: List[str] = Field(default_factory=list, description="Important skills in JD that are missing in CV")
    reasoning: str = Field(..., description="Short explanation of the score and the candidate's profile")

class EvaluateInterviewRequest(BaseModel):
    job_title: str = Field(..., description="Title of the job position")
    job_description: str = Field(..., description="Full description of the job")
    transcript: List[Dict[str, Any]] = Field(default_factory=list, description="STT transcript lines [{speaker, text}]")
    chat: List[Dict[str, Any]] = Field(default_factory=list, description="Chat messages [{sender, text, time}]")

class EvaluateInterviewResponse(BaseModel):
    score: int = Field(..., description="0 to 100 overall interview score")
    summary: str = Field(..., description="Short summary of interview performance")
    strengths: List[str] = Field(default_factory=list, description="Key strengths observed")
    weaknesses: List[str] = Field(default_factory=list, description="Key weaknesses observed")
    warnings: List[str] = Field(default_factory=list, description="Red flags or concerns")
    recommendation: str = Field(..., description="HR recommendation text")
    status: str = Field(default="completed", description="completed | needs_review | no_content | error")

class ParseResumeRequest(BaseModel):
    cv_url: str = Field(..., description="URL of the CV file (PDF)")

class ParseResumeResponse(BaseModel):
    skills: List[str] = Field(default_factory=list, description="Extracted skills from CV")
    experience_years: int = Field(default=0, description="Total years of experience extracted")
    current_title: str = Field(default="", description="Current or most recent job title")
    summary: str = Field(default="", description="Short summary of the candidate")
    embedding: List[float] = Field(default_factory=list, description="Vector embedding of the candidate profile")

class GenerateEmbeddingRequest(BaseModel):
    text: str = Field(..., description="Text to embed (e.g., Job title + description)")

class GenerateEmbeddingResponse(BaseModel):
    embedding: List[float] = Field(default_factory=list, description="Vector embedding")

