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


# =========================================================
# Hybrid Job Recommendation (3-tier: PG retrieval -> Gemini re-rank)
# =========================================================
class CandidateProfile(BaseModel):
    """Candidate (job seeker) profile used as the query for re-ranking."""
    user_id: Optional[int] = Field(None, description="Job seeker user id (for logging only)")
    current_title: Optional[str] = Field("", description="Current or most recent job title")
    skills: List[str] = Field(default_factory=list, description="List of skills")
    experience_years: Optional[int] = Field(0, description="Total years of experience")
    location: Optional[str] = Field("", description="Preferred / current city")
    summary: Optional[str] = Field("", description="Short profile summary in any language")


class JobCandidate(BaseModel):
    """A single job pulled by Tier-1 retrieval (pgvector) to be re-ranked."""
    job_id: int = Field(..., description="Postgres jobs.id")
    title: str
    description: Optional[str] = ""
    skills: List[str] = Field(default_factory=list)
    location: Optional[str] = ""
    job_type: Optional[str] = ""
    is_remote: Optional[bool] = False
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    experience: Optional[int] = 0
    company_name: Optional[str] = ""
    vector_score: Optional[float] = Field(
        None,
        description="Cosine similarity score from pgvector (0..100); used as prior",
    )


class RecommendJobsRequest(BaseModel):
    candidate: CandidateProfile
    jobs: List[JobCandidate] = Field(
        ...,
        description="Pre-filtered candidate jobs (typically top 20-50 from pgvector)",
    )
    top_k: int = Field(10, ge=1, le=50, description="How many recommendations to return")


class RecommendationItem(BaseModel):
    job_id: int
    rank: int = Field(..., description="1-based rank in the final list")
    score: float = Field(..., description="0..100 final score after re-ranking")
    reasoning: str = Field(..., description="Tiếng Việt: vì sao job này phù hợp")
    matched_aspects: List[str] = Field(default_factory=list, description="Điểm khớp (skill, exp, location, salary...)")
    gap_aspects: List[str] = Field(default_factory=list, description="Điểm chưa khớp / cần lưu ý")


class RecommendJobsResponse(BaseModel):
    recommendations: List[RecommendationItem] = Field(default_factory=list)
    model: str = Field(..., description="LLM model that produced the ranking")
    note: Optional[str] = Field(None, description="Diagnostic note if LLM failed and fallback was used")

