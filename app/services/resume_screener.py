import os
import tempfile
import requests
import pdfplumber
import json
import google.generativeai as genai
from typing import Dict, Any
from dotenv import load_dotenv

# Dùng override=True để chắc chắn lấy giá trị mới nhất trong file .env
load_dotenv(override=True)

class ResumeScreener:
    def __init__(self):
        # Configure Gemini API
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("LỖI: Chưa cấu hình GEMINI_API_KEY trong file .env!")
        
        genai.configure(api_key=api_key)
        # Fallback to gemini-pro if gemini-1.5-flash is not available for this API key/region
        self.model = genai.GenerativeModel('gemini-flash-latest')

    def download_and_extract_text(self, cv_url: str) -> str:
        """Download PDF from URL and extract text."""
        try:
            is_temp = False
            if cv_url.startswith("http://") or cv_url.startswith("https://"):
                # Download file with a generic User-Agent to avoid 403 Forbidden blocks
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                }
                response = requests.get(cv_url, headers=headers, timeout=15)
                response.raise_for_status()
                
                # Save to temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
                    temp_pdf.write(response.content)
                    pdf_path = temp_pdf.name
                is_temp = True
            else:
                # Use as local file path
                pdf_path = cv_url
                if not os.path.exists(pdf_path):
                    raise FileNotFoundError(f"Local file not found: {pdf_path}")

            # Extract text using pdfplumber
            extracted_text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        extracted_text += text + "\n"
            
            # Clean up temp file only if it was downloaded
            if is_temp and os.path.exists(pdf_path):
                os.remove(pdf_path)
            
            return extracted_text.strip()
        except Exception as e:
            print(f"Error downloading or parsing PDF: {e}")
            raise ValueError(f"Could not read CV from URL: {str(e)}")

    def screen_resume(self, cv_url: str, job_title: str, job_description: str) -> Dict[str, Any]:
        """Main method to screen a resume against a job description."""
        
        # 1. Extract text
        cv_text = self.download_and_extract_text(cv_url)
        
        if not cv_text:
            raise ValueError("CV is empty or could not be parsed.")

        # 2. Build Prompt for LLM
        prompt = f"""
You are an expert IT Recruiter and HR Assistant.
Your task is to analyze a candidate's CV against a Job Description and provide a matching score and analysis.

### Job Title: {job_title}
### Job Description:
{job_description}

### Candidate's CV Text:
{cv_text}

### Instructions:
1. Analyze the candidate's skills, experience, and education against the job requirements.
2. Provide a 'match_score' from 0 to 100 representing how well the candidate fits the job.
3. List the 'matched_skills' (skills present in both JD and CV).
4. List the 'missing_skills' (crucial skills required in JD but NOT found in CV).
5. Provide a short 'reasoning' (2-3 sentences) explaining the score.
6. LƯU Ý QUAN TRỌNG: Tất cả nội dung giải thích (reasoning) BẮT BUỘC PHẢI VIẾT BẰNG TIẾNG VIỆT. Các kỹ năng (skills) có thể giữ nguyên tên tiếng Anh (như ReactJS, Node.js).

IMPORTANT: You MUST return ONLY a valid JSON object. Do NOT wrap it in markdown block ```json ... ```. Just return the raw JSON string matching this structure:
{{
    "match_score": 85.5,
    "matched_skills": ["React", "Node.js"],
    "missing_skills": ["Docker", "AWS"],
    "reasoning": "Ứng viên có kỹ năng frontend rất mạnh nhưng lại thiếu kinh nghiệm về cloud và deploy hệ thống mà công việc yêu cầu."
}}
"""

        # 3. Call LLM
        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Sometimes LLMs wrap JSON in markdown blocks despite instructions
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
                
            response_text = response_text.strip()
            
            result_json = json.loads(response_text)
            
            # Validate output keys
            return {
                "match_score": float(result_json.get("match_score", 0)),
                "matched_skills": result_json.get("matched_skills", []),
                "missing_skills": result_json.get("missing_skills", []),
                "reasoning": result_json.get("reasoning", "No reasoning provided.")
            }
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            raise ValueError(f"Failed to analyze CV with AI: {str(e)}")

    def parse_resume(self, cv_url: str) -> Dict[str, Any]:
        """Extract skills, title, experience from CV and generate vector embedding."""
        # 1. Extract text
        cv_text = self.download_and_extract_text(cv_url)
        
        if not cv_text:
            raise ValueError("CV is empty or could not be parsed.")

        # 2. Extract structured data
        prompt = f"""
You are an expert IT Recruiter. Extract information from the following candidate's CV.
Return ONLY a valid JSON object. Do NOT wrap it in markdown block ```json ... ```.

### CV Text:
{cv_text}

### Instructions:
1. Extract a list of technical and soft skills into 'skills' array.
2. Estimate the total years of experience into 'experience_years' integer (e.g., 3). If unknown, use 0.
3. Determine the 'current_title' based on their most recent role (e.g., 'Senior Frontend Developer').
4. Write a 2-sentence 'summary' describing the candidate.

JSON structure:
{{
    "skills": ["React", "Node.js"],
    "experience_years": 3,
    "current_title": "Frontend Developer",
    "summary": "Experienced frontend developer with a focus on React..."
}}
"""
        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
                
            result_json = json.loads(response_text.strip())
            
            # Combine extracted data to form a unified text representation for embedding
            text_for_embedding = f"Title: {result_json.get('current_title', '')}. Skills: {', '.join(result_json.get('skills', []))}. Summary: {result_json.get('summary', '')}"
            
            # 3. Generate Embedding using Gemini 'gemini-embedding-001'
            embedding_model = 'models/gemini-embedding-001'
            embedding_result = genai.embed_content(
                model=embedding_model,
                content=text_for_embedding,
                task_type="retrieval_document"
            )
            
            return {
                "skills": result_json.get("skills", []),
                "experience_years": int(result_json.get("experience_years", 0)),
                "current_title": result_json.get("current_title", ""),
                "summary": result_json.get("summary", ""),
                "embedding": embedding_result.get('embedding', [])
            }

        except Exception as e:
            print(f"Error during CV parsing or embedding: {e}")
            raise ValueError(f"Failed to parse CV: {str(e)}")

# Singleton instance
resume_screener = ResumeScreener()
