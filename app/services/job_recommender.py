"""
Hybrid Job Recommendation – Tier 3 (LLM Re-ranking)

Pipeline overview:
    Tier 1 (NestJS, PG):    Broad filter + pgvector cosine similarity -> top N candidates
    Tier 2 (NestJS, opt.):  Boost by Cassandra trending signals
    Tier 3 (FastAPI, here): Gemini reads candidate profile + N candidate jobs and
                            returns a re-ranked top K list with natural-language reasoning.

The LLM is prompted to return STRICT JSON, validated against Pydantic. If parsing
fails we gracefully degrade: keep the order produced by the upstream vector score.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

import google.generativeai as genai
from dotenv import load_dotenv

from app.schemas import (
    CandidateProfile,
    JobCandidate,
    RecommendationItem,
)

load_dotenv(override=True)


class JobRecommender:
    MODEL_NAME = "gemini-flash-latest"

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY missing in environment")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(self.MODEL_NAME)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def recommend(
        self,
        candidate: CandidateProfile,
        jobs: List[JobCandidate],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Re-rank `jobs` for `candidate` and return up to `top_k` items."""

        if not jobs:
            return {
                "recommendations": [],
                "model": self.MODEL_NAME,
                "note": "Empty candidate job list received from Tier-1 retrieval.",
            }

        top_k = max(1, min(top_k, len(jobs)))

        prompt = self._build_prompt(candidate, jobs, top_k)

        try:
            raw = self.model.generate_content(prompt).text
            payload = self._extract_json(raw)
            items = self._parse_items(payload, jobs, top_k)
            return {
                "recommendations": items,
                "model": self.MODEL_NAME,
                "note": None,
            }
        except Exception as exc:
            # Fallback: keep vector order, no LLM reasoning.
            fallback = self._fallback_ranking(jobs, top_k)
            return {
                "recommendations": fallback,
                "model": self.MODEL_NAME,
                "note": f"LLM re-rank failed, used vector fallback. Error: {exc}",
            }

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    @staticmethod
    def _format_salary(jmin: float | None, jmax: float | None) -> str:
        if jmin is None and jmax is None:
            return "Thoả thuận"
        if jmin and jmax:
            return f"{int(jmin)} - {int(jmax)}"
        if jmin:
            return f"Từ {int(jmin)}"
        return f"Tối đa {int(jmax)}"

    def _build_prompt(
        self,
        candidate: CandidateProfile,
        jobs: List[JobCandidate],
        top_k: int,
    ) -> str:
        # Compact JD payload: keep description short to control token usage.
        job_lines: List[str] = []
        for j in jobs:
            desc = (j.description or "").strip().replace("\n", " ")
            if len(desc) > 500:
                desc = desc[:500] + "..."
            job_lines.append(
                json.dumps(
                    {
                        "job_id": j.job_id,
                        "title": j.title,
                        "company": j.company_name or "",
                        "location": j.location or "",
                        "is_remote": bool(j.is_remote),
                        "job_type": j.job_type or "",
                        "experience_required": j.experience or 0,
                        "salary": self._format_salary(j.salary_min, j.salary_max),
                        "skills": j.skills or [],
                        "description": desc,
                        "prior_vector_score": round(j.vector_score, 2) if j.vector_score is not None else None,
                    },
                    ensure_ascii=False,
                )
            )
        jobs_block = "\n".join(f"- {line}" for line in job_lines)

        candidate_block = json.dumps(
            {
                "current_title": candidate.current_title or "",
                "skills": candidate.skills or [],
                "experience_years": candidate.experience_years or 0,
                "location": candidate.location or "",
                "summary": (candidate.summary or "").strip()[:600],
            },
            ensure_ascii=False,
        )

        return f"""Bạn là một chuyên gia tuyển dụng IT cấp cao, nhiệm vụ của bạn là **xếp hạng lại** danh sách việc làm cho một ứng viên.

### HỒ SƠ ỨNG VIÊN
{candidate_block}

### DANH SÁCH VIỆC LÀM CẦN XẾP HẠNG ({len(jobs)} jobs, đã được lọc thô bằng vector similarity)
{jobs_block}

### NHIỆM VỤ
1. Đọc kỹ hồ sơ ứng viên và mô tả từng công việc.
2. Đánh giá mức độ phù hợp dựa trên 4 trục: **skill match**, **experience level**, **location/remote**, **salary**.
3. Tham khảo `prior_vector_score` như một gợi ý ban đầu, nhưng được phép thay đổi thứ tự nếu lý lẽ thuyết phục.
4. Chọn ra TOP {top_k} job phù hợp nhất, xếp hạng từ 1 (tốt nhất).
5. Với mỗi job, viết `reasoning` BẰNG TIẾNG VIỆT (2-3 câu), giải thích vì sao job này phù hợp với ứng viên.
6. Liệt kê `matched_aspects` (điểm khớp) và `gap_aspects` (điểm chưa khớp / cần lưu ý), tên kỹ năng giữ nguyên tiếng Anh.

### ĐỊNH DẠNG TRẢ VỀ
Chỉ trả về JSON hợp lệ (KHÔNG bọc trong ```json ... ```), đúng cấu trúc sau:
{{
    "recommendations": [
        {{
            "job_id": 123,
            "rank": 1,
            "score": 92.5,
            "reasoning": "Ứng viên có 3 năm kinh nghiệm ReactJS phù hợp với yêu cầu...",
            "matched_aspects": ["ReactJS", "3+ năm kinh nghiệm", "Hà Nội"],
            "gap_aspects": ["Chưa có kinh nghiệm AWS"]
        }}
    ]
}}

Lưu ý:
- `score` nằm trong khoảng 0-100, phản ánh **mức độ phù hợp tổng thể**.
- Job xếp rank 1 phải có score cao nhất.
- Chỉ chọn job từ danh sách bên trên, KHÔNG bịa job_id mới.
"""

    # ------------------------------------------------------------------
    # Response parsing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Strip markdown fences if present and return parsed JSON."""
        if not text:
            raise ValueError("Empty LLM response")
        text = text.strip()
        if text.startswith("```"):
            # Remove leading ```json or ```
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return json.loads(text)

    @staticmethod
    def _parse_items(
        payload: Dict[str, Any],
        jobs: List[JobCandidate],
        top_k: int,
    ) -> List[RecommendationItem]:
        valid_ids = {j.job_id for j in jobs}
        raw_items = payload.get("recommendations", [])
        cleaned: List[RecommendationItem] = []

        for raw in raw_items:
            try:
                jid = int(raw.get("job_id"))
            except (TypeError, ValueError):
                continue
            if jid not in valid_ids:
                continue

            cleaned.append(
                RecommendationItem(
                    job_id=jid,
                    rank=int(raw.get("rank", len(cleaned) + 1)),
                    score=float(raw.get("score", 0)),
                    reasoning=str(raw.get("reasoning", "")).strip(),
                    matched_aspects=list(raw.get("matched_aspects", []) or []),
                    gap_aspects=list(raw.get("gap_aspects", []) or []),
                )
            )

        # Re-sort by rank/score in case LLM mis-ordered, and clip to top_k.
        cleaned.sort(key=lambda x: (x.rank, -x.score))
        for new_rank, item in enumerate(cleaned[:top_k], start=1):
            item.rank = new_rank
        return cleaned[:top_k]

    @staticmethod
    def _fallback_ranking(
        jobs: List[JobCandidate],
        top_k: int,
    ) -> List[RecommendationItem]:
        """Used when LLM fails: keep upstream vector order, no reasoning."""
        # Sort by vector_score desc when available, else keep input order.
        ordered = sorted(
            jobs,
            key=lambda j: (j.vector_score is None, -(j.vector_score or 0.0)),
        )
        items: List[RecommendationItem] = []
        for idx, j in enumerate(ordered[:top_k], start=1):
            items.append(
                RecommendationItem(
                    job_id=j.job_id,
                    rank=idx,
                    score=round(j.vector_score or 0.0, 2),
                    reasoning="Không có phân tích chi tiết từ AI (fallback theo vector score).",
                    matched_aspects=[],
                    gap_aspects=[],
                )
            )
        return items


# Singleton instance
job_recommender = JobRecommender()
