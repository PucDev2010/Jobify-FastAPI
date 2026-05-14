import os
import json
import google.generativeai as genai
from typing import Dict, Any, List
from dotenv import load_dotenv

load_dotenv(override=True)


class InterviewEvaluator:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("LỖI: Chưa cấu hình GEMINI_API_KEY trong file .env!")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-flash-latest')

    def _build_conversation_text(self, transcript: List[dict], chat: List[dict]) -> str:
        """Gộp transcript và chat thành một chuỗi hội thoại dễ đọc."""
        parts = []

        if transcript and len(transcript) > 0:
            parts.append("--- PHẦN NHẬN DIỆN GIỌNG NÓI (STT Transcript) ---")
            parts.append("Lưu ý: Phần này được ghi lại tự động từ giọng nói, có thể có lỗi phát âm.")
            for line in transcript:
                speaker = line.get("speaker", "Người nói")
                text = line.get("text", "")
                if text:
                    parts.append(f"[{speaker}]: {text}")

        if chat and len(chat) > 0:
            parts.append("\n--- PHẦN TIN NHẮN VĂN BẢN (Chat) ---")
            parts.append("Lưu ý: Phần này do người dùng tự gõ, chính xác 100%.")
            for msg in chat:
                sender = msg.get("sender", "Người dùng")
                text = msg.get("text", "")
                time = msg.get("time", "")
                if text:
                    parts.append(f"[{sender} - {time}]: {text}")

        if not parts:
            return "Không có nội dung hội thoại."

        return "\n".join(parts)

    def evaluate(
        self,
        job_title: str,
        job_description: str,
        transcript: List[dict],
        chat: List[dict],
    ) -> Dict[str, Any]:
        """Gọi AI để đánh giá buổi phỏng vấn."""

        conversation_text = self._build_conversation_text(transcript, chat)

        if conversation_text == "Không có nội dung hội thoại.":
            return {
                "score": 0,
                "summary": "Không có nội dung hội thoại để đánh giá.",
                "strengths": [],
                "weaknesses": [],
                "warnings": ["Buổi phỏng vấn không ghi nhận được nội dung hội thoại."],
                "recommendation": "Cần phỏng vấn lại",
                "status": "no_content",
            }

        prompt = f"""Bạn là một chuyên gia Tuyển dụng IT cao cấp với 10 năm kinh nghiệm.

Nhiệm vụ của bạn là đánh giá buổi phỏng vấn dưới đây và đưa ra phân tích khách quan.

### VỊ TRÍ ỨNG TUYỂN:
- Tên vị trí: {job_title}
- Mô tả công việc: {job_description}

### NỘI DUNG BUỔI PHỎNG VẤN:
{conversation_text}

### HƯỚNG DẪN ĐÁNH GIÁ:
1. Phần "Nhận diện giọng nói (STT)" có thể chứa lỗi phát âm hoặc nhận dạng sai từ, đặc biệt với các thuật ngữ kỹ thuật IT tiếng Anh (VD: "rếch" = React, "đốc cơ" = Docker, "nốt" = NodeJS, "cây ai" = CI/CD). Hãy dựa vào ngữ cảnh của cuộc hội thoại và mô tả công việc để tự suy luận và bỏ qua các lỗi phát âm khi chấm điểm.
2. Phần "Tin nhắn văn bản (Chat)" là chính xác 100%, hãy ưu tiên nội dung này.
3. Đánh giá dựa trên: Kiến thức kỹ thuật phù hợp với JD, kỹ năng giao tiếp, sự tự tin và mức độ chuẩn bị của ứng viên.
4. Tất cả nội dung phân tích PHẢI VIẾT BẰNG TIẾNG VIỆT. Tên kỹ thuật/công nghệ giữ nguyên tiếng Anh (ReactJS, Docker, v.v.).

QUAN TRỌNG: Chỉ trả về JSON hợp lệ, KHÔNG bọc trong markdown ```json ```. Đúng cấu trúc sau:
{{
    "score": 75,
    "summary": "Tóm tắt ngắn gọn 2-3 câu về hiệu suất tổng thể của ứng viên trong buổi phỏng vấn.",
    "strengths": ["Điểm mạnh 1", "Điểm mạnh 2"],
    "weaknesses": ["Điểm yếu 1", "Điểm yếu 2"],
    "warnings": ["Dấu hiệu đáng chú ý 1 (nếu có)"],
    "recommendation": "Tiến hành vòng sau"
}}

Nếu nội dung hội thoại quá ngắn hoặc không rõ ràng để đánh giá, hãy trả về status là "needs_review".
"""

        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()

            # Xử lý trường hợp LLM vẫn bọc trong markdown
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()

            result = json.loads(response_text)

            return {
                "score": int(result.get("score", 0)),
                "summary": result.get("summary", ""),
                "strengths": result.get("strengths", []),
                "weaknesses": result.get("weaknesses", []),
                "warnings": result.get("warnings", []),
                "recommendation": result.get("recommendation", ""),
                "status": result.get("status", "completed"),
            }
        except json.JSONDecodeError as e:
            print(f"[InterviewEvaluator] Lỗi parse JSON từ AI: {e}")
            print(f"[InterviewEvaluator] Raw response: {response_text}")
            return {
                "score": 0,
                "summary": "Không thể phân tích kết quả từ AI.",
                "strengths": [],
                "weaknesses": [],
                "warnings": ["Hệ thống AI gặp lỗi khi xử lý kết quả. Vui lòng xem transcript thủ công."],
                "recommendation": "Cần xem xét thủ công",
                "status": "error",
            }
        except Exception as e:
            print(f"[InterviewEvaluator] Lỗi gọi Gemini API: {e}")
            raise ValueError(f"Failed to evaluate interview with AI: {str(e)}")


# Singleton
interview_evaluator = InterviewEvaluator()
