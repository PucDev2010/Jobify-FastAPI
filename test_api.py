import requests
import json

url = "http://127.0.0.1:8001/api/v1/screen-cv"

headers = {
    "x-api-key": "jobify-ai-secret-key-12345", # Phải giống với API_KEY trong file .env
    "Content-Type": "application/json"
}

# Sử dụng file PDF ở máy (local)
payload = {
    "cv_url": "PhanLeThanhPhuc-CV.pdf",
    "job_title": "ReactJS Developer",
    "job_description": "We are looking for a strong frontend developer with React, Node.js and AWS experience. You must be able to build scalable user interfaces."
}

print(f"Đang gửi request tới {url}...")
print("Chờ xíu, Gemini AI đang đọc và phân tích file PDF...")

try:
    response = requests.post(url, headers=headers, json=payload)
    
    # In ra kết quả
    if response.status_code == 200:
        print("\n✅ THÀNH CÔNG! Kết quả phân tích CV:")
        print(json.dumps(response.json(), indent=4, ensure_ascii=False))
    else:
        print(f"\n❌ LỖI ({response.status_code}):")
        print(response.text)
except requests.exceptions.ConnectionError:
    print("\n❌ LỖI: Không thể kết nối tới server. Hãy chắc chắn rằng bạn đang chạy lệnh 'uvicorn main:app --reload'")
