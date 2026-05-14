# Hướng Dẫn Cài Đặt và Chạy Project FastAPI (Jobify ML)

Project này là một microservice AI/ML dành cho hệ thống Jobify, được xây dựng bằng **FastAPI** và sử dụng **scikit-learn** để phân tích, phát hiện tin tuyển dụng rác (spam/fraud).

## 1. Yêu cầu hệ thống (Prerequisites)

- **Python 3.9+** (Khuyên dùng Python 3.10 hoặc 3.11).
- **Microsoft C++ Build Tools** (Rất quan trọng trên Windows): Bắt buộc phải có để build thư viện `scikit-learn` nếu phiên bản Python của bạn chưa có sẵn file `.whl` biên dịch sẵn.
  - Link tải: [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  - Lúc cài đặt, nhớ tick chọn mục **"Desktop development with C++"**.

---

## 2. Các bước cài đặt (Setup)

### Bước 2.1: Mở Terminal
Mở PowerShell hoặc Command Prompt và di chuyển (cd) vào thư mục chứa code:
```bash
cd d:\UIT\hoc-ki-3\chuyen-de\jobify-backend\jobify-ml
```

### Bước 2.2: Tạo môi trường ảo (Virtual Environment)
Môi trường ảo giúp cài đặt các thư viện riêng biệt cho project này, tránh xung đột với các project khác.
```bash
python -m venv venv
```

### Bước 2.3: Kích hoạt môi trường ảo (Activate)
Tuỳ thuộc vào hệ điều hành hoặc loại terminal bạn đang dùng:
- **Trên Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Trên Windows (Command Prompt - cmd):**
  ```cmd
  .\venv\Scripts\activate.bat
  ```
- **Trên macOS/Linux:**
  ```bash
  source venv/bin/activate
  ```
*(Dấu hiệu nhận biết thành công: Dấu nhắc lệnh trong terminal của bạn sẽ có chữ `(venv)` ở đầu).*

### Bước 2.4: Cài đặt các thư viện phụ thuộc
*(Nếu bước này báo lỗi liên quan đến C++ trên Windows, vui lòng xem lại mục "Yêu cầu hệ thống").*
```bash
pip install -r requirements.txt
```

---

## 3. Chạy Server (Run)

Sau khi cài đặt xong thư viện, bạn dùng lệnh sau để khởi động server FastAPI:
```bash
uvicorn main:app --reload --port 8001
```
- `main`: Là tên file `main.py`.
- `app`: Là tên biến khởi tạo FastAPI (`app = FastAPI()`) bên trong file `main.py`.
- `--reload`: Giúp server tự động khởi động lại (auto-restart) mỗi khi bạn sửa và lưu file code. Rất tiện lợi khi đang code/debug.
- `--port 8001`: Chạy ở cổng 8001 để tránh đụng độ với NestJS (NestJS đang chạy ở cổng 8000).

---

## 4. Kiểm tra hoạt động (Testing & API Docs)

Server mặc định sẽ chạy ở địa chỉ `http://127.0.0.1:8001`. Bạn có thể mở trình duyệt lên và test:

1. **Test API Health Check:**
   👉 `http://127.0.0.1:8000/health`
   *(Phản hồi mong đợi: `{"status": "ok", "service": "jobify-ml", ...}`)*

2. **Giao diện Tài liệu API Tự Động (RẤT QUAN TRỌNG):**
   FastAPI cung cấp sẵn Swagger UI, giúp bạn có thể xem danh sách các API và test chúng trực tiếp trên giao diện web cực kỳ trực quan.
   👉 **`http://127.0.0.1:8000/docs`**

3. **Giao diện Tài liệu API (ReDoc):**
   Một giao diện khác chuyên dùng để đọc doc (không có chức năng gửi request trực tiếp như Swagger).
   👉 `http://127.0.0.1:8000/redoc`

---

## 💡 Mẹo xử lý sự cố (Troubleshooting)

Nếu bạn **không** cài được thư viện `scikit-learn` do lỗi C++ Build Tools và **chỉ muốn test xem bản thân FastAPI có chạy được không**, bạn có thể:
1. Mở file `main.py`
2. Tìm và comment (thêm `#`) đoạn import router của Machine Learning đi:
   ```python
   # from app.api.endpoints import router as analyze_router
   # app.include_router(analyze_router, prefix="/api/v1")
   ```
3. Chạy lệnh cài đặt rút gọn chỉ lấy `fastapi` và `uvicorn`:
   ```bash
   pip install fastapi uvicorn
   ```
4. Chạy lại lệnh `uvicorn main:app --reload` để start server.
