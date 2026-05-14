import os, json
from dotenv import load_dotenv
load_dotenv(override=True)
import google.generativeai as genai
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
try:
    res=genai.embed_content(model='models/embedding-001', content='test', task_type='retrieval_document')
    print('SUCCESS:', res.keys())
except Exception as e:
    print('ERROR:', e)