import os
import google.generativeai as genai
from dotenv import load_dotenv

# 1. Load your NEW key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# (Fallback if .env fails)
if not api_key:
    api_key = "AIzaSyBTiE3N6_rUxCxCkKlxL3ELdAh8X-enfY0"

genai.configure(api_key=api_key)

print("🔍 Checking available Gemini models...")
try:
    # 2. List all models
    count = 0
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"✅ Found: {m.name}")
            count += 1
            
    if count == 0:
        print("❌ No models found. Your API Key might be invalid or has no access.")
        
except Exception as e:
    print(f"❌ Error: {e}")