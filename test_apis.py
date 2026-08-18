import os
from dotenv import load_dotenv
load_dotenv()

print("🔍 Testing API Keys...\n")

# ==================== TEST GOOGLE ====================
print("📌 Testing Google Gemini...")
try:
    from google import genai as google_genai
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        client = google_genai.Client(api_key=api_key)
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents="Say Hello"
            )
            if response and response.text:
                print("✅ Google Gemini works with: gemini-2.5-flash")
            else:
                print("❌ Google Gemini returned empty response")
        except Exception as inner_e:
            print(f"❌ Google Gemini error: {inner_e}")
    else:
        print("❌ Google API key not found")
except Exception as e:
    print(f"❌ Google error: {e}")

print()

# ==================== TEST OPENROUTER ====================
print("📌 Testing OpenRouter...")
try:
    from openai import OpenAI
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": "Say Hello"}],
            max_tokens=10
        )
        if response and response.choices:
            print("✅ OpenRouter works!")
        else:
            print("❌ OpenRouter returned empty response")
    else:
        print("❌ OpenRouter API key not found")
except Exception as e:
    print(f"❌ OpenRouter error: {e}")

print()

# ==================== TEST GROQ ====================
print("📌 Testing Groq...")
try:
    import groq
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        client = groq.Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "Say Hello"}],
            max_tokens=10
        )
        if response and response.choices:
            print("✅ Groq works!")
        else:
            print("❌ Groq returned empty response")
    else:
        print("❌ Groq API key not found")
except Exception as e:
    print(f"❌ Groq error: {e}")

print()

# ==================== TEST COHERE ====================
print("📌 Testing Cohere...")
try:
    import cohere
    api_key = os.getenv("COHERE_API_KEY")
    if api_key:
        client = cohere.ClientV2(api_key=api_key)
        response = client.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": "Say Hello"}],
            max_tokens=10
        )
        if response and response.message.content:
            print("✅ Cohere works!")
        else:
            print("❌ Cohere returned empty response")
    else:
        print("❌ Cohere API key not found")
except Exception as e:
    print(f"❌ Cohere error: {e}")

print()

# ==================== TEST SAMBANOVA ====================
print("📌 Testing SambaNova...")
try:
    from openai import OpenAI
    api_key = os.getenv("SAMBANOVA_API_KEY")
    if api_key:
        client = OpenAI(
            base_url="https://api.sambanova.ai/v1",
            api_key=api_key,
        )
        response = client.chat.completions.create(
            model="Meta-Llama-3.3-70B-Instruct",
            messages=[{"role": "user", "content": "Say Hello"}],
            max_tokens=10
        )
        if response and response.choices:
            print("✅ SambaNova works!")
        else:
            print("❌ SambaNova returned empty response")
    else:
        print("❌ SambaNova API key not found")
except Exception as e:
    print(f"❌ SambaNova error: {e}")

print()
print("✅ Test complete!")