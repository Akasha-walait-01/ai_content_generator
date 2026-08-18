import os
import time
import requests
from google import genai as google_genai
from openai import OpenAI
import cohere
import groq

# ==================== GOOGLE GEMINI ====================
def init_google_model():
    """Initialize Google Gemini using the new google-genai SDK."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ Google API key not found")
        return None

    try:
        client = google_genai.Client(api_key=api_key)
        print("✅ Google Gemini client ready")
        return client
    except Exception as e:
        print(f"❌ Google Gemini error: {e}")
        return None


def _gemini_generate_with_retry(client, prompt, models=("gemini-2.5-flash", "gemini-2.0-flash"),
                                 max_retries=3, base_delay=2):
    """
    Try each model in order. For each model, retry on 503 (server overloaded)
    with exponential backoff before moving to the next model.
    """
    last_error = None
    for model_name in models:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                if response and response.text:
                    return response.text
                last_error = "empty response"
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower():
                    wait = base_delay * (2 ** attempt)
                    print(f"⏳ Gemini ({model_name}) overloaded, retrying in {wait}s... (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait)
                    continue
                else:
                    # Non-retryable error - move on to next model immediately
                    print(f"⚠️ Gemini ({model_name}) error: {e}")
                    break
    print(f"❌ Gemini generation failed on all models. Last error: {last_error}")
    return None


def generate_with_google(heading, h2_headings, keywords, word_count, para_length, client):
    """Generate article using Google Gemini, with retry/fallback on overload."""
    if not client:
        return None

    h2_list = '\n'.join([f"- {h2}" for h2 in h2_headings if h2.strip()])

    prompt = f"""Write a comprehensive, well-structured SEO article.

H1: {heading}

H2 Sub-headings:
{h2_list if h2_list else 'Create relevant sub-headings'}

Keywords: {keywords}
Target: {word_count} words
Paragraph length: {para_length} words

Write a professional article using the exact H2 headings provided, prefixed with "## ".
Make it SEO-optimized, engaging, and approximately {word_count} words.

Article:"""

    return _gemini_generate_with_retry(client, prompt)


# ==================== OPENROUTER ====================
def init_openrouter():
    """Initialize OpenRouter client"""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("❌ OpenRouter API key not found")
        return None

    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "AI Content Generator"
            }
        )
        print("✅ OpenRouter initialized")
        return client
    except Exception as e:
        print(f"❌ OpenRouter error: {e}")
        return None


_openrouter_free_cache = {"ids": None, "fetched_at": 0}


def _fetch_openrouter_free_models(cache_seconds=600):
    """
    OpenRouter's free-model lineup changes constantly (models get promoted
    to paid-only or rate-limited without notice). Instead of hardcoding IDs
    that go stale, ask OpenRouter's own /models endpoint which ones are
    currently priced at $0 and use those. Cached for 10 minutes per run.
    """
    now = time.time()
    if _openrouter_free_cache["ids"] is not None and (now - _openrouter_free_cache["fetched_at"]) < cache_seconds:
        return _openrouter_free_cache["ids"]

    free_ids = []
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
        if resp.status_code == 200:
            for m in resp.json().get("data", []):
                pricing = m.get("pricing", {})
                try:
                    prompt_price = float(pricing.get("prompt", "1") or "1")
                    completion_price = float(pricing.get("completion", "1") or "1")
                except (TypeError, ValueError):
                    continue
                if prompt_price == 0 and completion_price == 0:
                    model_id = m.get("id")
                    if model_id and model_id != "openrouter/free":
                        free_ids.append(model_id)
    except Exception as e:
        print(f"⚠️ Could not fetch live OpenRouter free-model list: {e}")

    _openrouter_free_cache["ids"] = free_ids
    _openrouter_free_cache["fetched_at"] = now
    return free_ids


def generate_with_openrouter(heading, h2_headings, keywords, word_count, para_length, client):
    """Generate article using OpenRouter - tries the auto-router first, then
    up to 6 currently-live free models (fetched fresh from OpenRouter itself)
    so a single dead/paid/rate-limited free model doesn't kill the result."""
    if not client:
        return None

    h2_list = '\n'.join([f"- {h2}" for h2 in h2_headings if h2.strip()])

    prompt = f"""Write a detailed SEO article.

H1: {heading}

H2 Sub-headings:
{h2_list if h2_list else 'Create relevant sub-headings'}

Keywords: {keywords}
Target: {word_count} words
Paragraph length: {para_length} words

Write a professional, well-structured article, prefixed H2 headings with "## ".
Make it approximately {word_count} words.

Article:"""

    live_free_models = _fetch_openrouter_free_models()
    candidate_models = ["openrouter/free"] + live_free_models[:6]

    last_error = None
    for model_name in candidate_models:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a professional SEO content writer."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=min(word_count * 2, 1500),
                temperature=0.7
            )
            content = response.choices[0].message.content if response and response.choices else None
            if content and content.strip():
                return content
            last_error = f"{model_name} returned empty content"
            print(f"⚠️ OpenRouter ({model_name}) returned empty, trying next model...")
        except Exception as e:
            last_error = e
            print(f"⚠️ OpenRouter ({model_name}) failed: {e}")
            continue

    print(f"❌ OpenRouter generation failed on all models. Last error: {last_error}")
    return None


# ==================== GROQ ====================
def init_groq():
    """Initialize Groq client"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("❌ Groq API key not found")
        return None

    try:
        client = groq.Groq(api_key=api_key)
        print("✅ Groq initialized")
        return client
    except Exception as e:
        print(f"❌ Groq error: {e}")
        return None


def generate_with_groq(heading, h2_headings, keywords, word_count, para_length, client):
    """Generate article using Groq"""
    if not client:
        return None

    h2_list = '\n'.join([f"- {h2}" for h2 in h2_headings if h2.strip()])

    prompt = f"""Write a comprehensive SEO article.

H1: {heading}

H2 Sub-headings:
{h2_list if h2_list else 'Create appropriate sub-headings'}

Keywords: {keywords}
Target: {word_count} words
Paragraph length: {para_length} words

Write a well-structured article, prefixed H2 headings with "## ". Make it approximately {word_count} words.

Article:"""

    for model_name in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are an expert SEO content writer."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=min(word_count * 2, 1500),
                temperature=0.7
            )
            content = response.choices[0].message.content
            if content and content.strip():
                return content
        except Exception as e:
            print(f"⚠️ Groq ({model_name}) failed: {e}")
            continue
    print("❌ Groq generate error: all models failed")
    return None


# ==================== COHERE ====================
def init_cohere():
    """Initialize Cohere client using ClientV2"""
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        print("❌ Cohere API key not found")
        return None

    try:
        client = cohere.ClientV2(api_key=api_key)
        print("✅ Cohere initialized")
        return client
    except Exception as e:
        print(f"❌ Cohere error: {e}")
        return None


def generate_with_cohere(heading, h2_headings, keywords, word_count, para_length, client):
    """Generate article using Cohere ClientV2"""
    if not client:
        return None

    h2_list = '\n'.join([f"- {h2}" for h2 in h2_headings if h2.strip()])

    prompt = f"""Write a detailed SEO article.

H1: {heading}

H2 Sub-headings:
{h2_list if h2_list else 'Create relevant sub-headings'}

Keywords: {keywords}
Target: {word_count} words
Paragraph length: {para_length} words

Write a professional article, prefixed H2 headings with "## ". Make it approximately {word_count} words.

Article:"""

    for model_name in ("command-r-plus-08-2024", "command-a-03-2025"):
        try:
            response = client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=min(word_count * 2, 1500)
            )
            text = response.message.content[0].text
            if text and text.strip():
                return text
        except Exception as e:
            print(f"⚠️ Cohere ({model_name}) failed: {e}")
            continue
    print("❌ Cohere generate error: all models failed")
    return None


# ==================== SAMBANOVA ====================
def init_sambanova():
    """Initialize SambaNova client"""
    api_key = os.getenv("SAMBANOVA_API_KEY")
    if not api_key:
        print("❌ SambaNova API key not found")
        return None

    try:
        client = OpenAI(
            base_url="https://api.sambanova.ai/v1",
            api_key=api_key,
        )
        print("✅ SambaNova initialized")
        return client
    except Exception as e:
        print(f"❌ SambaNova error: {e}")
        return None


def generate_with_sambanova(heading, h2_headings, keywords, word_count, para_length, client):
    """Generate article using SambaNova"""
    if not client:
        return None

    h2_list = '\n'.join([f"- {h2}" for h2 in h2_headings if h2.strip()])

    prompt = f"""Write a comprehensive SEO article.

H1: {heading}

H2 Sub-headings:
{h2_list if h2_list else 'Create appropriate sub-headings'}

Keywords: {keywords}
Target: {word_count} words
Paragraph length: {para_length} words

Write a professional, well-structured article, prefixed H2 headings with "## ". Make it approximately {word_count} words.

Article:"""

    for model_name in ("Meta-Llama-3.3-70B-Instruct", "Meta-Llama-3.1-8B-Instruct"):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a professional SEO content creator."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=min(word_count * 2, 1500),
                temperature=0.7
            )
            content = response.choices[0].message.content
            if content and content.strip():
                return content
        except Exception as e:
            print(f"⚠️ SambaNova ({model_name}) failed: {e}")
            continue
    print("❌ SambaNova generate error: all models failed")
    return None


# ==================== EXPORT FUNCTIONS ====================
__all__ = [
    'init_google_model',
    'init_openrouter',
    'init_groq',
    'init_cohere',
    'init_sambanova',
    'generate_with_google',
    'generate_with_openrouter',
    'generate_with_groq',
    'generate_with_cohere',
    'generate_with_sambanova'
]