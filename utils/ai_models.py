
import os
import time
import requests
import cohere

# ============================================================
# COMMON SETTINGS
# ============================================================

REQUEST_TIMEOUT = 120


def _post_json(url, headers, payload, provider_name="API"):
    """Generic POST helper with useful error handling."""
    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
            except Exception:
                error_data = response.text

            raise RuntimeError(
                f"{provider_name} HTTP {response.status_code}: {error_data}"
            )

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError(f"{provider_name} request timed out")

    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"{provider_name} connection error: {e}"
        )


def _extract_openai_style_text(data):
    """Extract text from OpenAI-compatible chat completion response."""
    try:
        choices = data.get("choices", [])

        if not choices:
            return None

        message = choices[0].get("message", {})
        content = message.get("content")

        if content:
            return content.strip()

    except Exception:
        pass

    return None


# ============================================================
# GOOGLE GEMINI
# ============================================================

def init_google_model():
    """
    Initialize Gemini.

    Supports both:
        GOOGLE_API_KEY
        GEMINI_API_KEY

    GOOGLE_API_KEY is checked first to preserve compatibility
    with the existing project configuration.
    """

    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )

    if not api_key:
        print(
            "❌ Google Gemini API key not found. "
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in .env"
        )
        return None

    api_key = api_key.strip()

    if not api_key:
        print("❌ Google Gemini API key is empty")
        return None

    print("✅ Google Gemini client ready")

    # Return the API key itself.
    # Generation is performed through REST.
    return api_key


def _gemini_generate_with_retry(
    api_key,
    prompt,
    models=(
        "gemini-2.5-flash",
        "gemini-2.0-flash"
    ),
    max_retries=3,
    base_delay=2
):
    """
    Generate content using Gemini REST API.

    Tries the configured Gemini models.
    Temporary errors are retried.
    Authentication/model errors move to the next model.
    """

    if not api_key:
        return None

    last_error = None

    for model_name in models:

        url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{model_name}:generateContent"
        )

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        }

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 8192
            }
        }

        for attempt in range(max_retries):

            try:

                data = _post_json(
                    url,
                    headers,
                    payload,
                    f"Gemini ({model_name})"
                )

                candidates = data.get(
                    "candidates",
                    []
                )

                if candidates:

                    parts = (
                        candidates[0]
                        .get("content", {})
                        .get("parts", [])
                    )

                    text_parts = []

                    for part in parts:

                        text = part.get("text")

                        if text:
                            text_parts.append(text)

                    text = "\n".join(
                        text_parts
                    ).strip()

                    if text:

                        print(
                            f"✅ Gemini generated using "
                            f"{model_name}"
                        )

                        return text

                last_error = "Empty Gemini response"

            except Exception as e:

                last_error = e
                error_string = str(e)

                # Retry temporary errors
                if (
                    "429" in error_string
                    or "500" in error_string
                    or "502" in error_string
                    or "503" in error_string
                    or "504" in error_string
                    or "UNAVAILABLE" in error_string
                ):

                    wait = base_delay * (
                        2 ** attempt
                    )

                    print(
                        f"⏳ Gemini ({model_name}) "
                        f"temporary error. "
                        f"Retrying in {wait}s..."
                    )

                    time.sleep(wait)

                    continue

                # Authentication/model errors:
                # move to the next model.
                print(
                    f"⚠️ Gemini ({model_name}) "
                    f"error: {e}"
                )

                break

    print(
        f"❌ Gemini generation failed. "
        f"Last error: {last_error}"
    )

    return None


def generate_with_google(
    heading,
    h2_headings,
    keywords,
    word_count,
    para_length,
    client
):
    """Generate article using Google Gemini."""

    if not client:
        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2.strip()
        ]
    )

    prompt = f"""
Write a comprehensive, well-structured SEO article.

H1:
{heading}

H2 Sub-headings:
{h2_list if h2_list else "Create relevant sub-headings"}

Keywords:
{keywords}

Target word count:
{word_count}

Paragraph length:
{para_length} words

Requirements:
- Use the exact H2 headings provided.
- Prefix H2 headings with "## ".
- Make the article professional and informative.
- Naturally include the provided keywords.
- Avoid keyword stuffing.
- Aim for approximately {word_count} words.

Article:
"""

    return _gemini_generate_with_retry(
        client,
        prompt
    )


# ============================================================
# OPENROUTER
# ============================================================

def init_openrouter():
    """Initialize OpenRouter without OpenAI SDK."""

    api_key = os.getenv(
        "OPENROUTER_API_KEY"
    )

    if not api_key:
        print(
            "❌ OpenRouter API key not found"
        )
        return None

    print(
        "✅ OpenRouter initialized"
    )

    return api_key.strip()


def _fetch_openrouter_free_models():
    """
    Get currently available free OpenRouter models.
    """

    try:

        response = requests.get(
            "https://openrouter.ai/api/v1/models",
            timeout=20
        )

        if response.status_code != 200:

            print(
                f"⚠️ OpenRouter model list HTTP "
                f"{response.status_code}"
            )

            return []

        data = response.json()

        free_models = []

        for model in data.get(
            "data",
            []
        ):

            model_id = model.get("id")
            pricing = model.get(
                "pricing",
                {}
            )

            try:

                prompt_price = float(
                    pricing.get(
                        "prompt",
                        "1"
                    ) or "1"
                )

                completion_price = float(
                    pricing.get(
                        "completion",
                        "1"
                    ) or "1"
                )

            except (
                TypeError,
                ValueError
            ):

                continue

            if (
                model_id
                and prompt_price == 0
                and completion_price == 0
            ):

                free_models.append(
                    model_id
                )

        return free_models

    except Exception as e:

        print(
            f"⚠️ Could not fetch "
            f"OpenRouter models: {e}"
        )

        return []


def generate_with_openrouter(
    heading,
    h2_headings,
    keywords,
    word_count,
    para_length,
    client
):
    """Generate article using OpenRouter REST API."""

    if not client:
        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2.strip()
        ]
    )

    prompt = f"""
Write a detailed SEO article.

H1:
{heading}

H2 Sub-headings:
{h2_list if h2_list else "Create relevant sub-headings"}

Keywords:
{keywords}

Target:
{word_count} words

Paragraph length:
{para_length} words

Requirements:
- Use the exact H2 headings.
- Prefix H2 headings with "## ".
- Write naturally.
- Optimize for SEO.
- Avoid keyword stuffing.
- Aim for approximately {word_count} words.

Article:
"""

    free_models = (
        _fetch_openrouter_free_models()
    )

    candidate_models = [
        "openrouter/free"
    ]

    for model in free_models:

        if model not in candidate_models:

            candidate_models.append(
                model
            )

        if len(candidate_models) >= 7:
            break

    headers = {
        "Authorization": (
            f"Bearer {client}"
        ),
        "Content-Type": (
            "application/json"
        ),
        "HTTP-Referer": (
            "http://localhost:8501"
        ),
        "X-Title": (
            "AI Content Generator Pro"
        )
    }

    last_error = None

    for model_name in candidate_models:

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a professional "
                        "SEO content writer."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "max_tokens": min(
                max(
                    word_count * 2,
                    1000
                ),
                8000
            )
        }

        try:

            data = _post_json(
                "https://openrouter.ai/api/v1/"
                "chat/completions",
                headers,
                payload,
                f"OpenRouter ({model_name})"
            )

            content = (
                _extract_openai_style_text(
                    data
                )
            )

            if content:

                print(
                    f"✅ OpenRouter generated "
                    f"using {model_name}"
                )

                return content

            print(
                f"⚠️ OpenRouter ({model_name}) "
                f"returned empty response"
            )

        except Exception as e:

            last_error = e

            print(
                f"⚠️ OpenRouter ({model_name}) "
                f"failed: {e}"
            )

            continue

    print(
        f"❌ OpenRouter generation failed. "
        f"Last error: {last_error}"
    )

    return None


# ============================================================
# GROQ
# ============================================================

def init_groq():
    """
    Initialize Groq using REST API.
    """

    api_key = os.getenv(
        "GROQ_API_KEY"
    )

    if not api_key:

        print(
            "❌ Groq API key not found"
        )

        return None

    api_key = api_key.strip()

    if not api_key:

        print(
            "❌ Groq API key is empty"
        )

        return None

    print(
        "✅ Groq initialized"
    )

    return api_key


def generate_with_groq(
    heading,
    h2_headings,
    keywords,
    word_count,
    para_length,
    client
):
    """Generate article using Groq REST API."""

    if not client:
        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2.strip()
        ]
    )

    prompt = f"""
Write a comprehensive SEO article.

H1:
{heading}

H2 Sub-headings:
{h2_list if h2_list else "Create appropriate sub-headings"}

Keywords:
{keywords}

Target:
{word_count} words

Paragraph length:
{para_length} words

Requirements:
- Use exact H2 headings.
- Prefix H2 headings with "## ".
- Professional and informative writing.
- Natural keyword usage.
- Avoid keyword stuffing.
- Aim for approximately {word_count} words.

Article:
"""

    # Current supported Groq models
    models = [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b"
    ]

    headers = {
        "Authorization": (
            f"Bearer {client}"
        ),
        "Content-Type": (
            "application/json"
        )
    }

    for model_name in models:

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert SEO "
                        "content writer."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "max_tokens": min(
                max(
                    word_count * 2,
                    1000
                ),
                8000
            )
        }

        try:

            data = _post_json(
                "https://api.groq.com/openai/v1/"
                "chat/completions",
                headers,
                payload,
                f"Groq ({model_name})"
            )

            content = (
                _extract_openai_style_text(
                    data
                )
            )

            if content:

                print(
                    f"✅ Groq generated using "
                    f"{model_name}"
                )

                return content

        except Exception as e:

            print(
                f"⚠️ Groq ({model_name}) "
                f"failed: {e}"
            )

            continue

    print(
        "❌ Groq generation failed"
    )

    return None


# ============================================================
# COHERE
# ============================================================

def init_cohere():
    """Initialize Cohere ClientV2."""

    api_key = os.getenv(
        "COHERE_API_KEY"
    )

    if not api_key:

        print(
            "❌ Cohere API key not found"
        )

        return None

    try:

        client = cohere.ClientV2(
            api_key=api_key.strip()
        )

        print(
            "✅ Cohere initialized"
        )

        return client

    except Exception as e:

        print(
            f"❌ Cohere error: {e}"
        )

        return None


def generate_with_cohere(
    heading,
    h2_headings,
    keywords,
    word_count,
    para_length,
    client
):
    """Generate article using Cohere."""

    if not client:
        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2.strip()
        ]
    )

    prompt = f"""
Write a detailed SEO article.

H1:
{heading}

H2 Sub-headings:
{h2_list if h2_list else "Create relevant sub-headings"}

Keywords:
{keywords}

Target:
{word_count} words

Paragraph length:
{para_length} words

Requirements:
- Use exact H2 headings.
- Prefix H2 headings with "## ".
- Write professionally.
- Naturally include keywords.
- Avoid keyword stuffing.
- Aim for approximately {word_count} words.

Article:
"""

    models = [
        "command-r-plus-08-2024",
        "command-a-03-2025"
    ]

    for model_name in models:

        try:

            response = client.chat(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=min(
                    max(
                        word_count * 2,
                        1000
                    ),
                    8000
                ),
                temperature=0.7
            )

            content = None

            if response and response.message:

                message_content = (
                    response.message.content
                )

                if isinstance(
                    message_content,
                    list
                ):

                    text_parts = []

                    for item in message_content:

                        if hasattr(
                            item,
                            "text"
                        ):

                            text_parts.append(
                                item.text
                            )

                        elif isinstance(
                            item,
                            dict
                        ):

                            if item.get("text"):

                                text_parts.append(
                                    item["text"]
                                )

                    content = (
                        "\n".join(
                            text_parts
                        ).strip()
                    )

                elif isinstance(
                    message_content,
                    str
                ):

                    content = (
                        message_content.strip()
                    )

            if content:

                print(
                    f"✅ Cohere generated "
                    f"using {model_name}"
                )

                return content

        except Exception as e:

            print(
                f"⚠️ Cohere ({model_name}) "
                f"failed: {e}"
            )

            continue

    print(
        "❌ Cohere generation failed"
    )

    return None


# ============================================================
# SAMBANOVA
# ============================================================

def init_sambanova():
    """
    Initialize SambaNova using REST API.
    """

    api_key = os.getenv(
        "SAMBANOVA_API_KEY"
    )

    if not api_key:

        print(
            "❌ SambaNova API key not found"
        )

        return None

    api_key = api_key.strip()

    if not api_key:

        print(
            "❌ SambaNova API key is empty"
        )

        return None

    print(
        "✅ SambaNova initialized"
    )

    return api_key


def generate_with_sambanova(
    heading,
    h2_headings,
    keywords,
    word_count,
    para_length,
    client
):
    """Generate article using SambaNova REST API."""

    if not client:
        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2.strip()
        ]
    )

    prompt = f"""
Write a comprehensive SEO article.

H1:
{heading}

H2 Sub-headings:
{h2_list if h2_list else "Create appropriate sub-headings"}

Keywords:
{keywords}

Target:
{word_count} words

Paragraph length:
{para_length} words

Requirements:
- Use exact H2 headings.
- Prefix H2 headings with "## ".
- Professional and informative.
- Naturally use keywords.
- Avoid keyword stuffing.
- Aim for approximately {word_count} words.

Article:
"""

    # Current SambaCloud production models.
    #
    # First model preserves your existing working
    # integration.
    #
    # Second model replaces the deprecated
    # Meta-Llama-3.1-8B-Instruct.
    models = [
        "Meta-Llama-3.3-70B-Instruct",
        "gpt-oss-120b",
        "DeepSeek-V3.1"
    ]

    headers = {
        "Authorization": (
            f"Bearer {client}"
        ),
        "Content-Type": (
            "application/json"
        )
    }

    last_error = None

    for model_name in models:

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a professional "
                        "SEO content creator."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "max_tokens": min(
                max(
                    word_count * 2,
                    1000
                ),
                8000
            )
        }

        try:

            data = _post_json(
                "https://api.sambanova.ai/v1/"
                "chat/completions",
                headers,
                payload,
                f"SambaNova ({model_name})"
            )

            content = (
                _extract_openai_style_text(
                    data
                )
            )

            if content:

                print(
                    f"✅ SambaNova generated "
                    f"using {model_name}"
                )

                return content

        except Exception as e:

            last_error = e

            print(
                f"⚠️ SambaNova ({model_name}) "
                f"failed: {e}"
            )

            # Continue to next current model.
            continue

    print(
        f"❌ SambaNova generation failed. "
        f"Last error: {last_error}"
    )

    return None


# ============================================================
# EXPORT
# ============================================================

__all__ = [
    "init_google_model",
    "init_openrouter",
    "init_groq",
    "init_cohere",
    "init_sambanova",
    "generate_with_google",
    "generate_with_openrouter",
    "generate_with_groq",
    "generate_with_cohere",
    "generate_with_sambanova"
]
