import os
import time
import requests
import cohere

# ============================================================
# COMMON SETTINGS
# ============================================================

REQUEST_TIMEOUT = 120


def _get_config_value(*names):
    """
    Get configuration value from:
    1. Environment variables
    2. Streamlit secrets

    This works both locally and on Streamlit Cloud.
    """

    # --------------------------------------------------------
    # First: environment variables
    # --------------------------------------------------------

    for name in names:
        value = os.getenv(name)

        if value:
            value = str(value).strip()

            if value:
                return value

    # --------------------------------------------------------
    # Second: Streamlit secrets
    # --------------------------------------------------------

    try:
        import streamlit as st

        for name in names:

            try:
                value = st.secrets.get(name)

                if value:
                    value = str(value).strip()

                    if value:
                        return value

            except Exception:
                pass

    except Exception:
        pass

    return None


# ============================================================
# GENERIC HTTP HELPERS
# ============================================================

def _post_json(
    url,
    headers,
    payload,
    provider_name="API"
):
    """
    Generic POST helper with useful error handling.
    """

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
                f"{provider_name} HTTP "
                f"{response.status_code}: "
                f"{error_data}"
            )

        try:
            return response.json()

        except Exception:
            raise RuntimeError(
                f"{provider_name} returned "
                f"an invalid JSON response"
            )

    except requests.exceptions.Timeout:

        raise RuntimeError(
            f"{provider_name} request timed out"
        )

    except requests.exceptions.RequestException as e:

        raise RuntimeError(
            f"{provider_name} connection error: {e}"
        )


def _extract_openai_style_text(data):
    """
    Extract text from OpenAI-compatible
    chat completion response.
    """

    try:

        choices = data.get(
            "choices",
            []
        )

        if not choices:
            return None

        message = choices[0].get(
            "message",
            {}
        )

        content = message.get(
            "content"
        )

        if content:

            return str(
                content
            ).strip()

    except Exception:
        pass

    return None


# ============================================================
# GOOGLE GEMINI
# ============================================================

def init_google_model():
    """
    Initialize Google Gemini.

    Supports:

        GOOGLE_API_KEY
        GEMINI_API_KEY

    Works with both:

        Local .env
        Streamlit Cloud Secrets
    """

    api_key = _get_config_value(
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY"
    )

    if not api_key:

        print(
            "❌ Gemini API key not found."
        )

        print(
            "Add GOOGLE_API_KEY "
            "or GEMINI_API_KEY "
            "to Streamlit Secrets."
        )

        return None

    print(
        "✅ Google Gemini API key detected"
    )

    return api_key


def _gemini_generate_with_retry(
    api_key,
    prompt,
    models=(
        "gemini-3.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ),
    max_retries=2,
    base_delay=2
):
    """
    Generate content using Gemini REST API.

    Uses current Gemini models and automatically
    tries another model if one is unavailable.
    """

    if not api_key:

        return None

    last_error = None

    # --------------------------------------------------------
    # Try each Gemini model
    # --------------------------------------------------------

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

        # ----------------------------------------------------
        # Retry temporary errors
        # ----------------------------------------------------

        for attempt in range(
            max_retries
        ):

            try:

                print(
                    f"🔄 Trying Gemini model: "
                    f"{model_name}"
                )

                data = _post_json(
                    url,
                    headers,
                    payload,
                    f"Gemini ({model_name})"
                )

                # ------------------------------------------------
                # Extract candidates
                # ------------------------------------------------

                candidates = data.get(
                    "candidates",
                    []
                )

                if not candidates:

                    # Sometimes Gemini returns an error/
                    # block reason without normal text.

                    prompt_feedback = data.get(
                        "promptFeedback"
                    )

                    error_message = (
                        "Gemini returned no candidates"
                    )

                    if prompt_feedback:

                        error_message += (
                            f". Prompt feedback: "
                            f"{prompt_feedback}"
                        )

                    last_error = error_message

                    print(
                        f"⚠️ {error_message}"
                    )

                    break

                # ------------------------------------------------
                # Extract parts
                # ------------------------------------------------

                candidate = candidates[0]

                content = candidate.get(
                    "content",
                    {}
                )

                parts = content.get(
                    "parts",
                    []
                )

                text_parts = []

                for part in parts:

                    text = part.get(
                        "text"
                    )

                    if text:

                        text_parts.append(
                            str(text)
                        )

                text = "\n".join(
                    text_parts
                ).strip()

                if text:

                    print(
                        f"✅ Gemini generated "
                        f"using {model_name}"
                    )

                    return text

                # ------------------------------------------------
                # Empty response
                # ------------------------------------------------

                finish_reason = candidate.get(
                    "finishReason"
                )

                last_error = (
                    "Gemini returned an empty response"
                )

                if finish_reason:

                    last_error += (
                        f". Finish reason: "
                        f"{finish_reason}"
                    )

                print(
                    f"⚠️ {last_error}"
                )

                break

            except Exception as e:

                last_error = e

                error_string = str(e)

                print(
                    f"⚠️ Gemini "
                    f"({model_name}) error:"
                )

                print(
                    error_string
                )

                # ----------------------------------------------
                # Temporary errors
                # ----------------------------------------------

                temporary_error = (

                    "429" in error_string
                    or
                    "500" in error_string
                    or
                    "502" in error_string
                    or
                    "503" in error_string
                    or
                    "504" in error_string
                    or
                    "UNAVAILABLE"
                    in error_string
                    or
                    "RESOURCE_EXHAUSTED"
                    in error_string
                )

                if temporary_error:

                    wait = (
                        base_delay
                        *
                        (
                            2 ** attempt
                        )
                    )

                    print(
                        f"⏳ Retrying in "
                        f"{wait} seconds..."
                    )

                    time.sleep(
                        wait
                    )

                    continue

                # ----------------------------------------------
                # Authentication / permission /
                # model errors
                # ----------------------------------------------

                print(
                    f"➡️ Moving to next "
                    f"Gemini model..."
                )

                break

    # --------------------------------------------------------
    # All models failed
    # --------------------------------------------------------

    print(
        "❌ Gemini generation failed."
    )

    print(
        f"Last Gemini error: "
        f"{last_error}"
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
    """
    Generate article using Google Gemini.
    """

    if not client:

        print(
            "❌ Gemini client/API key "
            "is not available."
        )

        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2 and h2.strip()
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
- Do not add unnecessary explanations before the article.
- Return the article directly.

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
    """
    Initialize OpenRouter.
    """

    api_key = _get_config_value(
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

    return api_key


def _fetch_openrouter_free_models():
    """
    Get currently available free
    OpenRouter models.
    """

    try:

        response = requests.get(
            "https://openrouter.ai/api/v1/models",
            timeout=20
        )

        if response.status_code != 200:

            print(
                f"⚠️ OpenRouter model list "
                f"HTTP {response.status_code}"
            )

            return []

        data = response.json()

        free_models = []

        for model in data.get(
            "data",
            []
        ):

            model_id = model.get(
                "id"
            )

            pricing = model.get(
                "pricing",
                {}
            )

            try:

                prompt_price = float(
                    pricing.get(
                        "prompt",
                        "1"
                    )
                    or "1"
                )

                completion_price = float(
                    pricing.get(
                        "completion",
                        "1"
                    )
                    or "1"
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
    """
    Generate article using OpenRouter REST API.
    """

    if not client:

        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2 and h2.strip()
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

        "Authorization":
            f"Bearer {client}",

        "Content-Type":
            "application/json",

        "HTTP-Referer":
            "https://localhost",

        "X-Title":
            "AI Content Generator Pro"
    }

    last_error = None

    for model_name in candidate_models:

        payload = {

            "model":
                model_name,

            "messages": [

                {
                    "role":
                        "system",

                    "content":
                        "You are a professional "
                        "SEO content writer."
                },

                {
                    "role":
                        "user",

                    "content":
                        prompt
                }

            ],

            "temperature":
                0.7,

            "max_tokens":
                min(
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
                f"⚠️ OpenRouter "
                f"({model_name}) failed: {e}"
            )

            continue

    print(
        "❌ OpenRouter generation failed."
    )

    print(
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

    api_key = _get_config_value(
        "GROQ_API_KEY"
    )

    if not api_key:

        print(
            "❌ Groq API key not found"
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
    """
    Generate article using Groq REST API.
    """

    if not client:

        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2 and h2.strip()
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

    models = [

        "openai/gpt-oss-20b",

        "openai/gpt-oss-120b"

    ]

    headers = {

        "Authorization":
            f"Bearer {client}",

        "Content-Type":
            "application/json"

    }

    for model_name in models:

        payload = {

            "model":
                model_name,

            "messages": [

                {
                    "role":
                        "system",

                    "content":
                        "You are an expert SEO "
                        "content writer."
                },

                {
                    "role":
                        "user",

                    "content":
                        prompt
                }

            ],

            "temperature":
                0.7,

            "max_tokens":
                min(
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
                    f"✅ Groq generated "
                    f"using {model_name}"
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
    """
    Initialize Cohere ClientV2.
    """

    api_key = _get_config_value(
        "COHERE_API_KEY"
    )

    if not api_key:

        print(
            "❌ Cohere API key not found"
        )

        return None

    try:

        client = cohere.ClientV2(
            api_key=api_key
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
    """
    Generate article using Cohere.
    """

    if not client:

        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2 and h2.strip()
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
                        "role":
                            "user",

                        "content":
                            prompt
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

            if (
                response
                and response.message
            ):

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

                    content = "\n".join(
                        text_parts
                    ).strip()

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
                f"⚠️ Cohere "
                f"({model_name}) failed: {e}"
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

    api_key = _get_config_value(
        "SAMBANOVA_API_KEY"
    )

    if not api_key:

        print(
            "❌ SambaNova API key not found"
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
    """
    Generate article using SambaNova REST API.
    """

    if not client:

        return None

    h2_list = "\n".join(
        [
            f"- {h2}"
            for h2 in h2_headings
            if h2 and h2.strip()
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

    models = [

        "Meta-Llama-3.3-70B-Instruct",

        "gpt-oss-120b",

        "DeepSeek-V3.1"

    ]

    headers = {

        "Authorization":
            f"Bearer {client}",

        "Content-Type":
            "application/json"

    }

    last_error = None

    for model_name in models:

        payload = {

            "model":
                model_name,

            "messages": [

                {
                    "role":
                        "system",

                    "content":
                        "You are a professional "
                        "SEO content creator."
                },

                {
                    "role":
                        "user",

                    "content":
                        prompt
                }

            ],

            "temperature":
                0.7,

            "max_tokens":
                min(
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
                f"⚠️ SambaNova "
                f"({model_name}) failed: {e}"
            )

            continue

    print(
        "❌ SambaNova generation failed."
    )

    print(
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