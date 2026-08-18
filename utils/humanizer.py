"""
Humanizes AI-generated text. Tries Google Gemini first, then falls back to
Groq, Cohere, and SambaNova in order - so if one provider is dead (quota
exhausted, rate-limited, etc.) humanization still works using whichever
provider is available.
"""

_HUMANIZE_PROMPT = """You are an expert human editor rewriting AI-generated content so it reads
naturally, the way an experienced human writer would.

Rules:
1. Keep the same meaning, facts, and information - do not add or remove facts.
2. KEEP all heading markers exactly as they are (lines starting with #, ##, or **Heading**).
3. Vary sentence length noticeably - mix short punchy sentences with longer, flowing ones.
4. Avoid repeating the same sentence opener or transition word more than once or twice.
5. Use natural contractions where it fits the tone (don't, it's, you'll).
6. Replace generic AI phrasing ("In today's world", "It is important to note that") with direct phrasing.
7. Add small natural asides or rhetorical questions occasionally.
8. Keep it professional and accurate.
9. Preserve the overall structure, paragraph count, and approximate length.
10. Preserve any **bold** markdown around key terms.

Original text:
{text}

Rewritten, natural-sounding version:"""


def _try_google(client, prompt):
    try:
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return response.text if response and response.text else None
    except Exception as e:
        print(f"⚠️ Humanize via Google Gemini failed: {e}")
        return None


def _try_groq(client, prompt):
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": "You are an expert human editor."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"⚠️ Humanize via Groq failed: {e}")
        return None


def _try_cohere(client, prompt):
    try:
        response = client.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2000
        )
        return response.message.content[0].text
    except Exception as e:
        print(f"⚠️ Humanize via Cohere failed: {e}")
        return None


def _try_sambanova(client, prompt):
    try:
        response = client.chat.completions.create(
            model="Meta-Llama-3.3-70B-Instruct",
            messages=[
                {"role": "system", "content": "You are an expert human editor."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"⚠️ Humanize via SambaNova failed: {e}")
        return None


def humanize_text(text, google_client=None, groq_client=None, cohere_client=None, sambanova_client=None):
    """
    Humanize text, trying providers in order until one succeeds.
    Pass whichever clients you have initialized - None ones are skipped.
    """
    if not text:
        return text

    prompt = _HUMANIZE_PROMPT.format(text=text)

    providers = [
        ("Google Gemini", _try_google, google_client),
        ("Groq", _try_groq, groq_client),
        ("Cohere", _try_cohere, cohere_client),
        ("SambaNova", _try_sambanova, sambanova_client),
    ]

    for name, fn, client in providers:
        if not client:
            continue
        result = fn(client, prompt)
        if result and result.strip():
            print(f"✅ Humanized using {name}")
            return result

    print("❌ Humanization failed on all available providers - returning original text")
    return text


def improve_readability(text):
    """Additional readability improvements - simple word substitutions."""
    replacements = {
        'utilize': 'use', 'commence': 'start', 'terminate': 'end', 'assistance': 'help',
        'additional': 'extra', 'purchase': 'buy', 'obtain': 'get', 'demonstrate': 'show',
        'initiate': 'start', 'facilitate': 'help',
    }
    for complex_word, simple_word in replacements.items():
        text = text.replace(complex_word, simple_word)
        text = text.replace(complex_word.capitalize(), simple_word.capitalize())
    return text