import re
import requests


def _clean_query(query):
    clean_query = re.sub(r'[^\w\s-]', '', query or '')
    return ' '.join(clean_query.split()[:5])


def _pexels_search_one(query, api_key, per_page=1):
    """Search Pexels for a single query, return list of {url, alt} dicts."""
    if not api_key or not query:
        return []

    url = "https://api.pexels.com/v1/search"
    headers = {
        "Authorization": api_key,
        "User-Agent": "AI Content Generator/1.0"
    }
    params = {
        "query": _clean_query(query),
        "per_page": per_page,
        "orientation": "landscape",
        "size": "medium"
    }

    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        if response.status_code != 200:
            print(f"Pexels API error ({query}): {response.status_code}")
            return []

        photos = response.json().get("photos", [])
        results = []
        for photo in photos[:per_page]:
            src = photo.get("src", {})
            img_url = src.get("medium") or src.get("original")
            if not img_url:
                continue
            alt = (photo.get("alt") or "").strip() or f"Photo related to {query}"
            results.append({"url": img_url, "alt": alt})
        return results

    except requests.exceptions.Timeout:
        print(f"Pexels API timeout for query: {query}")
        return []
    except Exception as e:
        print(f"Pexels API error ({query}): {e}")
        return []


def search_pexels(query, api_key, per_page=3):
    """
    Search for images on Pexels using a single query.
    Returns a list of dicts: {"url": <image_url>, "alt": <short description>}
    """
    return _pexels_search_one(query, api_key, per_page=per_page)


def search_images_for_headings(h2_headings, api_key, base_query=None, max_images=3):
    """
    Search one relevant image PER H2 HEADING, so each section of the
    article can get its own contextual image instead of one generic
    image for the whole article.

    - h2_headings: list of H2 heading strings
    - base_query: optional context (e.g. the H1 title) prepended to each
      heading's search query for more relevant results
    - Returns a dict: {heading_text: {"url": ..., "alt": ...}}
      (only headings that returned a result are included)
    """
    if not api_key:
        return {}

    headings = [h.strip() for h in (h2_headings or []) if h and h.strip()]
    images = {}

    for heading in headings:
        if len(images) >= max_images:
            break

        query = f"{base_query} {heading}" if base_query else heading
        found = _pexels_search_one(query, api_key, per_page=1)

        if not found and base_query:
            # combined query found nothing - retry with just the heading
            found = _pexels_search_one(heading, api_key, per_page=1)

        if found:
            images[heading] = found[0]

    return images


def get_image_alt_text(article_text, image_index):
    """Fallback alt text generator, used only if Pexels didn't return one."""
    sentences = article_text.split('.')[:3]
    context = '. '.join(sentences)
    return f"Image {image_index + 1} related to: {context[:100]}..."