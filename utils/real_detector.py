"""
Real AI-content detection via Sapling.ai's free-tier Detector API.

Setup (one-time, free, ~2 minutes):
  1. Sign up at https://sapling.ai (free account, no card needed)
  2. Go to your dashboard -> API keys -> copy your key
  3. Add to your .env file:  SAPLING_API_KEY=your_key_here

Without a key configured, this module returns (None, False) and the app
falls back to the local simulated heuristic - clearly labeled as such in
the UI so you always know whether a score is real or estimated.
"""
import os
import requests


def real_ai_detection(text):
    """
    Returns (score_0_to_100, is_real).
    is_real=True  -> score came from Sapling's real detector
    is_real=False -> no API key configured, or the API call failed
    """
    api_key = os.getenv("SAPLING_API_KEY")
    if not api_key or not text or not text.strip():
        return None, False

    try:
        response = requests.post(
            "https://api.sapling.ai/api/v1/aidetect",
            json={"key": api_key, "text": text[:2000]},  # free tier text limit
            timeout=15
        )
        if response.status_code == 200:
            data = response.json()
            score = data.get("score")
            if score is not None:
                return round(score * 100), True
            print("⚠️ Sapling response missing 'score' field")
        else:
            print(f"⚠️ Sapling API error {response.status_code}: {response.text[:200]}")
    except requests.exceptions.Timeout:
        print("⚠️ Sapling API timeout")
    except Exception as e:
        print(f"⚠️ Sapling API request failed: {e}")

    return None, False