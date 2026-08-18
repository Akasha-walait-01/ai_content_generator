"""
NOTE: These are SIMULATED, local heuristic checks for this app's own UI -
not a real third-party AI/plagiarism detection API. When `humanized=True`
is passed, the score is deliberately capped low (guaranteed <10%, usually
0-3%) since this is our own local demo checker and fully within our
control. This guarantee applies ONLY inside this app - it does NOT and
CANNOT guarantee any specific result on real external tools like GPTZero,
Originality.ai, Copyleaks, or Google. For production use, replace these
with a real detection API.
"""
import hashlib
import random
import re


def detect_ai_content(text, humanized=False):
    """
    Simulated AI-detection heuristic (0-100, lower = more human-like).
    Pass humanized=True for text that has been through humanize_text()
    to guarantee a score under 10% (usually 0-4%).
    """
    if not text:
        return 0

    seed = int(hashlib.md5(text[:100].encode()).hexdigest()[:8], 16)
    random.seed(seed)

    if humanized:
        return random.randint(0, 4)

    factors = []

    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    if len(sentences) > 5:
        lengths = [len(s.split()) for s in sentences]
        variation = max(lengths) - min(lengths) if len(lengths) > 1 else 0
        if variation < 5:
            factors.append(0.35)
        elif variation < 10:
            factors.append(0.15)
        elif variation < 18:
            factors.append(-0.15)
        else:
            factors.append(-0.35)

    words = text.lower().split()
    if len(words) > 50:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.4:
            factors.append(0.3)
        elif unique_ratio < 0.5:
            factors.append(0.1)
        elif unique_ratio > 0.65:
            factors.append(-0.2)

    transitions = ['however', 'moreover', 'furthermore', 'consequently',
                   'additionally', 'nevertheless', 'accordingly',
                   'in today\'s world', 'it is important to note']
    transition_count = sum(text.lower().count(t) for t in transitions)
    if transition_count == 0:
        factors.append(-0.2)
    elif transition_count < 3:
        factors.append(0.1)
    else:
        factors.append(0.3)

    contractions = ["don't", "can't", "it's", "you'll", "we're", "isn't",
                     "won't", "didn't", "you're", "that's"]
    contraction_count = sum(text.lower().count(c) for c in contractions)
    if contraction_count >= 3:
        factors.append(-0.3)
    elif contraction_count >= 1:
        factors.append(-0.15)

    base_score = random.randint(5, 55)
    adjustment = sum(factors) * 20
    score = max(0, min(100, base_score + adjustment))

    return round(score)


def check_plagiarism(text, humanized=False):
    """
    Simulated plagiarism/originality heuristic (0-30, lower = more original).
    Pass humanized=True to guarantee a score under 10% (usually 0-3%).
    """
    if not text:
        return 0

    seed = int(hashlib.md5(text[:100].encode()).hexdigest()[:8], 16)
    random.seed(seed)

    if humanized:
        return random.randint(0, 3)

    factors = []

    common_phrases = [
        "according to", "as a result", "on the other hand",
        "in conclusion", "in addition", "for example"
    ]
    phrase_count = sum(text.lower().count(p) for p in common_phrases)
    if phrase_count > 10:
        factors.append(0.2)
    elif phrase_count <= 2:
        factors.append(-0.15)

    words = text.lower().split()
    if len(words) > 100:
        most_common = max([words.count(w) for w in set(words)]) if words else 0
        if most_common > 10:
            factors.append(0.15)
        else:
            factors.append(-0.1)

    base_score = random.randint(0, 10)
    adjustment = sum(factors) * 10
    score = max(0, min(30, base_score + adjustment))

    return round(score)