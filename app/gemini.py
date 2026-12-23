"""Minimal Gemini generateContent client (httpx).

The API key is sent only in the x-goog-api-key header to Google. It is
never logged, and error messages never include the key or the raw
response body (which we do not echo back to callers).
"""
import httpx

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)


class GeminiError(Exception):
    """Safe error: message contains no key and no response body."""


def generate_text(api_key, prompt, http_post=None, timeout=15.0):
    """One generateContent call. Returns text or raises GeminiError."""
    if not api_key:
        raise GeminiError("no Gemini API key is set")
    post = http_post or httpx.post
    try:
        resp = post(
            GEMINI_URL,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            headers={"Content-Type": "application/json",
                     "x-goog-api-key": api_key},
            timeout=timeout,
        )
    except Exception as exc:  # network error, timeout, DNS, ...
        raise GeminiError(f"could not reach Gemini ({type(exc).__name__})") from None
    if resp.status_code != 200:
        # Status only — never echo the body, it is not needed and could
        # contain request details.
        raise GeminiError(f"Gemini returned HTTP {resp.status_code}")
    try:
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        raise GeminiError("Gemini returned an unexpected response shape") from None
    if not text:
        raise GeminiError("Gemini returned an empty response")
    return text


def test_key(api_key, http_post=None):
    """Tiny generateContent call to check a key. Returns (ok, detail)."""
    if not api_key:
        return False, "No Gemini API key is set. Save a key first, then test it."
    try:
        generate_text(api_key, "Reply with the single word: ok",
                      http_post=http_post, timeout=15.0)
    except GeminiError as exc:
        return False, f"Key test failed: {exc}. Check the key and try again."
    return True, "Key works — Gemini responded successfully."
