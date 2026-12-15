"""Explicit live opt-in:
    python3 examples/gemini-client.py generate | stream | count-tokens | search | image

Requires the official google-genai Python SDK (pip install -r test/sdk/requirements.txt).
Set GEMINI_GATEWAY_API_KEY (or GEMINI_GATEWAY_KEY) and optional GEMINI_GATEWAY_URL
(host root without /v1 or /v1beta, e.g. http://127.0.0.1:18989).
"""
import os
import re
import sys
from google import genai
from google.genai import types

mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode not in ("generate", "stream", "count-tokens", "search", "image"):
    raise SystemExit(
        "Choose generate | stream | count-tokens | search | image (real model requests except count-tokens)"
    )

api_key = (
    os.environ.get("GEMINI_GATEWAY_API_KEY")
    or os.environ.get("GEMINI_GATEWAY_KEY")
    or ""
).strip()
if not api_key:
    raise SystemExit("GEMINI_GATEWAY_API_KEY required")

raw_url = os.environ.get("GEMINI_GATEWAY_URL", "http://127.0.0.1:18989")
base_url = re.sub(r"/(?:v1beta|v1)?/?$", "", raw_url)

retry_kw = (
    {"retry_options": types.HttpRetryOptions(attempts=1)}
    if hasattr(types, "HttpRetryOptions")
    else {}
)
# Use api_version="v1beta" to access full discovery (models.list) alongside generation;
# omitting api_version uses default v1, which also supports models.get, :generateContent,
# :streamGenerateContent, and :countTokens.
client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        base_url=base_url,
        api_version="v1beta",
        timeout=180000,
        **retry_kw,
    ),
)
model = "gemini-neon"


def assert_complete(response):
    candidate = response.candidates[0] if response.candidates else None
    finish_reason = getattr(candidate, "finish_reason", None)
    finish_name = getattr(finish_reason, "value", str(finish_reason or ""))
    if finish_name != "STOP" or getattr(candidate, "finish_message", None):
        raise RuntimeError(f"Incomplete response: {finish_name or 'unknown'}")


if mode == "generate":
    response = client.models.generate_content(
        model=model,
        contents="Say hello briefly.",
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
        ),
    )
    assert_complete(response)
    print(response.text)
elif mode == "stream":
    finish_name = ""
    incomplete = False
    for chunk in client.models.generate_content_stream(
        model=model,
        contents="Say hello briefly.",
    ):
        if chunk.text:
            print(chunk.text, end="", flush=True)
        if chunk.candidates:
            cand = chunk.candidates[0]
            if cand.finish_reason:
                finish_name = getattr(cand.finish_reason, "value", str(cand.finish_reason))
            if getattr(cand, "finish_message", None):
                incomplete = True
    print()
    if incomplete or finish_name != "STOP":
        raise RuntimeError(f"Incomplete stream: {finish_name or 'missing finish_reason'}")
elif mode == "count-tokens":
    counted = client.models.count_tokens(
        model=model,
        contents="Say hello briefly.",
    )
    print(f"Estimated total tokens: {counted.total_tokens}")
elif mode == "search":
    response = client.models.generate_content(
        model=model,
        contents="Find the official Node.js documentation URL.",
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ),
    )
    assert_complete(response)
    print(response.text)
    meta = response.candidates[0].grounding_metadata if response.candidates else None
    chunks = getattr(meta, "grounding_chunks", None) or []
    for item in chunks:
        web = getattr(item, "web", None)
        if web and getattr(web, "uri", None):
            print(f"- {getattr(web, 'title', '') or web.uri}: {web.uri}")
else:
    response = client.models.generate_content(
        model="nano-banana",
        contents="A minimalist flat vector icon of a glowing crescent moon on a dark slate background.",
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
        ),
    )
    assert_complete(response)
    parts = response.candidates[0].content.parts if response.candidates else []
    image_count = 0
    for part in parts:
        if getattr(part, "text", None):
            print(part.text)
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            image_count += 1
            size = len(inline.data)
            print(f"Image {image_count}: {inline.mime_type} ({size} bytes)")
    if image_count == 0:
        raise RuntimeError("No image returned by Nano Banana")
