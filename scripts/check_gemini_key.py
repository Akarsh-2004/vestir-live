"""Diagnose GEMINI_API_KEY — text vs image generation, per-model errors."""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    for env_path in (ROOT / "vestir" / ".env", ROOT / "sandbox_vestir_new_pipeline 2" / ".env", ROOT / ".env"):
        if not env_path.is_file():
            continue
        print(f"Loading: {env_path.relative_to(ROOT)}")
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def post_json(url: str, payload: dict, timeout: int = 90) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw[:800]}


def main() -> int:
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "")
    print(f"\nGEMINI_API_KEY: set={bool(key)} len={len(key)}")
    if not key:
        return 1

    # 1) Text-only (premium text quota — separate from image gen)
    text_model = (
        os.environ.get("GEMINI_TEXT_MODEL", "")
        or os.environ.get("GEMINI_MODEL", "")
        or "gemini-3.5-flash"
    ).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{text_model}:generateContent?key={key}"
    code, resp = post_json(
        url,
        {"contents": [{"role": "user", "parts": [{"text": "Reply with exactly: OK"}]}]},
        timeout=30,
    )
    print(f"\n[Text] {text_model}: HTTP {code}")
    if code == 200:
        text = ""
        for c in resp.get("candidates") or []:
            for p in (c.get("content") or {}).get("parts") or []:
                if "text" in p:
                    text += p["text"]
        print(f"  Response: {text.strip()[:80]}")
    else:
        print(f"  Error: {json.dumps(resp, indent=2)[:600]}")

    # 2) Image generation models (what try-on uses)
    tiny_png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    image_models = [
        "gemini-2.5-flash-image",
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
    ]
    print("\n[Image gen] generateContent with IMAGE+TEXT modality:")
    for model in image_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "Draw a small red circle on white background."},
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": tiny_png_b64,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
        }
        code, resp = post_json(url, payload, timeout=90)
        status = "OK" if code == 200 and any(
            (p.get("inlineData") or p.get("inline_data"))
            for c in resp.get("candidates") or []
            for p in (c.get("content") or {}).get("parts") or []
        ) else "no image"
        print(f"  {model}: HTTP {code} ({status})")
        if code != 200:
            err = resp.get("error") or resp
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            print(f"    {msg[:200]}")
            details = (err.get("details") if isinstance(err, dict) else None) or []
            for d in details[:2]:
                print(f"    detail: {json.dumps(d)[:200]}")

    print("\nNote: Text chat quota and IMAGE generation quota are separate on Google AI.")
    print("Premium / Pro subscription in the app does not always include API image-gen RPM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
