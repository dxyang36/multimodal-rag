#!/usr/bin/env python
"""Smoke verification for Phase 3 multimodal endpoints."""

import json
import sys
import urllib.error
import urllib.request


BASE_URL = "http://127.0.0.1:8000"


def fetch_json(path: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def main() -> int:
    try:
        health = fetch_json("/api/health")
        print("HEALTH:", json.dumps(health, ensure_ascii=False))

        images = fetch_json("/api/images")
        print("IMAGES:", json.dumps(images, ensure_ascii=False))

        multimodal = fetch_json(
            "/api/search-multimodal",
            method="POST",
            payload={"query": "CLIP 模型的核心思路是什么？", "top_k": 3},
        )
        print("MULTIMODAL:", json.dumps(multimodal, ensure_ascii=False))

        assert "clip_model" in health, "health response missing clip_model"
        assert "image_index_size" in health, "health response missing image_index_size"
        assert "images" in images, "images response missing images list"
        assert "text_results" in multimodal, "multimodal response missing text_results"
        assert "image_results" in multimodal, "multimodal response missing image_results"

        print("\nPhase 3 smoke verification passed.")
        return 0
    except urllib.error.HTTPError as exc:
        print(f"HTTP ERROR: {exc.code} {exc.reason}")
        try:
            print(exc.read().decode("utf-8", errors="ignore"))
        except Exception:
            pass
        return 1
    except Exception as exc:
        print(f"VERIFY FAILED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
