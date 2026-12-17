
def _post_chat(payload):
    """Send a chat request through the secure Ollama proxy."""
    url = f"{OLLAMA_BASE_URL}/api/chat"

    proxy_token = os.getenv("OLLAMA_PROXY_TOKEN", "").strip()

    if "trycloudflare.com" in OLLAMA_BASE_URL and not proxy_token:
        raise RuntimeError(
            "OLLAMA_PROXY_TOKEN is missing from the server environment."
        )

    body = json.dumps(payload).encode("utf-8")

    headers = {
        "Content-Type": "application/json"
    }

    if proxy_token:
        headers["Authorization"] = f"Bearer {proxy_token}"

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=OLLAMA_TIMEOUT
        ) as response:
            raw = response.read().decode("utf-8")

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {error.code}: {details[:500]}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            f"Please check whether Ollama is running. {error}"
        ) from error

    try:
        result = json.loads(raw)

    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Ollama returned an invalid response."
        ) from error

    answer = (
        (result.get("message") or {})
        .get("content", "")
        .strip()
    )

    if not answer:
        raise RuntimeError("Ollama returned an empty response.")

    return answer
