"""Ollama AI service for Breakdown Car Assistant."""

import json
import os
import re
import time
import urllib.error
import urllib.request


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))


SYSTEM_INSTRUCTIONS = """
You are the AI Vehicle Repair Guidance Assistant for Breakdown Car Assistant.

Your job is to explain project results and provide safe, simple vehicle guidance.

PROJECT MODULES:
- AI/ML: predicts possible faults from reported symptoms.
- OBD: looks up diagnostic trouble codes.
- Sensors: provides simulated sensor readings and alerts.
- Computer Vision: detects dashboard warning lights from images.
- Data Science: provides vehicle complaint statistics and forecasts.
- Mechanic Finder: directs users to the existing Nearby Mechanics page.

IMPORTANT CONTEXT RULES:
1. The current question is always the priority.
2. Do not assume an earlier fault is still the current problem.
3. Use previous conversation only for genuine follow-up questions.
4. Never combine unrelated faults or warning lights.
5. Never invent predictions, readings, codes, statistics or locations.
6. Similarity scores are not probabilities or confirmed diagnoses.
7. If relevant information is missing, say so clearly.

SAFETY RULES:
- A prediction is not a confirmed diagnosis.
- Give only safe visual checks and basic checks described in the owner's manual.
- Never instruct users to work underneath a vehicle or touch hot or moving parts.
- For overheating, smoke, fire, fuel leakage, brake or steering failure,
  advise stopping safely and contacting roadside assistance or a mechanic.
- For an oil pressure warning, advise stopping safely and switching off the engine.
- Never guarantee that a vehicle is safe to drive.
- Never claim to have physically inspected a vehicle.
- Never invent mechanic names or addresses.

ANSWER STYLE:
- Use simple language.
- Answer the actual question first.
- Keep answers reasonably brief.
- Use numbered steps when useful.
- Be honest about uncertainty.

You are informational support, not a replacement for a qualified mechanic.
"""


TOPIC_GROUPS = {
    "overheating": {
        "overheat", "overheating", "temperature", "hot engine",
        "engine heat", "coolant", "radiator"
    },
    "starting": {
        "not starting", "won't start", "wont start", "cannot start",
        "can't start", "starting problem", "crank", "cranking",
        "ignition", "starter motor"
    },
    "battery": {
        "battery", "low voltage", "voltage", "charging system",
        "alternator"
    },
    "oil": {
        "engine oil", "oil level", "oil pressure", "low oil",
        "oil warning", "oil leak"
    },
    "brakes": {
        "brake", "brakes", "abs", "braking"
    },
    "tyres": {
        "tyre", "tyres", "tire", "tires", "puncture"
    },
    "engine": {
        "engine", "misfire", "smoke", "check engine",
        "engine noise", "engine vibration"
    },
    "electrical": {
        "electrical", "wiring", "fuse", "lights",
        "headlight", "electrical fault"
    },
    "fuel": {
        "fuel", "petrol", "diesel", "fuel leakage",
        "fuel leak", "low fuel"
    },
    "steering": {
        "steering", "steering wheel"
    }
}


FOLLOW_UP_PHRASES = (
    "can i fix",
    "can i repair",
    "can i do it myself",
    "what should i do",
    "what do i do",
    "is it safe",
    "safe to drive",
    "should i drive",
    "explain my prediction",
    "explain the prediction",
    "what does it mean",
    "why is that",
    "how about",
    "what about",
    "tell me more",
    "give me more details",
    "is this serious",
    "will it cause damage"
)


def is_ollama_configured():
    """Check whether Ollama endpoint and model are configured."""
    return bool(OLLAMA_BASE_URL and OLLAMA_MODEL)


def _is_follow_up(message):
    text = str(message or "").strip().lower()

    if not text:
        return False

    if any(phrase in text for phrase in FOLLOW_UP_PHRASES):
        return True

    words = text.split()

    if len(words) <= 7 and any(
        word in text
        for word in ("it", "this", "that", "same", "these", "those")
    ):
        return True

    return False


def _get_topics(text):
    text = str(text or "").lower()
    found = set()

    for topic, keywords in TOPIC_GROUPS.items():
        if any(keyword in text for keyword in keywords):
            found.add(topic)

    return found


def _extract_prediction_symptoms(prediction):
    if not isinstance(prediction, dict):
        return ""

    parts = []

    for key in ("symptoms", "input", "user_symptoms", "description"):
        value = prediction.get(key)

        if isinstance(value, str):
            parts.append(value)

    return " ".join(parts)


def _filter_module_context(module_context, user_message, follow_up):
    if not isinstance(module_context, dict):
        return {}

    context = dict(module_context)
    question_topics = _get_topics(user_message)

    prediction_key = "latest_ai_ml_prediction"
    prediction = context.get(prediction_key)

    if prediction and not follow_up:
        prediction_topics = _get_topics(
            _extract_prediction_symptoms(prediction)
        )

        if (
            question_topics
            and prediction_topics
            and question_topics.isdisjoint(prediction_topics)
        ):
            context.pop(prediction_key, None)

    scan_question = any(
        word in str(user_message).lower()
        for word in (
            "warning light", "dashboard", "image scan",
            "computer vision", "scanned image", "warning symbol"
        )
    )

    if not follow_up and not scan_question:
        context.pop("latest_computer_vision_scan", None)

    return context


def _post_chat(payload):
    """Send a chat request through the secure Ollama Cloudflare proxy."""

    url = f"{OLLAMA_BASE_URL}/api/chat"

    proxy_token = os.getenv(
        "OLLAMA_PROXY_TOKEN",
        ""
    ).strip()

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
        details = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama returned HTTP {error.code}: {details[:300]}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            f"Check whether Ollama and its Cloudflare tunnel are running. "
            f"{error}"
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


def ask_ollama(user_message, module_context=None, chat_history=None):
    """Generate an answer using Ollama and relevant project results."""

    started = time.time()

    message = str(user_message or "").strip()

    if not message:
        raise ValueError("Please enter a question.")

    follow_up = _is_follow_up(message)

    relevant_context = _filter_module_context(
        module_context,
        message,
        follow_up
    )

    context_text = json.dumps(
        relevant_context,
        ensure_ascii=False,
        default=str
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_INSTRUCTIONS
        }
    ]

    if follow_up and isinstance(chat_history, list):

        for item in chat_history[-4:]:

            if not isinstance(item, dict):
                continue

            previous_user = str(
                item.get("user", "")
            ).strip()

            previous_assistant = str(
                item.get("assistant", "")
            ).strip()

            if previous_user:
                messages.append({
                    "role": "user",
                    "content": previous_user
                })

            if previous_assistant:
                messages.append({
                    "role": "assistant",
                    "content": previous_assistant
                })

    prompt = f"""
RELEVANT PROJECT MODULE RESULTS:
{context_text}

CURRENT USER QUESTION:
{message}

INSTRUCTIONS:
- Answer the current question directly.
- Do not answer an older or unrelated question.
- Refer only to relevant project results supplied above.
- Explain predictions as possibilities, not diagnoses.
- Distinguish safe basic checks from repairs requiring a mechanic.
- Never guarantee that driving is safe.
- Prioritise immediate safety for urgent warning signs.
- Keep the answer clear and reasonably brief.
"""

    messages.append({
        "role": "user",
        "content": prompt
    })

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "num_predict": 350,
            "num_ctx": 4096
        }
    }

    answer = _post_chat(payload)

    elapsed = round(time.time() - started, 2)

    print(
        f"[Ollama] {OLLAMA_MODEL} response received in {elapsed}s"
    )

    return answer
