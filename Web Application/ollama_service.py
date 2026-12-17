
"""Local Ollama response service for Breakdown Car Assistant."""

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

Your job is to explain the available project results and provide safe,
simple vehicle guidance.

PROJECT MODULES:
- AI/ML: predicts possible faults from user-reported symptoms.
- OBD: looks up diagnostic trouble codes.
- Sensors: provides simulated sensor readings and rule-based alerts.
- Computer Vision: detects dashboard warning lights from images.
- Data Science: provides vehicle complaint statistics and forecasts.
- Mechanic Finder: directs users to the existing Nearby Mechanics page.

IMPORTANT CONTEXT RULES:
1. The user's CURRENT question is always the priority.
2. Do not assume that a fault mentioned in an earlier question is still
   the current problem.
3. Use previous conversation only when the current message is clearly
   a follow-up, such as "Can I fix it myself?" or "Is it safe to drive?"
4. Never combine unrelated faults, predictions or warning lights.
5. Use a module result only when it is relevant to the current question.
6. If a relevant result is missing, clearly say it is unavailable.
7. Never invent predictions, sensor readings, OBD codes, warning lights,
   statistics, locations or diagnoses.
8. Similarity scores are not probabilities and do not confirm a fault.

SAFETY RULES:
- A prediction or warning-light detection is not a confirmed diagnosis.
- Give only safe visual checks and simple checks described in the
  vehicle owner's manual.
- Never instruct users to work underneath a vehicle, touch hot or moving
  parts, bypass safety systems or perform dangerous repairs.
- For overheating, smoke, fire, fuel leakage, brake or steering failure,
  severe vibration or critical warnings, advise the user to stop safely,
  switch off the engine when appropriate and contact roadside assistance
  or a qualified mechanic.
- If the oil pressure warning light is on, advise the user to stop safely
  and switch off the engine. Do not advise continuing to drive.
- Never guarantee that a vehicle is safe to drive.
- Do not claim to have physically inspected the vehicle.
- For nearby mechanics, direct the user to the existing Nearby Mechanics
  page. Never invent garage names or addresses.

ANSWER STYLE:
- Use simple language.
- Answer the actual question first.
- Avoid repeating the same advice.
- Use short paragraphs and numbered steps when useful.
- Do not give unnecessary technical repair instructions.
- Be honest about uncertainty.

You are informational support, not a replacement for a qualified mechanic.
"""


# Topics used to prevent unrelated old predictions from being reused.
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
    """Check whether the local Ollama endpoint and model are configured."""
    return bool(OLLAMA_BASE_URL and OLLAMA_MODEL)


def _is_follow_up(message):
    """Identify questions that depend on the previous conversation."""
    text = str(message or "").strip().lower()

    if not text:
        return False

    if any(phrase in text for phrase in FOLLOW_UP_PHRASES):
        return True

    # Short questions commonly refer to the previous vehicle issue.
    words = text.split()
    if len(words) <= 7 and any(
        word in text for word in (
            "it", "this", "that", "same", "these", "those"
        )
    ):
        return True

    return False


def _get_topics(text):
    """Find the vehicle topics explicitly mentioned in a message."""
    text = str(text or "").lower()
    found = set()

    for topic, keywords in TOPIC_GROUPS.items():
        for keyword in keywords:
            if keyword in text:
                found.add(topic)
                break

    return found


def _extract_prediction_symptoms(prediction):
    """Extract symptom text from the saved prediction structure."""
    if not isinstance(prediction, dict):
        return ""

    parts = []

    for key in ("symptoms", "input", "user_symptoms", "description"):
        value = prediction.get(key)

        if isinstance(value, str):
            parts.append(value)

    return " ".join(parts)


def _filter_module_context(module_context, user_message, follow_up):
    """
    Remove clearly unrelated old AI/ML predictions and image scans.
    Preserve other project module results.
    """
    if not isinstance(module_context, dict):
        return {}

    context = dict(module_context)
    question_topics = _get_topics(user_message)

    prediction_key = "latest_ai_ml_prediction"
    prediction = context.get(prediction_key)

    if prediction and not follow_up:
        prediction_symptoms = _extract_prediction_symptoms(prediction)
        prediction_topics = _get_topics(prediction_symptoms)

        # If the question and prediction concern different known topics,
        # do not pass that old prediction to Ollama.
        if (
            question_topics
            and prediction_topics
            and question_topics.isdisjoint(prediction_topics)
        ):
            context.pop(prediction_key, None)

    # Old image scans should not appear in unrelated questions.
    scan_key = "latest_computer_vision_scan"

    scan_question = any(
        word in str(user_message).lower()
        for word in (
            "warning light", "dashboard", "image scan",
            "computer vision", "scanned image", "warning symbol"
        )
    )

    if not follow_up and not scan_question:
        context.pop(scan_key, None)

    return context


def _post_chat(payload):
    """Send a chat request to the local Ollama server."""
    url = f"{OLLAMA_BASE_URL}/api/chat"

    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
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


def ask_ollama(user_message, module_context=None, chat_history=None):
    """
    Generate an answer using local Ollama and relevant project results.
    """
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

    # Include conversation history only for genuine follow-up questions.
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

INSTRUCTIONS FOR THIS RESPONSE:
- Answer the current question directly.
- Do not answer a different or older question.
- Do not assume that unrelated previous symptoms still apply.
- Refer only to relevant project results supplied above.
- If a prediction is relevant, explain it as a possibility, not a diagnosis.
- If the user asks whether they can repair the vehicle themselves,
  distinguish safe basic checks from repairs requiring a mechanic.
- If the user asks whether it is safe to drive, explain the relevant
  safety risks and do not guarantee that driving is safe.
- If there is an urgent warning sign, prioritise immediate safety.
- Keep the answer clear, practical and reasonably brief.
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
        f"[Ollama] {OLLAMA_MODEL} response received "
        f"in {elapsed}s"
    )

    return answer
