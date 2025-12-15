import re
import json
import requests
from typing import Optional

# Categories from README - used for strict matching
CATEGORIES = {
    "application_received",
    "interview_invitation_phone",
    "interview_invitation_technical",
    "interview_invitation_hr",
    "interview_followup",
    "offer",
    "rejection",
    "advertisement_or_newsletter",
    "other",
}


def build_prompt(email_text: str) -> str:
    """Construct the few-shot classification prompt similar to README."""
    # Keep it concise but include the required output format
    prompt = (
        "You are a job-related email classification model.\n"
        "Classify the email into exactly one category. Output only the label in the format:\n"
        "label: <one category>\n\n"
        "CATEGORIES:\n"
        "- application_received\n"
        "- interview_invitation_phone\n"
        "- interview_invitation_technical\n"
        "- interview_invitation_hr\n"
        "- interview_followup\n"
        "- offer\n"
        "- rejection\n"
        "- advertisement_or_newsletter\n"
        "- other\n\n"
        "FOLLOW THESE RULES:\n"
        "- Output only the label, prefixed with 'label: '. No explanation or extra words.\n"
        "- Choose the closest category.\n\n"
        "EMAIL:\n" + email_text + "\n\n" + "OUTPUT:"
    )
    return prompt


def parse_label(text: str) -> Optional[str]:
    """Try to parse the label from model output. Return None if not found."""
    if not text:
        return None

    # Try to find a line like: label: application_received
    m = re.search(r"label:\s*([a-z_]+)", text, flags=re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().lower()
        if candidate in CATEGORIES:
            return candidate

    # fallback: find any category token present
    lower = text.lower()
    for cat in CATEGORIES:
        if cat in lower:
            return cat

    return None


def _call_ollama(prompt: str, model: str, host: str = "http://localhost:11434", timeout: int = 90) -> str:
    """Call Ollama HTTP API and return the model text response (best-effort).

    This will try to parse JSON wrapper responses (common with qwen) and
    fall back to plain text. Raises RuntimeError for non-2xx responses or
    network errors.
    """
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
    }

    try:
        resp = requests.post(url, json=payload, timeout=(5, timeout))
    except Exception as e:
        raise RuntimeError(f"Failed to reach Ollama at {url}: {e}")

    if not resp.ok:
        raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")

    # Try JSON first
    try:
        j = resp.json()
    except ValueError:
        return resp.text

    # Extract common fields
    if isinstance(j, dict):
        if isinstance(j.get("response"), str):
            return j["response"]
        if isinstance(j.get("text"), str):
            return j["text"]
        if "outputs" in j and isinstance(j["outputs"], list) and j["outputs"]:
            first = j["outputs"][0]
            if isinstance(first, dict):
                return first.get("content") or first.get("text") or json.dumps(first, ensure_ascii=False)
            return str(first)
        if "output" in j:
            out = j["output"]
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    return json.dumps(j, ensure_ascii=False)


def classify_subject(subject_text: str, model: str = "qwen3:4b", host: str = "http://localhost:11434", timeout: int = 20) -> str:
    """Classify a subject as 'relevant' or 'not_relevant' using an LLM.

    Returns: 'relevant', 'not_relevant', or 'model error'.
    """
    prompt = (
        "Decide whether the email SUBJECT is related to job applications (examples: application, interview, offer, rejection, recruitment).\n"
        "Output exactly one token: relevant or not_relevant. No explanation.\n\n"
        f"SUBJECT:\n{subject_text}\n"
    )

    try:
        resp_text = _call_ollama(prompt, model=model, host=host, timeout=timeout)
    except Exception:
        return "model error"

    t = (resp_text or "").strip().lower()
    # Accept exact tokens
    if t == "relevant":
        return "relevant"
    if t == "not_relevant":
        return "not_relevant"

    # In case model outputs JSON or extra whitespace, try to find token
    if "relevant" in t:
        return "relevant"
    if "not_relevant" in t or "not relevant" in t:
        return "not_relevant"

    return "model error"


def classify_email(email_text: str, model: str = "qwen3:8b", host: str = "http://localhost:11434", timeout: int = 90) -> str:
    """Call local Ollama API to classify the given email text.

    The Ollama HTTP endpoint may return either raw text or a JSON wrapper
    (for example qwen returns a JSON with a `response` field). We try to
    extract a sensible text response and parse the label. If parsing fails
    or the model response doesn't include a valid category, return
    the sentinel string 'model error' (not 'other').
    """
    prompt = build_prompt(email_text)

    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
    except Exception as e:
        # If Ollama isn't reachable, raise a helpful error
        raise RuntimeError(f"Failed to reach Ollama at {url}: {e}")

    # If non-2xx, include body in error to help debugging
    if not resp.ok:
        raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")

    candidate_text = None
    # Try to parse JSON first (qwen-style responses often return JSON)
    try:
        j = resp.json()
    except ValueError:
        # Not JSON, use plain text
        candidate_text = resp.text
    else:
        # j is JSON; look for common fields used by Ollama wrappers
        if isinstance(j, dict):
            if isinstance(j.get("response"), str):
                candidate_text = j["response"]
            elif isinstance(j.get("text"), str):
                candidate_text = j["text"]
            elif "outputs" in j and isinstance(j["outputs"], list) and j["outputs"]:
                first = j["outputs"][0]
                if isinstance(first, dict):
                    candidate_text = first.get("content") or first.get("text") or json.dumps(first, ensure_ascii=False)
                else:
                    candidate_text = str(first)
            elif "output" in j:
                out = j["output"]
                if isinstance(out, str):
                    candidate_text = out
                else:
                    candidate_text = json.dumps(out, ensure_ascii=False)
            else:
                # Fallback: stringify JSON (may contain the text somewhere)
                candidate_text = json.dumps(j, ensure_ascii=False)
        else:
            candidate_text = str(j)

    # At this point candidate_text should contain the model's text response
    label = parse_label(candidate_text or "")
    if not label:
        # As requested, return 'model error' when model output is unexpected
        return "model error"

    return label


def extract_application_details(email_text: str, model: str = "qwen3:8b", host: str = "http://localhost:11434", timeout: int = 90) -> dict:
    """Extract company_name, job_title, and platform from the email text.

    Returns a dictionary with keys: company_name, job_title, platform.
    """
    prompt = (
        "You are an intelligent assistant extracting job application details from emails.\n"
        "Extract the following fields:\n"
        "- company_name\n"
        "- job_title\n"
        "- platform (e.g., LinkedIn, Indeed, etc. if mentioned)\n\n"
        "Return the result as a valid JSON object. If a field is not found, use null.\n"
        "Do not output any text other than the JSON.\n\n"
        "EMAIL:\n" + email_text + "\n\n"
        "OUTPUT JSON:"
    )

    try:
        response_text = _call_ollama(prompt, model=model, host=host, timeout=timeout)
    except Exception as e:
        print(f"Extraction error: {e}")
        return {}

    # Cleanup markdown code blocks if present
    response_text = re.sub(r"```json\s*", "", response_text)
    response_text = re.sub(r"```\s*$", "", response_text)
    response_text = response_text.strip()

    try:
        data = json.loads(response_text)
        if isinstance(data, dict):
            return {
                "company_name": data.get("company_name"),
                "job_title": data.get("job_title"),
                "platform": data.get("platform"),
            }
    except json.JSONDecodeError:
        print(f"JSON Decode Error for extraction. Response: {response_text}")

    return {}


def get_embedding(text: str, model: str = "bge-m3", host: str = "http://localhost:11434") -> Optional[list]:
    """Get the vector embedding for the given text using Ollama."""
    url = host.rstrip("/") + "/api/embeddings"
    payload = {
        "model": model,
        "prompt": text,
    }

    try:
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        j = resp.json()
        return j.get("embedding")
    except Exception as e:
        print(f"Embedding error: {e}")
        return None
