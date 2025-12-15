"""Gmail API helper: OAuth flow and message fetching.

Usage:
  - Place your OAuth client credentials JSON as `credentials.json` (Google Cloud Console)
  - The first run will open a browser for authorization and save tokens to `token.json`.
  - Scopes used: gmail.readonly
"""
import os
import base64
from typing import List, Dict, Optional


from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

import email as pyemail

# If modifying these scopes, delete the token.json file.
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


def get_gmail_service(credentials_path: str = "credentials.json", token_path: str = "token.json", scopes: Optional[List[str]] = None):
    """Return an authorized Gmail API service instance.

    Will perform the InstalledAppFlow on first run and store tokens to token_path.
    """
    scopes = scopes or SCOPES

    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, scopes)

    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(credentials_path):
                raise FileNotFoundError(
                    f"OAuth client credentials not found at {credentials_path}.\n"
                    "Create credentials at https://console.cloud.google.com/apis/credentials and download the OAuth client JSON."
                )
            flow = InstalledAppFlow.from_client_secrets_file(credentials_path, scopes)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open(token_path, "w") as token:
            token.write(creds.to_json())

    service = build("gmail", "v1", credentials=creds)
    return service


def _get_part_text(part) -> str:
    """Extract text from a message part; handles base64 URL-safe decoding."""
    data = part.get("body", {}).get("data")
    if not data:
        return ""
    # base64 urlsafe decode
    padding = '=' * (-len(data) % 4)
    data_bytes = base64.urlsafe_b64decode(data + padding)
    try:
        return data_bytes.decode("utf-8", errors="replace")
    except Exception:
        return data_bytes.decode("latin-1", errors="replace")


def _extract_text_from_payload(payload) -> str:
    """Recursively extract text/plain content from a payload."""
    text_parts = []

    mime = payload.get("mimeType", "")
    if mime == "text/plain":
        text = _get_part_text(payload)
        if text:
            text_parts.append(text)

    # If multipart, walk subparts
    for part in payload.get("parts", []) or []:
        text_parts.append(_extract_text_from_payload(part))

    return "\n".join([p for p in text_parts if p])


def fetch_messages(service, query: Optional[str] = None, label_ids: Optional[List[str]] = None, max_results: int = 50) -> List[Dict]:
    """Fetch messages matching query/labels. Returns list of dicts with keys: id, threadId, subject, from, date, snippet, body."""
    results = service.users().messages().list(userId="me", q=query or None, labelIds=label_ids or None, maxResults=max_results).execute()
    messages = results.get("messages", [])
    out = []

    for m in messages:
        msg = service.users().messages().get(userId="me", id=m["id"], format="full").execute()
        payload = msg.get("payload", {})

        headers = {h["name"]: h["value"] for h in payload.get("headers", [])}
        subject = headers.get("Subject", "")
        from_ = headers.get("From", "")
        date = headers.get("Date", "")

        body = _extract_text_from_payload(payload)

        # Fallback to snippet when body is empty
        snippet = msg.get("snippet", "")
        if not body:
            body = snippet

        out.append({
            "id": msg.get("id"),
            "threadId": msg.get("threadId"),
            "subject": subject,
            "from": from_,
            "date": date,
            "snippet": snippet,
            "body": body,
            "raw": msg,
        })

    return out
