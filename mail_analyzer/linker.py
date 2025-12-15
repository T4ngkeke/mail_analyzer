import numpy as np
from typing import Optional
from sqlalchemy.orm import Session
from .db import Application
from .ollama_client import get_embedding

def find_related_application(
    db_session: Session,
    new_email_text: str,
    threshold: float = 0.85,
    embedding_model: str = "bge-m3"
) -> Optional[Application]:
    """
    Find the application most related to the new email text using vector semantic search.

    Args:
        db_session: SQLAlchemy session
        new_email_text: The content of the new email (e.g., rejection, interview invite)
        threshold: Cosine similarity threshold to consider a match
        embedding_model: The name of the embedding model to use

    Returns:
        The matching Application object or None.
    """

    # 1. Calculate embedding for the new email
    # Use a truncated version of the email to stay within context limits if necessary,
    # but bge-m3 handles long context well.
    new_vec_list = get_embedding(new_email_text, model=embedding_model)
    if not new_vec_list:
        return None

    new_vec = np.array(new_vec_list)
    new_norm = np.linalg.norm(new_vec)
    if new_norm == 0:
        return None

    # 2. Get all active applications (status == 'application_received')
    # Or should we check all applications? A rejection might come late.
    # The README pseudocode suggests filtering by `status == 'application_received'`.
    # But if I already have an interview, I might get another email.
    # Let's broaden it to not filter by status, or maybe filter out 'rejected' ones?
    # For now, following the README: active_apps = ... status == 'application_received'
    # But practically, we want to link to any existing application.
    # Let's try to match against all applications first.

    active_apps = db_session.query(Application).filter(Application.embedding != None).all()

    best_match = None
    highest_similarity = 0.0

    for app in active_apps:
        # app.embedding is stored as LargeBinary (bytes), need to convert back to numpy array/list
        # Assuming it was stored as bytes/blob.
        # If we store it using pickle or json dump, we need to decode.
        # Let's assume we store it as a JSON string encoded to bytes or just raw bytes if using specific serialization.
        # Since I haven't implemented storage yet, I get to choose.
        # A simple way is storing json string in text or pickle in blob.
        # The schema says LargeBinary. I will assume it stores pickle or numpy bytes.

        # I'll need to define how to serialize/deserialize in app.py or here.
        # Let's assume for now `app.embedding` is a JSON string encoded to utf-8 bytes.
        import json
        try:
            app_vec_list = json.loads(app.embedding.decode('utf-8'))
            app_vec = np.array(app_vec_list)
        except Exception as e:
            # print(f"Error decoding embedding for app {app.id}: {e}")
            continue

        app_norm = np.linalg.norm(app_vec)
        if app_norm == 0:
            continue

        # Cosine Similarity
        similarity = np.dot(new_vec, app_vec) / (new_norm * app_norm)

        if similarity > threshold:
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_match = app

    return best_match
