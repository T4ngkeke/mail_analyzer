import argparse
from pathlib import Path
from typing import List
from .ollama_client import classify_email, extract_application_details, get_embedding
from . import gmail_fetcher
from . import db
from . import linker
import json


def read_emails_from_file(path: Path) -> List[str]:
    """Read emails separated by at least one blank line."""
    text = path.read_text(encoding="utf-8")
    # split on two or more newlines
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts


def store_classification(session, raw_text: str, label: str):
    # Save EmailLog
    elog = db.EmailLog(category_label=label, raw_content=raw_text)
    session.add(elog)
    session.flush()

    # If this is a new application receipt, create a placeholder application record
    if label == "application_received":
        # Task 2: Extract entity
        details = extract_application_details(raw_text)
        company = details.get("company_name")
        job = details.get("job_title")

        app = db.Application(
            company_name=company,
            job_title=job,
            status="application_received"
        )

        # Calculate embedding for Company + Job Title
        if company or job:
            # Use company and job title for embedding as per plan
            embed_text = f"{company or ''} {job or ''}".strip()
            if not embed_text:
                # Fallback to raw text truncated? No, let's keep it None if extraction failed
                # Actually, maybe use subject line if extraction fails?
                # For now, let's just try to embed what we have
                pass

            if embed_text:
                emb = get_embedding(embed_text)
                if emb:
                    # Store as JSON encoded bytes
                    app.embedding = json.dumps(emb).encode('utf-8')

        session.add(app)
        session.flush()
        # link email log to application
        elog.application_id = app.id

    else:
        # Task 3: Linker - Try to find related application
        # Only if it's a relevant category (e.g. interview, rejection, offer)
        if label not in ["other", "advertisement_or_newsletter", "model error", "not_relevant"]:
            related_app = linker.find_related_application(session, raw_text)
            if related_app:
                elog.application_id = related_app.id
                print(f" -> Linked to Application ID {related_app.id} ({related_app.company_name})")

                # Update status if needed (optional enhancement)
                # if label == 'rejection': related_app.status = 'rejected'
                # etc.

    session.commit()


def main():
    parser = argparse.ArgumentParser(description="Classify emails via local Ollama and store results in SQLite.")
    parser.add_argument("--text", "-t", help="Single email text to classify")
    parser.add_argument("--file", "-f", help="Path to a file containing one or more emails (separated by blank lines)")
    parser.add_argument("--model", "-m", default="qwen3:8b", help="Ollama model to use for body (default: qwen3:8b)")
    parser.add_argument("--fast-scan", action="store_true", help="Enable subject-level fast scan before full-body classification")
    parser.add_argument("--fast-model", default="qwen3:4b", help="Ollama model to use for subject fast-scan (default: qwen3:4b)")
    parser.add_argument("--fast-timeout", type=int, default=20, help="Read timeout (seconds) for fast-scan calls")
    parser.add_argument("--body-timeout", type=int, default=90, help="Read timeout (seconds) for body classification calls")
    parser.add_argument("--gmail", action="store_true", help="Fetch emails from Gmail and classify them")
    parser.add_argument("--credentials", default="credentials.json", help="Path to OAuth client credentials JSON")
    parser.add_argument("--token", default="token.json", help="Path to store OAuth token JSON")
    parser.add_argument("--query", default=None, help="Gmail search query (optional)")
    parser.add_argument("--label-ids", nargs="*", default=None, help="Gmail label ids to filter (optional)")
    parser.add_argument("--max-results", type=int, default=50, help="Max messages to fetch from Gmail")
    args = parser.parse_args()

    # Require at least one source: text, file, or gmail
    if not (args.text or args.file or args.gmail):
        parser.error("Provide --text, --file, or --gmail")

    db.init_db()
    session = db.SessionLocal()

    emails = []
    if args.gmail:
        # Fetch from Gmail
        print("Initializing Gmail client...")
        service = gmail_fetcher.get_gmail_service(credentials_path=args.credentials, token_path=args.token)
        msgs = gmail_fetcher.fetch_messages(service, query=args.query, label_ids=args.label_ids, max_results=args.max_results)
        emails = []
        for m in msgs:
            # deduplication: skip if message_id already processed
            msg_id = m.get("id")
            exists = session.query(db.EmailLog).filter(db.EmailLog.message_id == msg_id).first()
            if exists:
                # skip already-processed message
                continue

            subject = m.get('subject', '')
            body = m.get('body', '') or m.get('snippet', '')

            if args.fast_scan:
                subj_label = None
                try:
                    from .ollama_client import classify_subject
                    subj_label = classify_subject(subject, model=args.fast_model, timeout=args.fast_timeout)
                except Exception as e:
                    print(f"Fast-scan ERROR for message {msg_id}: {e}")
                    subj_label = "model error"

                if subj_label == "not_relevant":
                    # store a quick log marking not_relevant
                    txt = f"Subject: {subject}\nFrom: {m.get('from','')}\nDate: {m.get('date','')}\n\n"
                    store_classification(session, txt, "not_relevant")
                    # also record message_id for dedup
                    # find the last inserted log and write message_id
                    last = session.query(db.EmailLog).order_by(db.EmailLog.id.desc()).first()
                    if last:
                        last.message_id = msg_id
                        session.commit()
                    continue
                if subj_label == "model error":
                    txt = f"Subject: {subject}\nFrom: {m.get('from','')}\nDate: {m.get('date','')}\n\n"
                    store_classification(session, txt, "model error")
                    last = session.query(db.EmailLog).order_by(db.EmailLog.id.desc()).first()
                    if last:
                        last.message_id = msg_id
                        session.commit()
                    continue
                # else subj_label == 'relevant' -> fallthrough to full body classification

            # build full email text
            txt = f"Subject: {subject}\nFrom: {m.get('from', '')}\nDate: {m.get('date', '')}\n\n{body}"
            # attach message id to tuple so later we can write it into DB
            emails.append((msg_id, txt))
    else:
        if args.text:
            emails = [(None, args.text)]
        else:
            path = Path(args.file)
            if not path.exists():
                raise SystemExit(f"File not found: {path}")
            emails = [(None, t) for t in read_emails_from_file(path)]

    for i, pair in enumerate(emails, start=1):
        msg_id, e = pair if isinstance(pair, tuple) else (None, pair)
        print(f"Classifying email {i}/{len(emails)}...", end=" ")
        try:
            label = classify_email(e, model=args.model, host=None if None else None)
        except TypeError:
            # older signature: classify_email(text, model=...)
            try:
                label = classify_email(e, model=args.model)
            except Exception as exc:
                print(f"ERROR: {exc}")
                label = "model error"
        except Exception as exc:
            print(f"ERROR: {exc}")
            label = "model error"

        store_classification(session, e, label)
        # write message_id if present
        if msg_id:
            last = session.query(db.EmailLog).order_by(db.EmailLog.id.desc()).first()
            if last:
                last.message_id = msg_id
                session.commit()

        print(label)

    print("Done. Database: mail_analyzer.db")


if __name__ == "__main__":
    main()
