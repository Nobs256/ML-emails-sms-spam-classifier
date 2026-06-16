import base64
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from tabulate import tabulate
from colorama import Fore

from config import (
    GMAIL_SCOPES, GMAIL_CREDENTIALS_PATH, GMAIL_TOKEN_PATH,
    MAX_EMAILS_TO_SCAN, GMAIL_QUERY
)
from src.predict import predict_email

def get_gmail_service():
    """Authenticates via OAuth2 and returns an authorized Gmail API service."""
    creds = None
    # The file token.json stores the user's access and refresh tokens
    if GMAIL_TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(GMAIL_TOKEN_PATH), GMAIL_SCOPES)
    
    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not GMAIL_CREDENTIALS_PATH.exists():
                raise FileNotFoundError(
                    f"Credentials file missing at {GMAIL_CREDENTIALS_PATH}. "
                    "Please follow setup instructions in README.md."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(GMAIL_CREDENTIALS_PATH), GMAIL_SCOPES
            )
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open(GMAIL_TOKEN_PATH, 'w') as token:
            token.write(creds.to_json())

    return build('gmail', 'v1', credentials=creds)

def _get_body(payload):
    """Recursively extracts the plain text body from a message payload."""
    if 'parts' in payload:
        for part in payload['parts']:
            if part['mimeType'] == 'text/plain':
                data = part['body'].get('data')
                if data:
                    return base64.urlsafe_b64decode(data).decode('utf-8', errors='replace')
        # If text/plain wasn't found in immediate parts, recurse
        for part in payload['parts']:
            body = _get_body(part)
            if body:
                return body
    else:
        # Simple single-part message
        data = payload.get('body', {}).get('data')
        if data:
            return base64.urlsafe_b64decode(data).decode('utf-8', errors='replace')
    return ""

def fetch_unread_emails(service, max_results: int = MAX_EMAILS_TO_SCAN) -> list[dict]:
    """Fetches unread emails from the inbox based on the GMAIL_QUERY."""
    results = service.users().messages().list(
        userId='me', q=GMAIL_QUERY, maxResults=max_results
    ).execute()
    messages = results.get('messages', [])
    
    emails = []
    for msg in messages:
        try:
            m = service.users().messages().get(userId='me', id=msg['id'], format='full').execute()
            headers = m['payload']['headers']
            
            subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), '(No Subject)')
            sender = next((h['value'] for h in headers if h['name'].lower() == 'from'), '(Unknown)')
            
            body = _get_body(m['payload'])
            if not body:
                body = m.get('snippet', '') # Fallback to snippet
                
            emails.append({
                "id": msg['id'],
                "subject": subject,
                "sender": sender,
                "body": body,
            })
        except Exception as e:
            print(f"Warning: Failed to fetch message {msg['id']}: {e}")
            continue
    return emails

def mark_as_spam(service, message_id: str):
    """Moves an email to the Gmail SPAM folder."""
    service.users().messages().modify(
        userId='me',
        id=message_id,
        body={
            'addLabelIds': ['SPAM'],
            'removeLabelIds': ['INBOX']
        }
    ).execute()

def scan_inbox(dry_run: bool = True) -> dict:
    """Authenticates, fetches unread emails, and classifies them."""
    service = get_gmail_service()
    emails = fetch_unread_emails(service)
    
    summary = {
        "total_scanned": 0,
        "spam_detected": 0,
        "ham_detected": 0,
        "spam_emails": [],
        "dry_run": dry_run,
    }
    
    table_rows = []
    for email in emails:
        pred = predict_email(email["body"])
        summary["total_scanned"] += 1
        
        is_spam = pred["label"] == "spam"
        if is_spam:
            summary["spam_detected"] += 1
            summary["spam_emails"].append({**email, "spam_probability": pred["spam_probability"]})
            if not dry_run:
                mark_as_spam(service, email["id"])
        else:
            summary["ham_detected"] += 1
            
        status = f"{Fore.RED}SPAM{Fore.RESET}" if is_spam else f"{Fore.GREEN}HAM{Fore.RESET}"
        table_rows.append([email["sender"][:30], email["subject"][:40], f"{pred['spam_probability']:.2%}", status])

    print("\n" + tabulate(table_rows, headers=["Sender", "Subject", "Spam Prob", "Result"], tablefmt="grid"))
    return summary