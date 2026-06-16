# 📧 Gmail Clone: Flask & Bootstrap Testbed Plan

This document outlines the plan for a lightweight Gmail-like web application using Flask and Bootstrap. This environment is dedicated to testing our Spam Detection ML models with real-user workflows.

## 1. Technical Stack
- **Backend:** Flask (Python) - Integrates directly with `src/predict.py`.
- **Frontend:** HTML5 & Jinja2 Templates.
- **Styling:** Bootstrap 5 (via CDN for simplicity).
- **Interactions:** Vanilla JavaScript (Fetch API for asynchronous mail sending/marking).
- **Database:** SQLite with SQLAlchemy (to store Users and Emails).
- **Authentication:** Flask-Login for session management.

## 2. Aesthetic & Layout Guide
- **Primary Color:** `#0b57d0` (Google Blue)
- **Background:** `#f6f8fc` (Light Grey-Blue)
- **Sidebar Active:** `#d3e3fd` (Light Blue Pill)
- **Font:** 'Google Sans', Roboto, Arial, sans-serif.
- **Corners:** Heavily rounded (24px for buttons, 16px for containers).

## 2. Project Structure (Web App)
```
web_app/
├── static/
│   ├── css/
│   │   └── style.css          # Custom tweaks over Bootstrap
│   └── js/
│       └── main.js            # AJAX calls for spam marking
├── templates/
│   ├── base.html              # Layout with Sidebar & Navbar
│   ├── login.html
│   ├── register.html
│   ├── inbox.html             # List view
│   ├── view_email.html        # Detail view
│   └── compose.html           # Email form
├── app.py                     # Main Flask routes
└── models.py                  # Database Schema (User, Email)
```

## 3. Database Schema
### User Table
- `id`, `username`, `password_hash`, `email_address`.

### Email Table
- `id`, `sender_id`, `recipient_id`, `subject`, `body`, `timestamp`.
- `folder`: (inbox, sent, spam, trash).
- `spam_score`: Float (calculated by our ML model on arrival).
- `is_manually_flagged`: Boolean (to track human vs AI disagreement).

## 4. UI Components (Bootstrap-based)

### A. The Sidebar
Using a Bootstrap List Group for navigation:
- **Inbox** (shows count of non-spam unread).
- **Sent**.
- **Spam** (highlighted in red if new spam is detected).
- **Trash**.

### B. The Email List
A responsive Bootstrap table or list group:
- **Badges:** Use `<span class="badge bg-danger">Spam</span>` for items the model flags.
- **Tooltips:** Hovering over the spam badge shows the confidence percentage from `predict_email()`.

### C. The Compose Modal
A simple form that triggers the ML pipeline:
1. User clicks "Send".
2. `app.py` receives the data.
3. `app.py` calls `predict_email(body)`.
4. If `label == 'spam'`, the email is automatically saved to the recipient's `Spam` folder instead of `Inbox`.

## 5. ML Model Integration

### Prediction on Ingestion
```python
# Example logic in app.py
from src.predict import predict_email

@app.route('/send_email', methods=['POST'])
def send():
    prediction = predict_email(request.form['body'])
    folder = 'spam' if prediction['label'] == 'spam' else 'inbox'
    # Save to DB with prediction['spam_probability']
```

### Feedback Loop
When a user clicks "Not Spam" in the UI, a JavaScript `fetch()` request updates the DB and logs the text to a `feedback_data.csv` for future retraining sessions.