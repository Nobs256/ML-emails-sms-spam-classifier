# 📧 Gmail Clone: ML Testbed

This sub-project is a high-fidelity Gmail clone designed as a sandbox for testing and evaluating our Email Spam Detection ML models. It allows researchers and developers to simulate a real-world email environment, send test messages, and observe model behavior in real-time.

## ✨ Features
- **Google Material Design 3 UI:** A pixel-perfect recreation of the modern Gmail interface using Bootstrap 5 and custom CSS.
- **Multi-user Testing:** Full support for user registration and login to simulate communication between different test accounts.
- **Real-time AI Classification:** Every sent message is processed by the trained ML pipeline (`src.predict`) before reaching the recipient.
- **Folder Management:** Fully functional Inbox, Sent, Spam, and Trash folders.
- **Model Transparency:** Visual spam probability indicators and confidence badges displayed directly in the message list and detail views.
- **Active Feedback Loop:** "Mark as Spam" and "Not Spam" actions track manual user corrections (False Positives and False Negatives) in the database.
- **Performance Dashboard:** A dedicated "Model Metrics" page to monitor field accuracy and error rates based on testbed interactions.

## 🛠️ Technical Stack
- **Backend:** Flask (Python)
- **Database:** SQLite with SQLAlchemy ORM
- **Frontend:** Jinja2 Templates, Bootstrap 5, Vanilla JavaScript
- **ML Integration:** Integrates directly with the project's Scikit-Learn Pipeline.

## 📋 Prerequisites & Requirements
Before running the web application, ensure you have:
1.  **Trained the Model:** The app requires a trained model artifact (e.g., `models/spam_model.pkl`) to function. Run `python main.py train` from the project root first.
2.  **Installed Dependencies:** In addition to the root `requirements.txt`, ensure these web-specific packages are installed:
    - `Flask`
    - `Flask-SQLAlchemy`
    - `Flask-Login`

```bash
pip install Flask Flask-SQLAlchemy Flask-Login
```

## 🏃 How to Run

To ensure the application correctly resolves the ML source modules and data paths, it should be executed from the project root:

```bash
# Navigate to the project root: c:\Users\nobs.is.coding\Desktop\MLemailspam\project\
python web_app/app.py
```

The application will be available at `http://127.0.0.1:5000`.

## 🧪 Testing Workflow
1.  **Register:** Create two test accounts (e.g., `alice@test.local` and `bob@test.local`).
2.  **Compose:** Log in as Alice and send various messages to Bob—mix legitimate business talk with common spam patterns.
3.  **Verify:** Log in as Bob. Check if the messages were correctly routed to the **Inbox** or **Spam** folder based on the AI's prediction.
4.  **Analyze:** Open a message to inspect the **AI Spam Analysis** panel and confidence score.
5.  **Feedback:** Use the folder action buttons to correct the AI if it makes a mistake. This logs a "manually flagged" event in the DB.
6.  **Review:** Visit the **Model Metrics** page to evaluate the real-world performance of your current model iteration.

---
*Developed as part of the Email Spam Detection System*