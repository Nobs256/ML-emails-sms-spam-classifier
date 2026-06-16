import os
import sys

# Add the project root to sys.path to allow importing 'src' and 'config'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, Email, SMS
from src.predict import predict_email  # Importing your existing ML logic
import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-key-for-testing'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///testbed.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()

@app.context_processor
def inject_counts():
    if current_user.is_authenticated:
        platform = session.get('platform', 'gmail')
        model = Email if platform == 'gmail' else SMS
        counts = {
            'inbox': model.query.filter_by(recipient_id=current_user.id, folder='inbox', is_read=False).count(),
            'spam': model.query.filter_by(recipient_id=current_user.id, folder='spam', is_read=False).count(),
            'trash': model.query.filter_by(recipient_id=current_user.id, folder='trash', is_read=False).count(),
        }
        return dict(counts=counts, platform=platform)
    return dict(counts={}, platform='gmail')

@app.before_request
def ensure_platform():
    """Forces selection if logged in but no platform is chosen."""
    if current_user.is_authenticated:
        if 'platform' not in session and request.endpoint not in ['selection', 'set_platform', 'static', 'logout']:
            return redirect(url_for('selection'))

@app.route('/api/counts')
@login_required
def get_counts():
    """API endpoint for AJAX sidebar updates."""
    platform = session.get('platform', 'gmail')
    model = Email if platform == 'gmail' else SMS
    return {
        'inbox': model.query.filter_by(recipient_id=current_user.id, folder='inbox', is_read=False).count(),
        'spam': model.query.filter_by(recipient_id=current_user.id, folder='spam', is_read=False).count(),
        'trash': model.query.filter_by(recipient_id=current_user.id, folder='trash', is_read=False).count(),
    }

@app.route('/')
def selection():
    """The new landing page to choose between Gmail or Messages."""
    return render_template('selection.html')

@app.route('/set_platform/<platform>')
def set_platform(platform):
    if platform not in ['gmail', 'messages']:
        return redirect(url_for('selection'))
    session['platform'] = platform
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    platform = session.get('platform', 'gmail')
    query = request.args.get('q', '')
    
    if platform == 'gmail':
        base_query = Email.query.filter_by(recipient_id=current_user.id, folder='inbox')
        if query:
            base_query = base_query.filter(Email.subject.contains(query) | Email.body.contains(query))
        items = base_query.order_by(Email.timestamp.desc()).all()
        return render_template('inbox.html', emails=items, title="Inbox", search_query=query)
    else:
        base_query = SMS.query.filter_by(recipient_id=current_user.id, folder='inbox')
        if query:
            base_query = base_query.filter(SMS.body.contains(query))
        items = base_query.order_by(SMS.timestamp.desc()).all()
        return render_template('messages_inbox.html', emails=items, title="Messages", search_query=query)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form.get('username')).first()
        if user and check_password_hash(user.password_hash, request.form.get('password')):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        hashed_pw = generate_password_hash(request.form.get('password'))
        new_user = User(
            username=request.form.get('username'),
            email_address=request.form.get('email'),
            phone_number=request.form.get('phone'),
            password_hash=hashed_pw
        )
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/view/<int:email_id>')
@login_required
def view_email(email_id):
    platform = session.get('platform', 'gmail')
    model = Email if platform == 'gmail' else SMS
    item = model.query.get_or_404(email_id)
    item.is_read = True
    db.session.commit()
    template = 'view_email.html' if platform == 'gmail' else 'view_message.html'
    return render_template(template, email=item)

@app.route('/spam')
@login_required
def spam_folder():
    platform = session.get('platform', 'gmail')
    if platform == 'gmail':
        emails = Email.query.filter_by(recipient_id=current_user.id, folder='spam').order_by(Email.timestamp.desc()).all()
        return render_template('inbox.html', emails=emails, title="Spam")
    else:
        messages = SMS.query.filter_by(recipient_id=current_user.id, folder='spam').order_by(SMS.timestamp.desc()).all()
        return render_template('messages_inbox.html', emails=messages, title="Spam")

@app.route('/sent')
@login_required
def sent_messages():
    platform = session.get('platform', 'gmail')
    if platform == 'gmail':
        emails = Email.query.filter_by(sender_address=current_user.email_address).order_by(Email.timestamp.desc()).all()
        return render_template('inbox.html', emails=emails, title="Sent")
    else:
        messages = SMS.query.filter_by(sender_number=current_user.phone_number).order_by(SMS.timestamp.desc()).all()
        return render_template('messages_inbox.html', emails=messages, title="Sent")

@app.route('/trash')
@login_required
def trash_folder():
    platform = session.get('platform', 'gmail')
    if platform == 'gmail':
        emails = Email.query.filter_by(recipient_id=current_user.id, folder='trash').order_by(Email.timestamp.desc()).all()
        return render_template('inbox.html', emails=emails, title="Trash")
    else:
        messages = SMS.query.filter_by(recipient_id=current_user.id, folder='trash').order_by(SMS.timestamp.desc()).all()
        return render_template('messages_inbox.html', emails=messages, title="Trash")

@app.route('/move/<int:email_id>/<string:folder>')
@login_required
def move_to_folder(email_id, folder):
    platform = session.get('platform', 'gmail')
    model = Email if platform == 'gmail' else SMS
    item = model.query.get_or_404(email_id)
    
    # Security check
    if item.recipient_id != current_user.id and (getattr(item, 'sender_address', None) != current_user.email_address and getattr(item, 'sender_number', None) != current_user.phone_number):
        return redirect(url_for('dashboard'))

    # Feedback Loop logic
    if item.folder == 'spam' and folder == 'inbox':
        item.is_manually_flagged = True # False Positive
    elif item.folder == 'inbox' and folder == 'spam':
        item.is_manually_flagged = True # False Negative (Manual Report)
        
    item.folder = folder
    db.session.commit()
    return redirect(request.referrer or url_for('dashboard'))

@app.route('/admin/metrics')
@login_required
def admin_metrics():
    def get_stats(model):
        total = model.query.filter(model.spam_score.isnot(None)).count()
        fps = model.query.filter_by(folder='inbox', is_manually_flagged=True).count()
        fns = model.query.filter_by(folder='spam', is_manually_flagged=True).count()
        accuracy = ((total - (fps + fns)) / total * 100) if total > 0 else 0
        return {'total': total, 'fps': fps, 'fns': fns, 'accuracy': accuracy}

    email_stats = get_stats(Email)
    sms_stats = get_stats(SMS)
    
    return render_template('admin.html', 
                           email_stats=email_stats, 
                           sms_stats=sms_stats,
                           current_platform=session.get('platform', 'gmail'))

@app.route('/send_email', methods=['POST'])
@login_required
def send_email():
    recipient_address = request.form.get('recipient')
    subject = request.form.get('subject')
    body = request.form.get('body')
    
    # Find target user
    recipient = User.query.filter_by(email_address=recipient_address).first()
    if not recipient:
        flash("User not found!", "danger")
        return redirect(url_for('dashboard'))

    # --- ML Integration ---
    prediction = predict_email(body)
    
    new_email = Email(
        sender_address=current_user.email_address,
        recipient_id=recipient.id,
        subject=subject,
        body=body,
        folder='spam' if prediction['label'] == 'spam' else 'inbox',
        spam_score=prediction['spam_probability']
    )
    db.session.add(new_email)
    db.session.commit()
    return redirect(url_for('dashboard'))

@app.route('/send_sms', methods=['POST'])
@login_required
def send_sms():
    recipient_number = request.form.get('recipient')
    body = request.form.get('body')
    
    # Find target user
    recipient = User.query.filter_by(phone_number=recipient_number).first()
    if not recipient:
        flash("Phone number not found!", "danger")
        return redirect(url_for('dashboard'))

    # --- ML Integration ---
    prediction = predict_email(body)
    
    new_sms = SMS(
        sender_number=current_user.phone_number,
        recipient_id=recipient.id,
        body=body,
        folder='spam' if prediction['label'] == 'spam' else 'inbox',
        spam_score=prediction['spam_probability']
    )
    db.session.add(new_sms)
    db.session.commit()
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=True)