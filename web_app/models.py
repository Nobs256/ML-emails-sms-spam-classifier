from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email_address = db.Column(db.String(150), unique=True, nullable=False)
    phone_number = db.Column(db.String(20), unique=True, nullable=True)
    password_hash = db.Column(db.String(256), nullable=False)
    # Relationship to emails received
    emails_received = db.relationship('Email', backref='recipient', lazy=True, foreign_keys='Email.recipient_id')
    messages_received = db.relationship('SMS', backref='recipient', lazy=True, foreign_keys='SMS.recipient_id')

class Email(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_address = db.Column(db.String(150), nullable=False)
    recipient_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    subject = db.Column(db.String(200), nullable=False)
    body = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    folder = db.Column(db.String(20), default='inbox') # inbox, spam, sent, trash
    spam_score = db.Column(db.Float) # The probability from our ML model
    is_read = db.Column(db.Boolean, default=False)
    is_manually_flagged = db.Column(db.Boolean, default=False)

class SMS(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_number = db.Column(db.String(20), nullable=False)
    recipient_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    body = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    folder = db.Column(db.String(20), default='inbox') # inbox, spam, trash
    spam_score = db.Column(db.Float) # The probability from our ML model
    is_read = db.Column(db.Boolean, default=False)
    is_manually_flagged = db.Column(db.Boolean, default=False)