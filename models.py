from flask_sqlalchemy import SQLAlchemy

# Initialize SQLAlchemy
db = SQLAlchemy()

# Model for storing conversation history
class Conversation(db.Model):
    """
    Defines the database table structure for storing chat messages.
    Each row represents one turn (either user or bot).
    """
    # Auto-incrementing primary key for the chat message
    id = db.Column(db.Integer, primary_key=True)
    
    # Links this message to a specific user session (FK, indexed for fast lookups)
    session_id = db.Column(db.Integer, nullable=False, index=True)
    
    # Role of the speaker: 'user' or 'bot'
    role = db.Column(db.String(10), nullable=False)
    
    # The actual message content
    message = db.Column(db.Text, nullable=False)
    
    # Timestamp of the message (used for ordering the conversation chronologically)
    timestamp = db.Column(db.DateTime, default=db.func.now())

    def __repr__(self):
        return f'<Conversation {self.id} (Session {self.session_id})>'