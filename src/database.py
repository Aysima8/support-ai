
import sqlite3
import json

from pathlib import Path
from contextlib import contextmanager


ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "chat_history.db"


# --------------------------------------------------
# Database Connection
# --------------------------------------------------

@contextmanager
def get_connection():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        with connection:
            yield connection
    finally:
        connection.close()


# --------------------------------------------------
# Database Initialization
# --------------------------------------------------

def init_db():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)


# --------------------------------------------------
# Create Conversation
# --------------------------------------------------

def create_conversation(title: str) -> int:

    title = title.strip()

    if len(title) > 60:
        title = title[:57] + "..."

    with get_connection() as conn:

        cursor = conn.execute(
            "INSERT INTO conversations (title) VALUES (?)",
            (title,)
        )

        return cursor.lastrowid


# --------------------------------------------------
# Save Message
# --------------------------------------------------

def save_message(conversation_id: int, message: dict):

    payload = json.dumps(message, ensure_ascii=False)

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO messages (conversation_id, payload)
            VALUES (?, ?)
            """,
            (conversation_id, payload)
        )


# --------------------------------------------------
# List Conversations
# --------------------------------------------------

def get_conversations():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT id, title, created_at
            FROM conversations
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]


# --------------------------------------------------
# Load Conversation Messages
# --------------------------------------------------

def load_messages(conversation_id: int):

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT payload
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

        return [
            json.loads(row["payload"])
            for row in rows
        ]


# --------------------------------------------------
# Terminal Test
# --------------------------------------------------

if __name__ == "__main__":

    init_db()

    print("Database initialized successfully.")
    print(f"Database path: {DB_PATH}")
    print("Conversations:", get_conversations())
