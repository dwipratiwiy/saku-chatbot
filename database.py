"""
database.py - PostgreSQL + pgvector operations
Enhanced with guest user tracking, session management, and search.
"""
import psycopg2
from psycopg2.extras import RealDictCursor, Json
import pandas as pd
import numpy as np
import logging
import os
import uuid
import bcrypt
import re
from typing import Dict, Tuple, Optional, List
from contextlib import contextmanager
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()


logger = logging.getLogger(__name__)

# Config Database
DB_HOST = os.getenv("DB_HOST", "postgres") 
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_NAME = os.getenv("DB_NAME", "chatbot_saku")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres123")

# Konfigurasi Limit
GUEST_LIMIT = 3 

@contextmanager
def get_db_connection():
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST, port=DB_PORT, database=DB_NAME, user=DB_USER, password=DB_PASSWORD
        )
        yield conn
        conn.commit()
    except Exception as e:
        if conn: conn.rollback()
        logger.error(f"❌ Database connection error: {e}")
        raise
    finally:
        if conn: conn.close()

def create_tables_if_not_exists():
    commands = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        
        # 1. Tabel Knowledge Base (Vector Store)
        """
        CREATE TABLE IF NOT EXISTS knowledge_base (
            id SERIAL PRIMARY KEY,
            intent VARCHAR(255),
            pertanyaan TEXT NOT NULL,
            jawaban TEXT NOT NULL,
            embedding vector(768),
            source VARCHAR(100),
            embedding_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        
        # 2. Tabel Chat Sessions (Judul & User)
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id VARCHAR(255) PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            title VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        
        # 3. Tabel Chat History (Detail Pesan)
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id SERIAL PRIMARY KEY,
            session_id VARCHAR(255),
            user_id VARCHAR(255), 
            user_query TEXT,
            bot_response TEXT,
            intent VARCHAR(255),
            similarity_score FLOAT,
            response_source VARCHAR(100),
            metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        
        # 4. Tabel Users (Auth)
        """
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username VARCHAR(255),
            email VARCHAR(255),
            display_name VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            firebase_uid VARCHAR(255),
            is_phone_user BOOLEAN DEFAULT FALSE,
            phone_number VARCHAR(50) UNIQUE,
            password_hash VARCHAR(255)
        );
        """,
        
        # 5. Tabel Guest Usage Tracking (Poin 1 - Limit)
        """
        CREATE TABLE IF NOT EXISTS guest_usage (
            id SERIAL PRIMARY KEY,
            ip_address VARCHAR(45) NOT NULL,
            session_token VARCHAR(255),
            chat_count INTEGER DEFAULT 0,
            first_access TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_access TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_blocked BOOLEAN DEFAULT FALSE
        );
        """,
        
        # Indexing & Alterations
        "CREATE INDEX IF NOT EXISTS idx_guest_ip ON guest_usage(ip_address);",
        "CREATE INDEX IF NOT EXISTS idx_guest_token ON guest_usage(session_token);",
        "ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS session_id VARCHAR(255);",
    ]
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                for cmd in commands: 
                    try:
                        cur.execute(cmd)
                        conn.commit()
                    except Exception as e:
                        conn.rollback() 
                        logger.warning(f"⚠️ Migration warning: {e}")
        logger.info("✅ Database tables checked/repaired successfully.")
    except Exception as e:
        logger.error(f"❌ Failed to initialize tables: {e}")

# ============================================================
# GUEST USER TRACKING FUNCTIONS (Poin 1)
# ============================================================

def check_guest_limit(ip_address: str, session_token: str = None) -> Dict:
    """Cek apakah guest sudah mencapai limit 3 pesan."""
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                query = "SELECT * FROM guest_usage WHERE ip_address = %s ORDER BY last_access DESC LIMIT 1;"
                cur.execute(query, (ip_address,))
                record = cur.fetchone()
                
                if not record:
                    return {"allowed": True, "remaining": GUEST_LIMIT, "total_used": 0}
                
                chat_count = record['chat_count']
                if chat_count >= GUEST_LIMIT:
                    return {"allowed": False, "remaining": 0, "total_used": chat_count}
                
                return {"allowed": True, "remaining": GUEST_LIMIT - chat_count, "total_used": chat_count}
    except Exception as e:
        logger.error(f"❌ Check guest limit error: {e}")
        # Default allow jika error DB agar UX tidak rusak total
        return {"allowed": True, "remaining": GUEST_LIMIT}

def increment_guest_usage(ip_address: str, session_token: str = None) -> bool:
    """Menambah counter penggunaan guest."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM guest_usage WHERE ip_address = %s LIMIT 1", (ip_address,))
                record = cur.fetchone()
                
                if record:
                    cur.execute("UPDATE guest_usage SET chat_count = chat_count + 1, last_access = CURRENT_TIMESTAMP WHERE id = %s", (record[0],))
                else:
                    new_token = session_token or str(uuid.uuid4())
                    cur.execute("INSERT INTO guest_usage (ip_address, session_token, chat_count) VALUES (%s, %s, 1)", (ip_address, new_token))
                return True
    except Exception as e:
        logger.error(f"❌ Increment guest usage error: {e}")
        return False

def reset_guest_usage(ip_address: str) -> bool:
    """Menghapus data penggunaan guest (dipanggil saat Login berhasil)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM guest_usage WHERE ip_address = %s", (ip_address,))
                return True
    except: return False

# ============================================================
# SESSION MANAGEMENT (Poin 3, 5, 6)
# ============================================================

def format_session_title(text: str, max_words: int = 3) -> str:
    """Helper: Format judul maksimal 3 kata."""
    if not text or not text.strip(): return "Chat Baru"
    clean_text = re.sub(r'[^\w\s]', '', text).strip()
    words = clean_text.split()
    
    if len(words) <= max_words: title = ' '.join(words)
    else: title = ' '.join(words[:max_words]) + '...'
    
    return title.capitalize()

def create_session(user_id: str, title: str) -> str:
    """Buat sesi baru dengan judul otomatis."""
    session_id = str(uuid.uuid4())
    formatted_title = format_session_title(title)
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO chat_sessions (session_id, user_id, title) VALUES (%s, %s, %s)", (session_id, user_id, formatted_title))
        return session_id
    except Exception as e:
        logger.error(f"❌ Create session error: {e}")
        return None

def get_user_sessions(user_id: str) -> List[Dict]:
    """Ambil daftar sesi untuk sidebar (Poin 6)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT session_id, title, created_at FROM chat_sessions WHERE user_id = %s ORDER BY created_at DESC", (user_id,))
                return cur.fetchall()
    except: return []

def rename_session_db(session_id: str, new_title: str) -> bool:
    """Rename sesi (Poin 5)."""
    try:
        formatted_title = format_session_title(new_title, max_words=10) # Boleh lebih panjang kalau manual rename
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE chat_sessions SET title = %s WHERE session_id = %s", (formatted_title, session_id))
        return True
    except Exception as e:
        logger.error(f"❌ Rename error: {e}")
        return False

def delete_session_db(session_id: str) -> bool:
    """Hapus sesi & history (Poin 5)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chat_history WHERE session_id = %s", (session_id,))
                cur.execute("DELETE FROM chat_sessions WHERE session_id = %s", (session_id,))
        return True
    except Exception as e:
        logger.error(f"❌ Delete error: {e}")
        return False

def search_sessions_db(user_id: str, keyword: str) -> List[Dict]:
    """Search: Mencari di Judul Session DAN Isi Chat (Poin 3)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Query ini join table session dan history agar bisa cari isi pesan juga
                query = """
                    SELECT DISTINCT ON (s.session_id) s.session_id, s.title, s.created_at
                    FROM chat_sessions s
                    LEFT JOIN chat_history h ON s.session_id = h.session_id
                    WHERE s.user_id = %s
                      AND (s.title ILIKE %s OR h.user_query ILIKE %s)
                    ORDER BY s.session_id, s.created_at DESC;
                """
                search_term = f"%{keyword}%"
                cur.execute(query, (user_id, search_term, search_term))
                return cur.fetchall()
    except Exception as e:
        logger.error(f"❌ Search error: {e}")
        return []

# ============================================================
# HISTORY & AUTH
# ============================================================

def log_chat_history(user_query: str, bot_response: str, intent: str, metadata: Dict, user_id: str = None, session_id: str = None) -> bool:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                query = """
                    INSERT INTO chat_history (session_id, user_id, user_query, bot_response, intent, similarity_score, response_source, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """
                cur.execute(query, (session_id, user_id, user_query, bot_response, intent, metadata.get("similarity", 0.0), metadata.get("source", "unknown"), Json(metadata)))
                return True
    except Exception as e:
        logger.error(f"❌ Log chat error: {e}")
        return False

def get_chat_history_by_session(session_id: str) -> List[Dict]:
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT user_query, bot_response, intent, metadata FROM chat_history WHERE session_id = %s ORDER BY created_at ASC;", (session_id,))
                return cur.fetchall()
    except: return []

def get_chat_history_by_user(user_id: str) -> List[Dict]:
    """Mengambil history chat berdasarkan user (Placeholder untuk main.py)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM chat_history WHERE user_id = %s ORDER BY created_at DESC LIMIT 20;", (user_id,))
                return cur.fetchall()
    except: return []

def register_user_db(display_name: str, phone_number: str, password_hash: str, firebase_uid: str = None) -> bool:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                query = "INSERT INTO users (display_name, phone_number, password_hash, firebase_uid, is_phone_user) VALUES (%s, %s, %s, %s, %s) RETURNING id;"
                cur.execute(query, (display_name, phone_number, password_hash, firebase_uid, True))
                return True
    except psycopg2.IntegrityError: return False
    except Exception as e:
        logger.error(f"❌ Register error: {e}")
        return False

def login_user_db(phone_number: str, password: str) -> Optional[Dict]:
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Perbaikan: Menambahkan kolom 'email' agar tidak KeyError di main.py
                cur.execute("SELECT id, username, display_name, email, phone_number, password_hash FROM users WHERE phone_number = %s;", (phone_number,))
                user = cur.fetchone()
                if user and user['password_hash']:
                    if bcrypt.checkpw(password.encode('utf-8'), user['password_hash'].encode('utf-8')):
                        del user['password_hash']
                        return user
    except Exception as e: logger.error(f"❌ Login error: {e}")
    return None

# ============================================================
# VECTOR & DATA LOADING
# ============================================================

def load_data_from_postgres() -> Tuple[pd.DataFrame, np.ndarray]:
    try:
        with get_db_connection() as conn:
            df = pd.read_sql_query("SELECT id, intent, pertanyaan, jawaban, embedding FROM knowledge_base ORDER BY id;", conn)
            df = df.rename(columns={'intent': 'Intent', 'pertanyaan': 'Pertanyaan', 'jawaban': 'Jawaban'})
            if df.empty: return pd.DataFrame(), np.array([]).reshape(0, 768)
            
            embeddings_list = []
            valid_indices = []
            for idx, row in df.iterrows():
                emb_val = row['embedding']
                try:
                    if isinstance(emb_val, str): emb_arr = np.array([float(x) for x in emb_val.strip('[]').split(',')])
                    elif isinstance(emb_val, list) or isinstance(emb_val, np.ndarray): emb_arr = np.array(emb_val)
                    else: continue
                    if len(emb_arr) == 768:
                        embeddings_list.append(emb_arr)
                        valid_indices.append(idx)
                except: pass
            
            if not embeddings_list: return pd.DataFrame(), np.array([]).reshape(0, 768)
            return df.loc[valid_indices].reset_index(drop=True), np.array(embeddings_list, dtype=np.float32)
    except Exception as e:
        logger.error(f"❌ Load data error: {e}")
        return pd.DataFrame(), np.array([]).reshape(0, 768)

def insert_new_knowledge(data: Dict, embedding: np.ndarray) -> bool:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                emb_str = f"[{','.join(map(str, embedding.tolist()))}]"
                cur.execute("INSERT INTO knowledge_base (intent, pertanyaan, jawaban, embedding, source) VALUES (%s, %s, %s, %s::vector, %s)", 
                            (data["Intent"], data["Pertanyaan"], data["Jawaban"], emb_str, data.get("source", "self-learning")))
                return True
    except: return False

# Placeholders untuk fungsi yang mungkin di-import tapi belum terpakai penuh
def get_session_preview(user_id): return []
def get_user_stats(user_id): return {}

# Auto Run Migration
create_tables_if_not_exists()