-- ============================================================
-- init.sql - Auto-run saat PostgreSQL container pertama kali start
-- FIXED: Schema users yang benar untuk phone authentication
-- ============================================================

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Table: users (FIXED SCHEMA)
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(255),                    -- Nullable, auto-generated
    email VARCHAR(255),                       -- Nullable untuk phone users
    display_name VARCHAR(255),                -- User display name
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    
    -- Phone authentication fields
    firebase_uid VARCHAR(255),                -- Firebase UID
    is_phone_user BOOLEAN DEFAULT FALSE,      -- Flag for phone auth
    phone_number VARCHAR(50),                 -- Phone number
    password_hash VARCHAR(255)                -- Hashed password
);

-- Unique constraints (tapi TIDAK NOT NULL!)
CREATE UNIQUE INDEX IF NOT EXISTS users_username_unique ON users(username) WHERE username IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS users_email_unique ON users(email) WHERE email IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS users_phone_unique ON users(phone_number) WHERE phone_number IS NOT NULL;

-- Auto-generate username trigger
CREATE OR REPLACE FUNCTION auto_generate_username()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.username IS NULL THEN
        IF NEW.phone_number IS NOT NULL THEN
            NEW.username := 'user_' || NEW.phone_number;
        ELSIF NEW.display_name IS NOT NULL THEN
            NEW.username := lower(replace(NEW.display_name, ' ', '_')) || '_' || EXTRACT(EPOCH FROM NOW())::INTEGER;
        ELSIF NEW.email IS NOT NULL THEN
            NEW.username := split_part(NEW.email, '@', 1);
        ELSE
            NEW.username := 'user_' || NEW.id;
        END IF;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_auto_username
    BEFORE INSERT ON users
    FOR EACH ROW
    EXECUTE FUNCTION auto_generate_username();

-- Table: knowledge_base
CREATE TABLE IF NOT EXISTS knowledge_base (
    id SERIAL PRIMARY KEY,
    intent VARCHAR(100) NOT NULL,
    pertanyaan TEXT NOT NULL,
    jawaban TEXT NOT NULL,
    embedding vector(768),
    source VARCHAR(50) DEFAULT 'seed_data',
    embedding_strategy VARCHAR(50) DEFAULT 'intent_question',
    embedding_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSONB
);

-- Table: chat_sessions (NEW)
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id VARCHAR(255) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    title VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Table: chat_history (UPDATED)
CREATE TABLE IF NOT EXISTS chat_history (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255),                     -- Firebase UID, bukan INTEGER
    session_id VARCHAR(255),                  -- Session ID
    user_query TEXT NOT NULL,
    intent VARCHAR(100),
    intent_confidence FLOAT,
    bot_response TEXT NOT NULL,
    matched_question TEXT,
    similarity_score FLOAT,
    response_source VARCHAR(50),
    retrieval_method VARCHAR(50),
    response_time_ms INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    feedback INTEGER CHECK (feedback IN (-1, 0, 1)),
    feedback_text TEXT,
    metadata JSONB
);

-- Indexes untuk performa
CREATE INDEX IF NOT EXISTS idx_users_firebase ON users(firebase_uid);
CREATE INDEX IF NOT EXISTS idx_users_phone ON users(phone_number);

CREATE INDEX IF NOT EXISTS idx_knowledge_intent ON knowledge_base(intent);
CREATE INDEX IF NOT EXISTS idx_knowledge_source ON knowledge_base(source);
CREATE INDEX IF NOT EXISTS idx_knowledge_created ON knowledge_base(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON chat_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON chat_sessions(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_history(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_history(session_id);
CREATE INDEX IF NOT EXISTS idx_chat_created ON chat_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chat_source ON chat_history(response_source);

-- HNSW index untuk fast vector similarity search
CREATE INDEX IF NOT EXISTS idx_knowledge_embedding ON knowledge_base 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Function untuk auto-update updated_at
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_knowledge_updated_at
    BEFORE UPDATE ON knowledge_base
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Insert default admin user (UPDATED)
INSERT INTO users (username, email, display_name, is_active) 
VALUES ('admin', 'admin@chatbot-saku.com', 'System Admin', TRUE)
ON CONFLICT DO NOTHING;

-- Views untuk analytics (UPDATED)
CREATE OR REPLACE VIEW knowledge_stats AS
SELECT 
    intent,
    COUNT(*) as total,
    COUNT(CASE WHEN source = 'seed_data' THEN 1 END) as from_seed,
    COUNT(CASE WHEN source = 'gemini' THEN 1 END) as from_gemini,
    COUNT(CASE WHEN embedding IS NOT NULL THEN 1 END) as with_embedding,
    MIN(created_at) as first_added,
    MAX(created_at) as last_added
FROM knowledge_base
GROUP BY intent
ORDER BY total DESC;

CREATE OR REPLACE VIEW chat_stats AS
SELECT 
    DATE(created_at) as date,
    COUNT(*) as total_queries,
    COUNT(CASE WHEN response_source = 'retrieval' THEN 1 END) as retrieval_count,
    COUNT(CASE WHEN response_source = 'gemini_fallback' THEN 1 END) as gemini_count,
    AVG(similarity_score) as avg_similarity,
    AVG(response_time_ms) as avg_response_time,
    COUNT(CASE WHEN feedback = 1 THEN 1 END) as upvotes,
    COUNT(CASE WHEN feedback = -1 THEN 1 END) as downvotes
FROM chat_history
GROUP BY DATE(created_at)
ORDER BY date DESC;

-- User sessions view
CREATE OR REPLACE VIEW user_sessions_view AS
SELECT 
    s.session_id,
    s.user_id,
    s.title,
    s.created_at,
    COUNT(h.id) as message_count,
    MAX(h.created_at) as last_message_at
FROM chat_sessions s
LEFT JOIN chat_history h ON s.session_id = h.session_id
GROUP BY s.session_id, s.user_id, s.title, s.created_at
ORDER BY s.created_at DESC;

-- Phone users view
CREATE OR REPLACE VIEW phone_users_stats AS
SELECT 
    COUNT(*) as total_users,
    COUNT(CASE WHEN is_phone_user = TRUE THEN 1 END) as phone_users,
    COUNT(CASE WHEN is_phone_user = FALSE THEN 1 END) as email_users,
    COUNT(CASE WHEN last_login IS NOT NULL THEN 1 END) as active_users,
    COUNT(CASE WHEN is_active = TRUE THEN 1 END) as enabled_users
FROM users;

-- Log schema version
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    description TEXT
);

INSERT INTO schema_version (version, description) 
VALUES (2, 'Phone authentication support with auto-generated username')
ON CONFLICT (version) DO NOTHING;