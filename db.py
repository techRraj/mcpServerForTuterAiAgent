"""PostgreSQL + pgvector database operations with multi-department support."""
import os
import uuid
from contextlib import contextmanager
from typing import Optional

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from dotenv import load_dotenv

# override=True यह सुनिश्चित करेगा कि .env फाइल वाला URL सिस्टम के पुराने URL को ओवरराइड कर दे
load_dotenv(override=True) 

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env.")

_pool: Optional[ConnectionPool] = None

def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            DATABASE_URL,
            min_size=1,
            max_size=10,
            timeout=30.0,
            kwargs={"connect_timeout": 30},
            # configure=_configure_conn,
        )
    return _pool

def _configure_conn(conn: psycopg.Connection) -> None:
    """Register pgvector types on every pooled connection.
    
    Kept for explicit use; NOT wired into the pool so that pool creation
    does not require the vector extension to already exist."""
    register_vector(conn)

@contextmanager
def get_conn():
    """Yield a pooled connection; commit on success, rollback on error."""
    pool = _get_pool()
    with pool.connection() as conn:
        yield conn

def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None

# ============================================================
# Init
# ============================================================
def init_db() -> None:
    """Create tables, index, and default departments."""
    with get_conn() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS departments (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100) UNIQUE NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                email VARCHAR(255) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                role VARCHAR(50) DEFAULT 'user',
                department_id INTEGER REFERENCES departments(id),
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                source VARCHAR(255),
                metadata JSONB DEFAULT '{}',
                department_id INTEGER REFERENCES departments(id),
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)

        # Dynamic dimension — matches EMBEDDING_DIM env var
        conn.execute(sql.SQL("""
            CREATE TABLE IF NOT EXISTS embeddings (
                id SERIAL PRIMARY KEY,
                document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                embedding halfvec({dim}),
                created_at TIMESTAMP DEFAULT NOW()
            )
        """).format(dim=sql.Literal(EMBEDDING_DIM)))

        # Verify existing dimension matches env (fail fast if model changed)
        row = conn.execute("""
            SELECT atttypmod FROM pg_attribute
            WHERE attrelid = 'embeddings'::regclass AND attname = 'embedding'
        """).fetchone()
        
        if row and row[0] > 0:
            # existing_dim = row[0] - 4  # halfvec stores dim-4 in typmod
            existing_dim = row[0]  # pgvector stores dimension directly in atttypmod (no offset)
            if existing_dim != EMBEDDING_DIM:
                print(f"[WARN] DB halfvec({existing_dim}) != EMBEDDING_DIM({EMBEDDING_DIM}). Recreating table.")
                conn.execute("DROP TABLE IF EXISTS embeddings CASCADE")
                conn.execute(sql.SQL("""
                    CREATE TABLE embeddings (
                        id SERIAL PRIMARY KEY,
                        document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                        embedding halfvec({dim}),
                        created_at TIMESTAMP DEFAULT NOW()
                    )
                """).format(dim=sql.Literal(EMBEDDING_DIM)))

        # HNSW index (only create if it doesn't exist)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS embeddings_hnsw_idx
            ON embeddings
            USING hnsw (embedding halfvec_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) NOT NULL,
                role VARCHAR(50) NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS conv_session_idx
            ON conversations(session_id, created_at DESC)
        """)

        defaults = [
            ("Legal", "Legal documents, contracts, case law"),
            ("Medical", "Medical records, symptoms, treatments"),
            ("HR", "HR policies, leave, benefits"),
            ("Engineering", "Technical docs, APIs, architecture"),
            ("Sales", "Product info, pricing, customer FAQs"),
            ("General", "General knowledge base"),
        ]
        for name, desc in defaults:
            conn.execute(
                "INSERT INTO departments (name, description) VALUES (%s, %s) "
                "ON CONFLICT (name) DO NOTHING",
                (name, desc),
            )
        conn.commit()

    print(f"[OK] Database initialized (halfvec({EMBEDDING_DIM}))")

# ============================================================
# Chunking
# ============================================================
def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Sentence-aware chunking with overlap."""
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        boundary = -1
        search_from = max(start + chunk_size // 2, end - 200)
        for i in range(end, search_from, -1):
            if text[i] in ".!?\n":
                boundary = i + 1
                break

        actual_end = boundary if boundary > start else end
        chunks.append(text[start:actual_end].strip())

        next_start = actual_end - chunk_overlap
        if next_start <= start:
            next_start = actual_end
        start = next_start

    return [c for c in chunks if c]

# ============================================================
# Documents
# ============================================================
def insert_document(
    content: str,
    source: str = "",
    metadata: Optional[dict] = None,
    department_id: Optional[int] = None,
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO documents (content, source, metadata, department_id) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (content, source, Jsonb(metadata or {}), department_id),
        )
        doc_id = cur.fetchone()[0]
        conn.commit()
        return doc_id

def insert_embeddings_batch(pairs: list[tuple[int, list[float]]]) -> None:
    """Insert multiple (document_id, embedding) pairs in one transaction."""
    if not pairs:
        return
    with get_conn() as conn:
        for doc_id, emb in pairs:
            conn.execute(
                "INSERT INTO embeddings (document_id, embedding) VALUES (%s, %s)",
                (doc_id, emb),
            )
        conn.commit()

def insert_embedding(document_id: int, embedding: list[float]) -> None:
    insert_embeddings_batch([(document_id, embedding)])

def list_documents(department_id: Optional[int] = None) -> list[dict]:
    with get_conn() as conn:
        if department_id is not None:
            cur = conn.execute("""
                SELECT d.id, d.content, d.source, d.metadata, d.department_id,
                       dep.name, d.created_at
                FROM documents d
                LEFT JOIN departments dep ON dep.id = d.department_id
                WHERE d.department_id = %s
                ORDER BY d.created_at DESC LIMIT 200
            """, (department_id,))
        else:
            cur = conn.execute("""
                SELECT d.id, d.content, d.source, d.metadata, d.department_id,
                       dep.name, d.created_at
                FROM documents d
                LEFT JOIN departments dep ON dep.id = d.department_id
                ORDER BY d.created_at DESC LIMIT 200
            """)
        return [
            {"id": r[0], "content": r[1][:200], "source": r[2], "metadata": r[3],
             "department_id": r[4], "department": r[5], "created_at": str(r[6])}
            for r in cur.fetchall()
        ]

def delete_document(doc_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        conn.commit()

# ============================================================
# Search — psycopg.sql (reviewer-safe, no f-string)
# ============================================================
def search_similar(
    query_embedding: list[float],
    top_k: int = 5,
    min_score: float = 0.0,
    source_filter: Optional[str] = None,
    department_id: Optional[int] = None,
) -> list[dict]:
    """Vector search with optional filters. Uses psycopg.sql composition."""
    conditions: list[sql.Composable] = [
        sql.SQL("1 - (e.embedding <=> %s::halfvec) >= %s")
    ]
    where_params: list = [query_embedding, min_score]

    if source_filter:
        conditions.append(sql.SQL("d.source = %s"))
        where_params.append(source_filter)

    if department_id is not None:
        conditions.append(sql.SQL("d.department_id = %s"))
        where_params.append(department_id)

    where_clause = sql.SQL(" AND ").join(conditions)

    query = sql.SQL("""
        SELECT d.id, d.content, d.source, d.metadata, d.department_id,
               1 - (e.embedding <=> %s::halfvec) AS similarity
        FROM embeddings e
        JOIN documents d ON d.id = e.document_id
        WHERE {where}
        ORDER BY e.embedding <=> %s::halfvec
        LIMIT %s
    """).format(where=where_clause)

    # Arg order matches placeholder order in the SQL above
    args = [query_embedding] + where_params + [query_embedding, top_k]

    with get_conn() as conn:
        cur = conn.execute(query, args)
        return [
            {"id": r[0], "content": r[1], "source": r[2], "metadata": r[3],
             "department_id": r[4], "similarity": float(r[5])}
            for r in cur.fetchall()
        ]

def get_stats(department_id: Optional[int] = None) -> dict:
    with get_conn() as conn:
        if department_id is not None:
            doc_count = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE department_id = %s",
                (department_id,),
            ).fetchone()[0]
            emb_count = conn.execute("""
                SELECT COUNT(*) FROM embeddings e
                JOIN documents d ON d.id = e.document_id
                WHERE d.department_id = %s
            """, (department_id,)).fetchone()[0]
        else:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            emb_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return {"document_count": doc_count, "embedding_count": emb_count}

# ============================================================
# Departments
# ============================================================
def list_departments() -> list[dict]:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT id, name, description FROM departments ORDER BY name"
        )
        return [{"id": r[0], "name": r[1], "description": r[2]} for r in cur.fetchall()]

def create_department(name: str, description: str = "") -> Optional[int]:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO departments (name, description) VALUES (%s, %s) "
            "ON CONFLICT (name) DO NOTHING RETURNING id",
            (name, description),
        )
        row = cur.fetchone()
        conn.commit()
        return row[0] if row else None

def get_department_by_id(dept_id: int) -> Optional[dict]:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT id, name, description FROM departments WHERE id = %s",
            (dept_id,),
        )
        row = cur.fetchone()
        return {"id": row[0], "name": row[1], "description": row[2]} if row else None

# ============================================================
# Users
# ============================================================
def create_user(
    email: str,
    password_hash: str,
    role: str = "user",
    department_id: Optional[int] = None,
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, role, department_id) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (email, password_hash, role, department_id),
        )
        uid = cur.fetchone()[0]
        conn.commit()
        return uid

def get_user_by_email(email: str) -> Optional[dict]:
    with get_conn() as conn:
        cur = conn.execute("""
            SELECT u.id, u.email, u.password_hash, u.role, u.department_id, d.name
            FROM users u
            LEFT JOIN departments d ON d.id = u.department_id
            WHERE u.email = %s
        """, (email,))
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row[0], "email": row[1], "password_hash": row[2],
            "role": row[3], "department_id": row[4], "department_name": row[5],
        }

def list_all_users() -> list[dict]:
    with get_conn() as conn:
        cur = conn.execute("""
            SELECT u.id, u.email, u.role, d.name, u.created_at
            FROM users u
            LEFT JOIN departments d ON d.id = u.department_id
            ORDER BY u.created_at DESC
        """)
        return [
            {"id": r[0], "email": r[1], "role": r[2],
             "department": r[3], "created_at": str(r[4])}
            for r in cur.fetchall()
        ]

def delete_user(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM users WHERE id = %s", (user_id,))
        conn.commit()

# ============================================================
# Conversations — get_history FIXED (latest 20, chronological)
# ============================================================
def save_message(session_id: str, role: str, content: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (session_id, role, content) VALUES (%s, %s, %s)",
            (session_id, role, content),
        )
        conn.commit()

def get_history(session_id: str, limit: int = 20) -> list[dict]:
    """Return the LATEST `limit` messages, in chronological order."""
    with get_conn() as conn:
        cur = conn.execute("""
            SELECT role, content FROM (
                SELECT role, content, created_at,id
                FROM conversations
                WHERE session_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s
            ) sub
            ORDER BY created_at ASC, id ASC
        """, (session_id, limit))
        return [{"role": r[0], "content": r[1]} for r in cur.fetchall()]


def create_session(session_id: Optional[str] = None) -> str:
    return session_id or str(uuid.uuid4())