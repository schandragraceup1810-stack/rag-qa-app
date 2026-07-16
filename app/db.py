"""PostgreSQL + pgvector access layer."""
import os

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ragdb")

# all-MiniLM-L6-v2 produces 384-dimensional embeddings
EMBED_DIM = 384


def get_conn() -> psycopg.Connection:
    """Open a connection with the pgvector type adapter registered."""
    conn = psycopg.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def init_db() -> None:
    """Create the extension and chunks table if they don't exist."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id       BIGSERIAL PRIMARY KEY,
                source   TEXT NOT NULL,
                content  TEXT NOT NULL,
                embedding vector({EMBED_DIM})
            );
            """
        )
        # IVFFlat index for fast approximate nearest-neighbour search
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
            "ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
        )
        conn.commit()


def insert_chunks(source: str, contents: list[str], embeddings: list) -> int:
    """Store text chunks with their embeddings. Returns the number inserted."""
    with get_conn() as conn, conn.cursor() as cur:
        for content, embedding in zip(contents, embeddings):
            cur.execute(
                "INSERT INTO chunks (source, content, embedding) VALUES (%s, %s, %s);",
                (source, content, embedding),
            )
        conn.commit()
    return len(contents)


def search(query_embedding, top_k: int = 4) -> list[dict]:
    """Return the top_k most similar chunks by cosine distance."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT source, content, 1 - (embedding <=> %s) AS score
            FROM chunks
            ORDER BY embedding <=> %s
            LIMIT %s;
            """,
            (query_embedding, query_embedding, top_k),
        )
        rows = cur.fetchall()
    return [{"source": r[0], "content": r[1], "score": float(r[2])} for r in rows]
