"""
embedding.py - Generate embeddings dan insert ke PostgreSQL (Smart Skip)
OPTIMIZED: Batch encoding + bulk insert
"""

import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm
import logging
import sys
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from database import get_db_connection, insert_new_knowledge

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# KONFIGURASI
MODEL_NAME = os.getenv("MODEL_PATH_SBERT", "indobenchmark/indobert-base-p1")
DATASET_CSV = "Dataset Chatbot SAKU.csv"
EMBEDDING_STRATEGY = "intent_question"
BATCH_SIZE = 64        # Encode N teks sekaligus (naikan ke 128 jika RAM cukup)
INSERT_BATCH = 500     # Bulk insert ke DB setiap N rows

FORCE_REINDEX = os.getenv("FORCE_REINDEX", "False").lower() == "true"


# MENGHASILKAN EMBEDDING TEXT
def generate_embedding_text(row: pd.Series, strategy: str) -> str:
    """Generate teks yang akan di-embedding"""
    pertanyaan = str(row["Pertanyaan"]).lower().strip()

    if strategy == "question_only":
        return pertanyaan
    elif strategy == "intent_question":
        return f"[{row['Intent']}] {pertanyaan}"
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# MENGECEK DATA YANG TERSEDIA DI DATABASE KALAU ADA SKIP EMBEDDING
def check_and_clear_data() -> bool:
    """
    Cek apakah data sudah ada.
    Returns:
        True jika harus lanjut embedding.
        False jika harus skip.
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM knowledge_base;")
                total = cur.fetchone()[0]

                if total > 0:
                    if FORCE_REINDEX:
                        logger.warning(f"  Ditemukan {total} data, tapi FORCE_REINDEX=True.")
                        logger.info("  Menghapus data lama...")
                        cur.execute("TRUNCATE TABLE knowledge_base RESTART IDENTITY CASCADE;")
                        return True
                    else:
                        logger.info(f" Database sudah berisi {total} data.")
                        logger.info(" SKIP Embedding process.")
                        return False
                else:
                    logger.info(" Database kosong. Memulai proses embedding baru.")
                    return True

    except Exception as e:
        logger.warning(f"  Error checking data (Mungkin tabel belum ada): {e}")
        return True


# BULK INSERT ke database
def bulk_insert(records: list):
    """Insert banyak record sekaligus ke knowledge_base"""
    if not records:
        return 0, 0

    success = 0
    failed = 0

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                for data, embedding in records:
                    try:
                        # Pakai insert_new_knowledge yang sudah ada,
                        # atau ganti dengan executemany jika ingin lebih cepat lagi
                        cur.execute(
                            """
                            INSERT INTO knowledge_base
                                (intent, pertanyaan, jawaban, source, embedding_text, embedding)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                data["Intent"],
                                data["Pertanyaan"],
                                data["Jawaban"],
                                data["source"],
                                data["embedding_text"],
                                embedding.tolist(),
                            )
                        )
                        success += 1
                    except Exception as e:
                        logger.warning(f"  Insert failed: {e}")
                        failed += 1
                conn.commit()
    except Exception as e:
        logger.error(f"  Bulk insert connection error: {e}")
        failed += len(records)

    return success, failed


# ============================================================
# MAIN MIGRATION PROCESS
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("SMART EMBEDDING CHECK")
    logger.info("=" * 60)

    # 1. Cek apakah perlu embedding?
    should_run = check_and_clear_data()

    if not should_run:
        logger.info(" Database ready. Exiting script.")
        return

    # 2. Load Model
    logger.info(f" Loading model: {MODEL_NAME}")
    try:
        model = SentenceTransformer(MODEL_NAME)
        logger.info(" Model loaded")
    except Exception as e:
        logger.error(f" Failed to load model: {e}")
        sys.exit(1)

    # 3. Load CSV
    logger.info(f" Loading CSV: {DATASET_CSV}")
    try:
        if not os.path.exists(DATASET_CSV):
            raise FileNotFoundError(f"File {DATASET_CSV} tidak ditemukan.")

        df = pd.read_csv(DATASET_CSV)
        logger.info(f" Loaded {len(df)} rows")

        required = ["Intent", "Pertanyaan", "Jawaban"]
        df.columns = [c.strip() for c in df.columns]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")

        df = df.drop_duplicates(subset=["Intent", "Pertanyaan"], keep="first").reset_index(drop=True)
        logger.info(f" After dedup: {len(df)} rows")

    except Exception as e:
        logger.error(f" Failed to load CSV: {e}")
        sys.exit(1)

    # 4. Generate semua embedding text dulu (cepat, hanya string ops)
    logger.info("=" * 60)
    logger.info(f" Strategy: {EMBEDDING_STRATEGY}")
    logger.info(f" Generating {len(df)} embedding texts...")

    texts = [generate_embedding_text(row, EMBEDDING_STRATEGY) for _, row in df.iterrows()]

    # 5. BATCH ENCODE — jauh lebih cepat dari satu-satu
    logger.info(f" Batch encoding (batch_size={BATCH_SIZE})...")
    logger.info("=" * 60)

    try:
        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,   # progress bar otomatis dari encode
        )
        logger.info(f" Encoding selesai. Shape: {embeddings.shape}")
    except Exception as e:
        logger.error(f" Batch encoding failed: {e}")
        sys.exit(1)

    # 6. BULK INSERT ke database
    logger.info(f" Inserting ke database (batch={INSERT_BATCH})...")

    success_count = 0
    failed_count = 0

    buffer = []
    for idx, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Inserting")):
        data = {
            "Intent": row["Intent"],
            "Pertanyaan": row["Pertanyaan"],
            "Jawaban": row["Jawaban"],
            "source": "seed_csv",
            "embedding_text": texts[idx],
        }
        buffer.append((data, embeddings[idx]))

        # Flush buffer setiap INSERT_BATCH rows
        if len(buffer) >= INSERT_BATCH:
            s, f = bulk_insert(buffer)
            success_count += s
            failed_count += f
            buffer.clear()

    # Flush sisa buffer
    if buffer:
        s, f = bulk_insert(buffer)
        success_count += s
        failed_count += f

    logger.info("=" * 60)
    logger.info(f" SUMMARY: Success={success_count}, Failed={failed_count}")
    logger.info(" MIGRATION COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n Interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n Unexpected error: {e}", exc_info=True)
        sys.exit(1)