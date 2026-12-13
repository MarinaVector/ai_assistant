import sys
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from pgvector import Vector
import ollama  # <--- Используем локальную модель через Ollama

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

# Теперь используем локальную модель Ollama
EMBEDDING_MODEL = "nomic-embed-text"
DIMENSIONS = 768
DATABASE_URL = os.environ.get("DATABASE_URL")

# Функция embed переписана под Ollama
def embed(texts: list[str]) -> list[list[float]]:
    # Ollama принимает список текстов и возвращает список векторов
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return response['embeddings']

def index_documents():
    paths = [p for p in (BASE_DIR / "data" / "docs").glob("*") if p.is_file() and not p.name.startswith(".")]

    if not paths:
        print("В папке data/docs нет файлов для индексации!")
        return

    print(f"Найдено файлов: {len(paths)}. Читаю...")
    doc_texts = [path.read_text() for path in paths]
            
    with psycopg.connect(DATABASE_URL) as conn: 
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
     
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)

        register_vector(conn)
        
        # Очищаем таблицу перед новой индексацией
        conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY")

        print("Отправляю тексты в локальную модель Ollama...")
        # Вызываем embed без task_type
        vectors = embed(texts=doc_texts)

        data_to_insert = [(text, Vector(vec)) for text, vec in zip(doc_texts, vectors)]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                data_to_insert
            )
            
        conn.execute("""
            CREATE INDEX IF NOT EXISTS chunks_embedding_idx 
            ON chunks USING hnsw (embedding vector_cosine_ops)
        """)
    print("База данных успешно обновлена!")

def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        # Вызываем embed без task_type
        question_vector = Vector(embed([question])[0])

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """, (question_vector, top_k)
        ).fetchall()

def main():
    if "index" in sys.argv:
        index_documents()
        return

    print("Введите 'exit' или 'q' для выхода.")
    while True:
        question = input("\nВведите вопрос: ")
        
        if question.strip().lower() in ("exit", "q"):
            break
            
        if not question.strip():
            continue

        results = search(question)
        
        if not results:
            print("Ничего не найдено.")
            continue

        for id, content, distance in results:
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("---------------------")

if __name__ == "__main__":
    main()