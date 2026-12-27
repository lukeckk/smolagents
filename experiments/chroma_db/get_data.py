"""Print what is inside each file in this chroma_db folder.

Run from the repo root:
    python experiments/chroma_db/get_data.py
"""

import re
import sqlite3
import struct
from pathlib import Path

DB_DIR = Path(__file__).resolve().parent


def show_file_tree() -> None:
    print("=" * 60)
    print("1. FILES IN chroma_db/")
    print("=" * 60)
    for path in sorted(DB_DIR.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(DB_DIR)}  ({path.stat().st_size} bytes)")


def show_bin_files() -> None:
    print()
    print("=" * 60)
    print("2. .bin INDEX FILES (raw bytes - not readable text)")
    print("=" * 60)
    for path in sorted(DB_DIR.rglob("*.bin")):
        data = path.read_bytes()
        print(f"\n-- {path.relative_to(DB_DIR)} ({len(data)} bytes)")
        print(f"   first 64 bytes (hex): {data[:64].hex(' ')}")

        words = re.findall(rb"[\x20-\x7e]{4,}", data)
        print(f"   readable text strings found: {len(words)}")
        for word in words[:5]:
            print(f"     {word.decode()[:120]}")

        if path.name == "header.bin" and len(data) >= 40:
            ints = struct.unpack("<10I", data[:40])
            print(f"   first 10 little-endian uint32 values: {ints}")


def show_sqlite() -> None:
    print()
    print("=" * 60)
    print("3. chroma.sqlite3 TABLES (text, URL, dates, ids)")
    print("=" * 60)
    db_path = DB_DIR / "chroma.sqlite3"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        for table in tables:
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"\n-- table {table} ({count} rows) columns: {columns}")
            for row in conn.execute(f"SELECT * FROM {table} LIMIT 2"):
                shown = [str(value)[:120] for value in row]
                print(f"     {shown}")
    finally:
        conn.close()


def show_decoded() -> None:
    print()
    print("=" * 60)
    print("4. DECODED VIEW (ask Chroma itself - the readable way)")
    print("=" * 60)
    import chromadb

    client = chromadb.PersistentClient(path=str(DB_DIR))
    for collection in client.list_collections():
        print(f"\n-- collection: {collection.name} ({collection.count()} chunks)")
        result = collection.get(limit=2, include=["documents", "metadatas", "embeddings"])
        for doc_id, document, metadata, embedding in zip(
            result["ids"],
            result["documents"],
            result["metadatas"],
            result["embeddings"],
        ):
            print(f"   id:       {doc_id}")
            print(f"   document: {str(document)[:200]}")
            print(f"   metadata: {metadata}")
            print(f"   vector:   {len(embedding)} numbers, first 8: {[round(float(x), 4) for x in embedding[:8]]}")


if __name__ == "__main__":
    show_file_tree()
    show_bin_files()
    show_sqlite()
    show_decoded()
