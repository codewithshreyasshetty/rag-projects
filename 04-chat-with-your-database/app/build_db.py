"""Rebuild the sample shop database. Run: python3 app/build_db.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from db_chat import build_sample_db

if __name__ == "__main__":
    path = build_sample_db(Path(__file__).resolve().parent.parent / "data" / "shop.db")
    print(f"built {path} (12 customers, 12 products, 48 orders)")
