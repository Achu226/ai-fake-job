"""Create the database tables (idempotent) and project folders.

    .venv\\Scripts\\python scripts\\initialize_database.py
    .venv\\Scripts\\python scripts\\initialize_database.py --purge-expired
"""
import argparse

import _bootstrap  # noqa: F401

import config
from src.database.connection import database_status, init_db
from src.database.repository import purge_expired


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--purge-expired", action="store_true", help="Delete submissions past their retention date")
    a = p.parse_args()
    config.ensure_directories()
    init_db()
    status = database_status()
    print(f"Database ready: {status['url']} ({len(status['tables'])} tables)")
    for t in status["tables"]:
        print("  -", t)
    if a.purge_expired:
        print(f"Purged {purge_expired()} expired submission(s).")


if __name__ == "__main__":
    main()
