"""SQLAlchemy engine/session management.

SQLite is the default (``data/app.db``). Set ``DATABASE_URL`` to a PostgreSQL or MySQL
URL (e.g. ``postgresql+psycopg://user:pass@host/db``) to use a server database; the ORM
models are database-agnostic. SQLite is suitable for single-user local use only.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

import config

_ENGINES: dict[str, Engine] = {}
_FACTORIES: dict[str, sessionmaker] = {}


def get_engine(url: str | None = None) -> Engine:
    url = url or config.DATABASE_URL
    if url not in _ENGINES:
        kwargs = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if url.startswith("sqlite:///") and ":memory:" not in url:
                config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, future=True, pool_pre_ping=True, **kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(engine, "connect")
            def _pragmas(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA journal_mode=WAL")
                cur.close()
        _ENGINES[url] = engine
        _FACTORIES[url] = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    return _ENGINES[url]


def init_db(url: str | None = None) -> Engine:
    from src.database.models import Base

    engine = get_engine(url)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    url = url or config.DATABASE_URL
    if url not in _FACTORIES:
        init_db(url)
    session = _FACTORIES[url]()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def database_status(url: str | None = None) -> dict:
    url = url or config.DATABASE_URL
    try:
        engine = init_db(url)
        tables = inspect(engine).get_table_names()
        safe_url = engine.url.render_as_string(hide_password=True)
        return {"ok": True, "backend": engine.dialect.name, "url": safe_url, "tables": tables}
    except Exception as exc:
        return {"ok": False, "error": exc.__class__.__name__}
