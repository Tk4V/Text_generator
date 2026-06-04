"""SQLite persistence for continuity tracking."""
from .db import init_db, get_conn

__all__ = ["init_db", "get_conn"]
