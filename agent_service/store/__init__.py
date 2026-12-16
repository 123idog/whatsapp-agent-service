from .base import (
    Claim,
    Conversation,
    Followup,
    Lead,
    Store,
    StoredMessage,
    TurnRecord,
    followup_id,
)
from .memory import MemoryStore


def make_store(database_url: str | None) -> Store:
    if database_url:
        from .postgres import PostgresStore

        return PostgresStore(database_url)
    return MemoryStore()


__all__ = [
    "Claim",
    "Conversation",
    "Followup",
    "Lead",
    "MemoryStore",
    "StoredMessage",
    "Store",
    "TurnRecord",
    "followup_id",
    "make_store",
]
