"""Storage contract. Two implementations: in-memory (tests, demo) and Postgres (production).

Everything the agent knows about a customer lives here, not in process memory, so a
restart or a deploy never wipes a conversation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

ConversationState = Literal["bot", "human"]
Role = Literal["customer", "assistant", "agent"]  # agent = a person from the team
FollowupStatus = Literal[
    "drafting",  # message: claimed, being written
    "sending",  # reminder: claimed, going out
    "pending",  # message: waiting for a person to decide
    "approved",  # on its way out; if it stays here the process died while sending
    "rejected",
    "skipped",  # the model saw nothing to answer, e.g. the customer only said thanks
    "sent",
    "failed",  # the channel refused it; never retried on its own
    "obsolete",  # a person replied before it was sent
    "expired",  # approved too late; the next sweep writes a new one
]


@dataclass
class Conversation:
    id: str
    state: ConversationState = "bot"
    language: str | None = None
    handoff_reason: str | None = None
    # Since when the customer has been waiting for a person. None = nobody is waiting.
    waiting_since: datetime | None = None


@dataclass
class Followup:
    """One thing the proactive agent did, or wants to do, about a waiting customer.

    The id is derived from the conversation and the moment the wait began, so the same
    wait can never produce a second reminder or a second message.
    """

    id: str
    conversation_id: str
    kind: Literal["reminder", "message"]
    status: FollowupStatus
    text: str = ""
    valid_until: datetime | None = None


def followup_id(kind: str, conversation_id: str, waiting_since: datetime) -> str:
    """Same wait, same id. Hashed because the conversation id is a phone number, and this
    id ends up in URLs and logs."""
    key = f"{conversation_id}|{waiting_since.astimezone(UTC).isoformat()}"
    return f"{kind}-{hashlib.sha256(key.encode()).hexdigest()[:24]}"


@dataclass
class StoredMessage:
    role: Role
    content: str


@dataclass
class Claim:
    """Result of claiming an inbound message id.

    is_new=False means the channel redelivered a message we already handled:
    return the stored reply and do nothing else (no second LLM call, no second lead).
    """

    is_new: bool
    reply: str | None = None


@dataclass
class Lead:
    conversation_id: str
    name: str | None
    interest: str | None
    preferred_date: str | None
    language: str | None
    status: str = "new"


@dataclass
class TurnRecord:
    conversation_id: str
    message_id: str
    outcome: str
    models: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    attempts: int = 0
    tool_calls: list[str] = field(default_factory=list)
    guard_reasons: list[str] = field(default_factory=list)


class Store(Protocol):
    def init(self) -> None: ...

    def lock(self, conversation_id: str) -> AbstractContextManager[None]:
        """Serialise processing per conversation. Customers send three short messages
        in a row; without this, three LLM calls race and answer out of order."""
        ...

    def claim_message(self, message_id: str, conversation_id: str) -> Claim: ...
    def complete_message(self, message_id: str, reply: str | None) -> None: ...
    def release_message(self, message_id: str) -> None:
        """Undo a claim after a crash so the channel's redelivery is processed."""
        ...

    def get_or_create_conversation(self, conversation_id: str) -> Conversation: ...
    def update_conversation(self, conversation_id: str, **fields: Any) -> None: ...

    def start_waiting(self, conversation_id: str, at: datetime) -> None:
        """Start the clock. Keeps the earlier time if the customer is already waiting."""
        ...

    def stop_waiting(self, conversation_id: str) -> None: ...
    def waiting_conversations(
        self, after: datetime, until: datetime, limit: int
    ) -> list[Conversation]:
        """Waiting since `after` < t <= `until`, longest wait first."""
        ...

    def claim_followup(self, followup: Followup) -> bool:
        """Insert it unless the id exists. True = this caller owns the action."""
        ...

    def release_followup(self, followup_id: str) -> None: ...
    def get_followup(self, followup_id: str) -> Followup | None: ...
    def list_followups(self, status: FollowupStatus, limit: int) -> list[Followup]: ...
    def transition_followup(
        self,
        followup_id: str,
        from_status: FollowupStatus,
        to_status: FollowupStatus,
        text: str | None = None,
    ) -> bool:
        """Compare-and-set: False if someone else already moved it on."""
        ...

    def append_message(self, conversation_id: str, role: Role, content: str) -> None: ...
    def recent_messages(self, conversation_id: str, limit: int) -> list[StoredMessage]: ...

    def get_facts(self, conversation_id: str) -> dict[str, str]: ...
    def save_fact(self, conversation_id: str, key: str, value: str) -> None: ...

    def upsert_lead(self, lead: Lead) -> None: ...
    def get_lead(self, conversation_id: str) -> Lead | None: ...

    def record_turn(self, turn: TurnRecord) -> None: ...
    def turns(self, conversation_id: str) -> Iterator[TurnRecord]: ...
