"""The sweep (runs on a schedule) and the decisions people make on its drafts."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from ..catalog import Catalog
from ..channels import Sender
from ..config import Settings
from ..llm import LLM
from ..store import Conversation, Followup, Store, followup_id
from .graph import build_graph
from .policy import MESSAGE_WINDOW, OpeningHours, Rules, describe_time

log = logging.getLogger("agent_service.followup")

SCAN_LIMIT = 500
DRAFTS_PER_SWEEP = 10  # each one is a model call; the rest wait for the next sweep


class Notifier(Protocol):
    def notify(self, reminder: dict[str, Any]) -> None: ...


class LogNotifier:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def notify(self, reminder: dict[str, Any]) -> None:
        self.sent.append(reminder)
        log.info("reminder (not sent, LogNotifier)", extra={"reminder": reminder})


class WebhookNotifier:
    """POSTs the reminder as JSON: a Slack or Teams relay, an n8n webhook, a help desk."""

    def __init__(self, url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._url = url
        self._client = httpx.Client(timeout=10.0, transport=transport)

    def notify(self, reminder: dict[str, Any]) -> None:
        self._client.post(self._url, json=reminder).raise_for_status()


@dataclass
class Sweep:
    waiting: int = 0
    reminded: int = 0
    drafted: int = 0
    skipped: int = 0
    errors: int = 0


@dataclass
class Decision:
    status: str  # sent | failed | rejected | expired | obsolete | not_found | an earlier status
    applied: bool  # False = this call changed nothing for the customer


class FollowupService:
    def __init__(
        self,
        store: Store,
        llm: LLM,
        catalog: Catalog,
        settings: Settings,
        sender: Sender,
        notifier: Notifier,
        checkpointer: BaseCheckpointSaver,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.notifier = notifier
        self._tz = ZoneInfo(settings.timezone)
        self._clock = clock or (lambda: datetime.now(self._tz))
        self._hours = OpeningHours(catalog.business.get("opening_hours") or {})
        self._rules = Rules(
            agent_after=timedelta(minutes=settings.followup_agent_minutes),
            customer_after=timedelta(minutes=settings.followup_customer_minutes),
        )
        self._checkpointer = checkpointer
        self._graph = build_graph(
            store=store,
            llm=llm,
            sender=sender,
            checkpointer=checkpointer,
            business_name=catalog.business_name,  # type: ignore[arg-type]
            cost_usd=settings.cost_usd,
            history_messages=settings.history_messages,
            max_chars=settings.max_reply_chars,
        )

    def sweep(self) -> Sweep:
        """Look at everyone who is waiting and do what is due. Safe to run twice at once."""
        now = self._now()
        result = Sweep()
        waiting = self.store.waiting_conversations(
            after=now - MESSAGE_WINDOW,
            until=now - min(self._rules.agent_after, self._rules.customer_after),
            limit=SCAN_LIMIT,
        )
        if len(waiting) == SCAN_LIMIT:
            log.warning("sweep hit its scan limit, some customers were not checked")
        result.waiting = len(waiting)
        for conv in waiting:
            try:
                with self.store.lock(conv.id):
                    self._handle(conv.id, now, result)
            except Exception:
                # One broken conversation must not stop the others from being handled.
                result.errors += 1
                log.exception("follow-up failed", extra={"conversation_id": conv.id})
        log.info("sweep", extra={"sweep": result.__dict__})
        return result

    def decide(self, fid: str, *, approve: bool, text: str | None = None) -> Decision:
        """A person approves (optionally with their own wording) or rejects a draft."""
        followup = self.store.get_followup(fid)
        if followup is None or followup.kind != "message":
            return Decision("not_found", False)
        with self.store.lock(followup.conversation_id):
            followup = self.store.get_followup(fid)
            if followup is None:
                return Decision("not_found", False)
            if followup.status != "pending":
                return Decision(followup.status, False)  # e.g. a second click on "approve"

            if approve:
                conv = self.store.get_or_create_conversation(followup.conversation_id)
                if self._message_id(conv) != fid:
                    return self._close(fid, "obsolete")
                if followup.valid_until and self._now() >= followup.valid_until:
                    return self._close(fid, "expired")

            # Compare-and-set, so even without the lock only one click could get past here.
            if not self.store.transition_followup(
                fid, "pending", "approved" if approve else "rejected"
            ):
                return Decision("already decided", False)
            self._graph.invoke(
                Command(resume={"approved": approve, "text": (text or "").strip()}),
                self._thread(fid),
            )
            after = self.store.get_followup(fid)
            return Decision(after.status if after else "not_found", True)

    def _handle(self, conversation_id: str, now: datetime, result: Sweep) -> None:
        # Read again under the lock: a person may have replied since the scan.
        conv = self.store.get_or_create_conversation(conversation_id)
        fid = self._message_id(conv)
        if fid is None or conv.waiting_since is None:
            return
        is_open = self._hours.is_open(now)
        reminder_id = followup_id("reminder", conv.id, conv.waiting_since)
        message = self.store.get_followup(fid)
        if message and self._can_redraft(message, now):
            self._checkpointer.delete_thread(fid)
            self.store.release_followup(fid)
            message = None

        waited = now - conv.waiting_since
        for action in self._rules.due(
            waited,
            is_open=is_open,
            reminded=self.store.get_followup(reminder_id) is not None,
            messaged=message is not None,
        ):
            if action == "remind":
                self._remind(reminder_id, conv, waited)
                result.reminded += 1
            elif result.drafted + result.skipped < DRAFTS_PER_SWEEP:
                if self._draft(fid, conv, now, is_open) == "skipped":
                    result.skipped += 1
                else:
                    result.drafted += 1

    @staticmethod
    def _can_redraft(message: Followup, now: datetime) -> bool:
        """Nothing reached the customer, and the draft is of no use any more.

        "drafting" under the conversation lock means the process died half way: whoever was
        writing it would still be holding the lock.
        """
        if message.status in ("drafting", "expired"):
            return True
        stale = message.valid_until is not None and now >= message.valid_until
        return message.status == "pending" and stale

    def _remind(self, fid: str, conv: Conversation, waited: timedelta) -> None:
        self.store.claim_followup(Followup(fid, conv.id, "reminder", "sending"))
        history = self.store.recent_messages(conv.id, self.settings.history_messages)
        last = next((m.content for m in reversed(history) if m.role == "customer"), None)
        try:
            self.notifier.notify(
                {
                    "conversation_id": conv.id,
                    "waiting_minutes": int(waited.total_seconds() // 60),
                    "reason": conv.handoff_reason,
                    "last_message": last,
                }
            )
        except Exception:
            # A second reminder to the team is harmless, a missing one is not: try again.
            self.store.release_followup(fid)
            raise
        self.store.transition_followup(fid, "sending", "sent")

    def _draft(self, fid: str, conv: Conversation, now: datetime, is_open: bool) -> str:
        assert conv.waiting_since is not None
        # "We open at 08:00" is wrong at 08:05, and "someone will continue here" is wrong
        # after closing. So a draft is only valid until the next opening or closing.
        change = self._hours.next_change(now)
        language = conv.language or self.settings.default_language
        self.store.claim_followup(
            Followup(
                fid,
                conv.id,
                "message",
                "drafting",
                valid_until=min(change, conv.waiting_since + MESSAGE_WINDOW),
            )
        )
        self._graph.invoke(
            {
                "followup_id": fid,
                "conversation_id": conv.id,
                "language": language,
                "reopens": "" if is_open else describe_time(change, language),  # type: ignore[arg-type]
            },
            self._thread(fid),
        )
        after = self.store.get_followup(fid)
        return after.status if after else "missing"

    @staticmethod
    def _message_id(conv: Conversation) -> str | None:
        if conv.state != "human" or conv.waiting_since is None:
            return None
        return followup_id("message", conv.id, conv.waiting_since)

    def _close(self, fid: str, status: Any) -> Decision:
        self.store.transition_followup(fid, "pending", status)
        self._checkpointer.delete_thread(fid)
        return Decision(status, False)

    def _now(self) -> datetime:
        return self._clock().astimezone(self._tz)

    @staticmethod
    def _thread(fid: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": fid}}
