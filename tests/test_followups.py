"""The proactive agent, driven by a clock we control. Skipped when LangGraph is not installed.

Everything that depends on saved state runs twice: in memory, and (in CI) on Postgres.
"""

import base64
import json
import threading
import time
import uuid
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("langgraph.graph", exc_type=ImportError)

from agent_service.app import create_app
from agent_service.channels import LogSender
from agent_service.config import Settings
from agent_service.llm import LLMError, ScriptedLLM
from agent_service.llm.scripted import reply
from agent_service.pipeline import AgentService, Inbound
from agent_service.proactive.graph import TEMPLATE, TEMPLATE_CLOSED, make_checkpointer
from agent_service.proactive.service import FollowupService, LogNotifier
from agent_service.store import Followup, MemoryStore, followup_id

from .conftest import postgres_url

TZ = ZoneInfo("Asia/Jerusalem")
TUESDAY_10 = datetime(2026, 6, 2, 10, 0, tzinfo=TZ)  # open
GOOD = "קיבלנו את הפנייה לגבי הסיור, ונציג מהצוות ימשיך איתך כאן."


class World:
    """One business with a movable clock. `restart()` throws away every process-local object."""

    def __init__(self, catalog, url):
        self.catalog, self.url = catalog, url
        self.now = TUESDAY_10
        self.phone = f"test-{uuid.uuid4().hex[:10]}"
        self.llm, self.sender, self.notifier = ScriptedLLM([]), LogSender(), LogNotifier()
        self.settings = Settings(database_url=url or "", api_key="test-key")
        self._open = []
        self._memory = None if url else (MemoryStore(), make_checkpointer(""))
        self.restart()

    def restart(self):
        self.close()
        if self._memory:
            self.store, saver = self._memory
        else:
            from agent_service.store.postgres import PostgresStore

            self.store = PostgresStore(self.url)
            self.store.init()
            saver = make_checkpointer(self.url)
            self._open = [self.store, saver.conn]
        deps = (self.store, self.llm, self.catalog, self.settings)
        self.agent = AgentService(*deps, clock=lambda: self.now)
        self.followups = FollowupService(
            *deps, self.sender, self.notifier, saver, clock=lambda: self.now
        )

    def close(self):
        for resource in self._open:
            resource.close()
        self._open = []

    def customer_waits(self, text="אשמח לדבר עם נציג על הסיור", at=None):
        self.now = at or self.now
        self.store.get_or_create_conversation(self.phone)
        self.store.update_conversation(self.phone, state="human", handoff_reason="asked")
        self.agent.handle(Inbound(uuid.uuid4().hex, self.phone, text))

    def later(self, **kwargs):
        self.now += timedelta(**kwargs)
        return self.followups.sweep()

    @property
    def draft(self) -> Followup | None:
        conv = self.store.get_or_create_conversation(self.phone)
        return self.store.get_followup(followup_id("message", self.phone, conv.waiting_since))

    @property
    def reminders(self):
        return [r for r in self.notifier.sent if r["conversation_id"] == self.phone]

    @property
    def sent(self):
        return [text for to, text in self.sender.sent if to == self.phone]


@pytest.fixture(params=["memory", "postgres"])
def world(request, catalog):
    url = postgres_url() if request.param == "postgres" else None
    if request.param == "postgres" and not url:
        pytest.skip("TEST_DATABASE_URL not set")
    w = World(catalog, url)
    if url:  # the sweep looks at everyone, so leftovers from other tests would interfere
        with w.store._pool.connection() as conn:
            conn.execute("UPDATE conversations SET waiting_since = NULL")
    yield w
    w.close()


def test_nothing_happens_before_the_first_deadline(world):
    world.customer_waits()
    world.later(minutes=9)
    assert world.reminders == [] and world.draft is None


def test_handoff_by_the_bot_starts_the_clock(world):
    world.llm.steps = [LLMError("down")]
    out = world.agent.handle(Inbound(uuid.uuid4().hex, world.phone, "היי"))
    assert out.handed_off
    world.later(minutes=10)
    assert len(world.reminders) == 1


def test_team_is_reminded_once(world):
    world.customer_waits()
    world.later(minutes=10)
    world.later(minutes=5)
    assert len(world.reminders) == 1
    assert world.reminders[0]["waiting_minutes"] == 10
    assert world.reminders[0]["last_message"] == "אשמח לדבר עם נציג על הסיור"
    assert world.draft is None


def test_writing_again_does_not_restart_the_clock(world):
    world.customer_waits()
    world.now += timedelta(minutes=8)
    world.customer_waits("הלו?")
    world.later(minutes=2)
    assert len(world.reminders) == 1 and world.reminders[0]["last_message"] == "הלו?"


def test_failed_reminder_is_retried(world):
    world.customer_waits()
    working = world.notifier.notify

    def broken(reminder):
        raise RuntimeError("webhook down")

    world.notifier.notify = broken
    assert world.later(minutes=10).errors == 1
    world.notifier.notify = working
    world.later(minutes=1)
    assert len(world.reminders) == 1


def test_draft_waits_for_approval_and_survives_a_restart(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    draft = world.draft
    assert (draft.status, draft.text) == ("pending", GOOD)
    assert world.sent == []  # nothing goes out without a person

    world.restart()
    assert world.followups.decide(draft.id, approve=True).status == "sent"
    assert world.sent == [GOOD]
    assert world.store.recent_messages(world.phone, 1)[0].content == GOOD


def test_approving_twice_sends_once(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    fid, results = world.draft.id, []
    read = world.store.get_followup

    def slow_read(followup_id):  # every click sees "pending" before any of them acts
        followup = read(followup_id)
        time.sleep(0.05)
        return followup

    world.store.get_followup = slow_read

    def click():
        results.append(world.followups.decide(fid, approve=True).applied)

    threads = [threading.Thread(target=click) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [False, False, False, True]
    assert world.sent == [GOOD]


def test_one_message_per_wait(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    world.followups.decide(world.draft.id, approve=True)
    world.later(minutes=30)
    world.later(hours=2)
    assert world.sent == [GOOD] and len(world.llm.calls) == 1


def test_parallel_sweeps_act_once(world):
    world.llm.steps = [reply(GOOD), reply(GOOD)]
    world.customer_waits()
    world.now += timedelta(minutes=30)
    threads = [threading.Thread(target=world.followups.sweep) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(world.reminders) == 1 and len(world.llm.calls) == 1


def test_person_can_change_the_wording(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    world.followups.decide(world.draft.id, approve=True, text="מיד חוזרים אליך!")
    assert world.sent == ["מיד חוזרים אליך!"]
    assert world.draft.text == "מיד חוזרים אליך!"


def test_rejected_draft_is_final(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    assert world.followups.decide(world.draft.id, approve=False).status == "rejected"
    world.later(minutes=30)
    assert world.sent == [] and world.draft.status == "rejected"


def test_human_reply_cancels_the_draft(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    fid = world.draft.id
    world.agent.record_agent_reply(world.phone, "היי, כאן דנה, איך אפשר לעזור?")
    assert world.store.get_followup(fid).status == "obsolete"
    decision = world.followups.decide(fid, approve=True)
    assert (decision.status, decision.applied) == ("obsolete", False)
    world.later(minutes=60)
    assert world.sent == [] and len(world.reminders) == 1


def test_a_new_wait_starts_after_the_human_reply(world):
    world.customer_waits()
    world.later(minutes=10)
    world.agent.record_agent_reply(world.phone, "בודקת")
    world.now += timedelta(minutes=20)
    world.customer_waits("יש חדש?")
    world.later(minutes=10)
    assert len(world.reminders) == 2


def test_after_hours_message_says_when_we_open_and_nobody_is_reminded(world):
    world.llm.steps = [LLMError("down")]
    world.customer_waits(at=TUESDAY_10.replace(hour=20))
    world.later(minutes=30)
    assert world.reminders == []
    assert world.draft.text == TEMPLATE_CLOSED["hebrew"].format(reopens="יום רביעי ב-08:00")


def test_weekend_skips_the_closed_day(world):
    world.llm.steps = [LLMError("down")]
    friday = datetime(2026, 6, 5, 14, 30, tzinfo=TZ)
    world.customer_waits(at=friday)
    world.later(minutes=30)
    assert "יום ראשון ב-08:00" in world.draft.text


def test_night_draft_is_replaced_in_the_morning(world):
    world.llm.steps = [
        reply("אנחנו סגורים וחוזרים ביום רביעי ב-08:00, ונציג ימשיך איתך."),
        reply(GOOD),
    ]
    world.customer_waits(at=TUESDAY_10.replace(hour=20))
    world.later(minutes=30)
    fid = world.draft.id
    world.now = (TUESDAY_10 + timedelta(days=1)).replace(hour=8, minute=5)
    assert world.followups.decide(fid, approve=True).status == "expired"
    world.followups.sweep()
    assert world.sent == [] and len(world.reminders) == 1
    assert (world.draft.status, world.draft.text) == ("pending", GOOD)
    world.followups.decide(world.draft.id, approve=True)
    assert world.sent == [GOOD]


def test_customer_is_left_alone_after_24_hours(world):
    world.customer_waits()
    world.later(hours=24)
    assert world.reminders == [] and world.draft is None


def test_invented_promise_is_rewritten(world):
    world.llm.steps = [reply("נציג יחזור אליך בתוך 5 דקות."), reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    assert world.draft.text == GOOD
    assert "a number the customer never mentioned" in world.llm.calls[1][-1]["content"]


def test_two_bad_drafts_fall_back_to_a_fixed_text(world):
    world.llm.steps = [reply("We will be right back"), reply("מתי נוח לך?")]
    world.customer_waits()
    world.later(minutes=30)
    assert world.draft.text == TEMPLATE["hebrew"]


def test_thanks_needs_no_message(world):
    world.llm.steps = [reply("NO_MESSAGE")]
    world.customer_waits("תודה רבה!")
    assert world.later(minutes=30).skipped == 1
    world.later(minutes=10)
    assert world.draft.status == "skipped" and len(world.llm.calls) == 1


def test_failed_send_is_reported_and_never_retried(world):
    world.llm.steps = [reply(GOOD)]
    world.customer_waits()
    world.later(minutes=30)
    attempts = []

    def broken(to, text):
        attempts.append(to)
        raise RuntimeError("channel down")

    world.sender.send = broken
    assert world.followups.decide(world.draft.id, approve=True).status == "failed"
    world.later(minutes=30)
    assert not world.followups.decide(world.draft.id, approve=True).applied
    assert len(attempts) == 1


def test_crash_while_drafting_is_recovered(world):
    class Crash(BaseException):
        """Stands in for a killed process: no `except Exception` gets to clean up."""

    def die(messages):
        raise Crash

    world.llm.steps = [die, reply(GOOD)]
    world.customer_waits()
    with pytest.raises(Crash):
        world.later(minutes=30)
    assert world.draft.status == "drafting"
    world.restart()
    world.later(minutes=1)
    assert world.draft.status == "pending" and len(world.reminders) == 1


def test_one_broken_conversation_does_not_stop_the_others(world):
    world.customer_waits()
    first = world.phone
    world.phone = f"test-{uuid.uuid4().hex[:10]}"
    world.customer_waits()
    working = world.notifier.notify

    def broken_for_first(reminder):
        if reminder["conversation_id"] == first:
            raise RuntimeError("boom")
        working(reminder)

    world.notifier.notify = broken_for_first
    assert world.later(minutes=10).errors == 1
    assert len(world.reminders) == 1


def test_api(world):
    world.llm.steps = [reply(GOOD)]
    app = create_app(world.agent, world.sender, world.settings, world.followups)
    c, auth = TestClient(app), {"Authorization": "Bearer test-key"}
    world.customer_waits()
    world.now += timedelta(minutes=30)
    assert c.post("/v1/followups/sweep").status_code == 401
    swept = c.post("/v1/followups/sweep", headers=auth).json()
    assert (swept["reminded"], swept["drafted"]) == (1, 1)

    pending = c.get("/v1/followups", headers=auth).json()
    fid = next(f["id"] for f in pending if f["conversation_id"] == world.phone)
    assert world.phone not in fid  # ids go into URLs and logs
    assert c.post(f"/v1/followups/{fid}/approve", headers=auth).json() == {"status": "sent"}
    assert c.post(f"/v1/followups/{fid}/approve", headers=auth).status_code == 409
    assert c.post("/v1/followups/message-nope/reject", headers=auth).status_code == 404

    url = f"/v1/conversations/{world.phone}/agent-reply"
    assert c.post(url, headers=auth, json={"text": "היי, כאן דנה"}).json() == {"state": "human"}
    state = c.get(f"/v1/conversations/{world.phone}", headers=auth).json()
    assert state["conversation"]["waiting_since"] is None
    assert state["messages"][-1] == {"role": "agent", "content": "היי, כאן דנה"}


def test_scheduler_identity_opens_only_the_sweep(world, monkeypatch):
    world.settings.sweep_invoker = "scheduler@example.iam"
    world.settings.sweep_audience = "https://service.example"
    seen = []

    def verify(token, *, audience, email):
        seen.append((audience, email))
        return token == "good.jwt.token"

    monkeypatch.setattr("agent_service.app.is_service_account", verify)
    c = TestClient(create_app(world.agent, world.sender, world.settings, world.followups))

    def status(method, path, token):
        return c.request(method, path, headers={"Authorization": f"Bearer {token}"}).status_code

    assert status("POST", "/v1/followups/sweep", "good.jwt.token") == 200
    assert seen == [("https://service.example", "scheduler@example.iam")]
    assert status("POST", "/v1/followups/sweep", "evil.jwt.token") == 401
    assert status("POST", "/v1/followups/sweep", "test-key") == 200
    assert status("GET", "/v1/followups", "good.jwt.token") == 401
    assert status("POST", "/v1/followups/x/approve", "good.jwt.token") == 401


def test_forged_identity_token_is_rejected():
    pytest.importorskip("google.oauth2.id_token", exc_type=ImportError)
    from agent_service.google_auth import is_service_account

    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")

    # An unsigned token that claims to be the scheduler.
    token = f"{part({'alg': 'none'})}.{part({'email': 'b', 'email_verified': True})}."
    assert not is_service_account(token, audience="a", email="b")


def test_followups_are_off_by_default(world):
    c = TestClient(create_app(world.agent, world.sender, world.settings))
    assert (
        c.post("/v1/followups/sweep", headers={"Authorization": "Bearer test-key"}).status_code
        == 404
    )
