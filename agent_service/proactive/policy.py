"""When to act. Plain rules on purpose: "has it been 10 minutes?" is not a question for a model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Literal

from ..text import Language

Action = Literal["remind", "draft"]

# WhatsApp allows free-form messages for 24 hours after the customer last wrote. Counting
# from the start of the wait is stricter than that, so we are never over the line.
MESSAGE_WINDOW = timedelta(hours=24)

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY_NAMES: dict[str, tuple[str, ...]] = {
    "hebrew": ("יום שני", "יום שלישי", "יום רביעי", "יום חמישי", "יום שישי", "שבת", "יום ראשון"),
    "arabic": ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"),
    "english": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
}
_AT = {"hebrew": "{day} ב-{time}", "arabic": "{day} الساعة {time}", "english": "{day} at {time}"}


class OpeningHours:
    """Weekly hours, e.g. {"sun": ["08:00", "19:00"]}. A missing day is a closed day.

    All times passed in must already be in the business timezone.
    """

    def __init__(self, hours: dict[str, list[str]]) -> None:
        self._hours = {
            day: (time.fromisoformat(start), time.fromisoformat(end))
            for day, (start, end) in hours.items()
        }
        if not self._hours:
            raise ValueError("opening_hours is empty: the business would never open")

    def is_open(self, now: datetime) -> bool:
        day = self._hours.get(_DAYS[now.weekday()])
        return day is not None and day[0] <= now.time() < day[1]

    def next_change(self, now: datetime) -> datetime:
        """The next opening or closing after `now`."""
        for offset in range(8):
            date = now.date() + timedelta(days=offset)
            for t in self._hours.get(_DAYS[date.weekday()], ()):
                at = datetime.combine(date, t, tzinfo=now.tzinfo)
                if at > now:
                    return at
        raise AssertionError("unreachable: at least one day has hours")


def describe_time(at: datetime, language: Language) -> str:
    """Names the weekday, never "tomorrow": a draft may be approved after midnight."""
    day = _DAY_NAMES[language][at.weekday()]
    return _AT[language].format(day=day, time=at.strftime("%H:%M"))


@dataclass
class Rules:
    agent_after: timedelta
    customer_after: timedelta

    def due(
        self, waited: timedelta, *, is_open: bool, reminded: bool, messaged: bool
    ) -> list[Action]:
        """What to do now for one waiting customer. An empty list means keep waiting."""
        actions: list[Action] = []
        # Out of hours there is nobody to remind. The reminder goes out at opening time.
        if is_open and not reminded and waited >= self.agent_after:
            actions.append("remind")
        if not messaged and waited >= self.customer_after:
            actions.append("draft")
        return actions
