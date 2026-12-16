"""Proactive follow-ups: notice customers waiting for a person, and act without being asked.

policy.py   when to act: plain rules, no model
graph.py    the message to the customer: draft, check, wait for approval, send (LangGraph)
service.py  the sweep that runs on a schedule, and the approve / reject decisions
"""
