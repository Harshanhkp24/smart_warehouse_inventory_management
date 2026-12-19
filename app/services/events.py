"""Movement-event use cases, independent of HTTP and Streamlit."""

from app import database


def record_candidates(events):
    return database.insert_events(events)


def list_candidates(status=None):
    events = database.list_events()
    return [event for event in events if status is None or event.get("review_status") == status]


def review_candidate(event_id, status, note=""):
    return database.update_event_review(event_id, status, note)
