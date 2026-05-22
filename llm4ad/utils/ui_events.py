import requests
import queue

_ui_queue = queue.Queue()

def emit_event(event_type: str, data: dict):
    """Push an event to the UI via local webhook (cross-process safe)."""
    try:
        requests.post(
            "http://127.0.0.1:8081/ui_event", 
            json={"type": event_type, "data": data},
            timeout=0.2
        )
    except Exception:
        pass  # Fail silently if UI server is not running

def get_event():
    # Deprecated for external use, now managed by FastAPI endpoint
    try:
        return _ui_queue.get(timeout=0.1)
    except queue.Empty:
        return None
