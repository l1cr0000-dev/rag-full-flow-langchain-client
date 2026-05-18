from __future__ import annotations

import uuid
from threading import Lock

from app.core.models import ChatTurn, Citation


class ConversationStore:
    def __init__(self):
        self._sessions: dict[str, list[ChatTurn]] = {}
        self._lock = Lock()

    def ensure_session(self, session_id: str | None = None) -> str:
        with self._lock:
            if session_id and session_id in self._sessions:
                return session_id
            new_id = session_id or str(uuid.uuid4())
            self._sessions.setdefault(new_id, [])
            return new_id

    def history(self, session_id: str, turns: int) -> list[ChatTurn]:
        with self._lock:
            return list(self._sessions.get(session_id, []))[-turns * 2 :]

    def append_user(self, session_id: str, content: str) -> None:
        self._append(session_id, ChatTurn(role="user", content=content))

    def append_assistant(self, session_id: str, content: str, citations: list[Citation]) -> None:
        self._append(session_id, ChatTurn(role="assistant", content=content, citations=citations))

    def _append(self, session_id: str, turn: ChatTurn) -> None:
        with self._lock:
            self._sessions.setdefault(session_id, []).append(turn)

