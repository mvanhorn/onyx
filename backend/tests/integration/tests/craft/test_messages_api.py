"""Interactive Craft turn API tests (real-sandbox half).

Exercises the background-turn happy path end-to-end against a real Onyx
deployment with a real sandbox: ``POST /send-message`` starts work, persists
the user message, and is idempotent on ``client_request_id``. The pure
HTTP-contract assertions (concurrent-turn rejection, cross-user 404,
attach-without-active-turn) live in ``tests/external_dependency_unit/craft/api``.
"""

from __future__ import annotations

import uuid

from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.test_models import DATestUser


def test_send_message_starts_background_turn_and_is_idempotent(
    admin_user: DATestUser,
) -> None:
    body = BuildSessionManager.create(admin_user)
    session_id = uuid.UUID(body["id"])
    request_id = f"req-{uuid.uuid4()}"

    first = BuildSessionManager.start_turn(
        admin_user,
        session_id,
        "hello",
        client_request_id=request_id,
    )
    same = BuildSessionManager.start_turn(
        admin_user,
        session_id,
        "hello",
        client_request_id=request_id,
    )

    assert first["turn_id"] == same["turn_id"]
    assert first["session_id"] == str(session_id)
    assert first["status"] in {"QUEUED", "RUNNING"}
    assert first["turn_index"] == 0

    active_turn = BuildSessionManager.get_active_turn(admin_user, session_id)
    if active_turn is not None:
        assert active_turn["turn_id"] == first["turn_id"]

    messages = BuildSessionManager.list_messages(admin_user, session_id)
    user_messages = [msg for msg in messages if msg["type"] == "user"]
    assert len(user_messages) == 1
    assert user_messages[0]["turn_index"] == 0
