"""Interactive Craft turn API tests (real-sandbox half).

Exercises the background-turn flow end-to-end against a real Onyx deployment
with a real sandbox: ``POST /send-message`` starts work, persists the user
message, and is idempotent on ``client_request_id``. Also pins the pure
HTTP-contract boundaries: concurrent-turn rejection (409), cross-user 404, and
attach-without-active-turn (409).
"""

from __future__ import annotations

import uuid
from uuid import UUID

from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.managers.user import UserManager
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


def test_send_message_rejects_concurrent_active_turn(
    admin_user: DATestUser,
) -> None:
    """A second send-message while a turn is active returns 409.

    ``send_message`` records the active-turn marker in Redis synchronously,
    inside the request handler, before returning turn metadata -- the
    background runner only clears it once the turn finishes. So immediately
    after the first ``start_turn`` returns, the marker is present and a second
    send-message (with a *different* ``client_request_id``, so it isn't deduped
    as the same request) sees the active turn and is rejected with 409. The
    runner does real sandbox I/O before it could clear the marker, so the
    second request reliably lands while the first turn is still active.
    """
    body = BuildSessionManager.create(admin_user)
    session_id = uuid.UUID(body["id"])

    BuildSessionManager.start_turn(
        admin_user,
        session_id,
        "hello",
        client_request_id=f"req-{uuid.uuid4()}",
    )

    response = client.post(
        f"{API_SERVER_URL}/build/sessions/{session_id}/send-message",
        json={
            "content": "again",
            "client_request_id": f"req-{uuid.uuid4()}",
        },
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "This session is busy with a previous turn."


def test_send_message_404_for_other_users_session(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    _owner, session_id = shared_session
    other_user = UserManager.create(name=f"otheruser-{uuid.uuid4().hex[:8]}")

    response = client.post(
        f"{API_SERVER_URL}/build/sessions/{session_id}/send-message",
        json={"content": "hello"},
        headers=other_user.headers,
        cookies=other_user.cookies,
    )

    assert response.status_code == 404


def test_turn_events_requires_active_turn(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    owner, session_id = shared_session

    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}/turns/{uuid.uuid4()}/events",
        headers=owner.headers,
        cookies=owner.cookies,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Interactive turn is not running"
