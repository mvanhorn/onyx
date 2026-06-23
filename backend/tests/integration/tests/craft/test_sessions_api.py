"""Session lifecycle tests against a real provisioned sandbox."""

from __future__ import annotations

import threading
import uuid
from typing import Any
from uuid import UUID

import httpx

from onyx.db.enums import SharingScope
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.managers.settings import SettingsManager
from tests.integration.common_utils.managers.user import UserManager
from tests.integration.common_utils.test_models import DATestLLMProvider
from tests.integration.common_utils.test_models import DATestSettings
from tests.integration.common_utils.test_models import DATestUser


def _create_session(user: DATestUser) -> dict[str, Any]:
    return BuildSessionManager.create(user)


def _send_one_message(user: DATestUser, session_id: uuid.UUID) -> None:
    # Commits the USER row before returning; the compose LLM key is fake, so
    # callers must not depend on an assistant reply.
    BuildSessionManager.start_turn(
        user,
        session_id,
        "hello",
        client_request_id=f"session-list-{uuid.uuid4()}",
    )


def test_create_session_returns_200_with_session_and_sandbox_shape(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001 — ensures a default LLM exists
) -> None:
    response = client.post(
        f"{API_SERVER_URL}/build/sessions",
        json={"headless": False},
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == admin_user.id
    assert body["sandbox"] is not None
    assert body["session_loaded_in_sandbox"] is True


def test_set_sharing_scope_changes_webapp_visibility(
    shared_session: tuple[DATestUser, UUID],
    basic_user: DATestUser,
) -> None:
    owner, session_uuid = shared_session
    session_id = str(session_uuid)
    webapp_url = f"{API_SERVER_URL}/build/sessions/{session_id}/webapp"

    # Private (default): an authenticated non-owner gets 404 (existence-hiding).
    private_response = client.get(
        webapp_url,
        headers=basic_user.headers,
        cookies=basic_user.cookies,
        follow_redirects=False,
    )
    assert private_response.status_code == 404

    BuildSessionManager.set_sharing(owner, session_uuid, SharingScope.PUBLIC_ORG)

    # public_org: the non-owner now reaches the proxy; with no upstream dev
    # server the proxy returns the branded offline HTML (5xx).
    public_response = client.get(
        webapp_url,
        headers=basic_user.headers,
        cookies=basic_user.cookies,
        follow_redirects=False,
    )
    assert public_response.status_code in (200, 502, 503, 504)
    assert "text/html" in public_response.headers.get("content-type", "").lower()


def test_restore_session_returns_409_when_lock_held(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    # Two concurrent restores race on a non-blocking Redis lock; we can't pin
    # which loses, so assert at least one 409.
    body = _create_session(admin_user)
    session_id = body["id"]

    results: list[int] = []

    def _restore() -> None:
        try:
            r = client.post(
                f"{API_SERVER_URL}/build/sessions/{session_id}/restore",
                headers=admin_user.headers,
                cookies=admin_user.cookies,
            )
            results.append(r.status_code)
        except httpx.RequestError:
            results.append(-1)

    threads = [threading.Thread(target=_restore) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r != -1 for r in results), (
        f"Thread(s) failed with transport error: {results}"
    )
    assert 409 in results, (
        f"Expected at least one 409 from concurrent restore, got {results}"
    )


def test_create_session_requires_auth() -> None:
    response = client.post(
        f"{API_SERVER_URL}/build/sessions",
        json={},
        headers={"Content-Type": "application/json"},
    )
    # Unauthenticated callers surface as 403 (BasicAuthenticationError), not 401.
    assert response.status_code in (401, 403)


def test_get_session_404_for_other_users_session(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    _owner, session_id = shared_session

    other_user = UserManager.create(name=f"other-{uuid.uuid4().hex[:8]}")
    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}",
        headers=other_user.headers,
        cookies=other_user.cookies,
    )
    assert response.status_code == 404


def test_list_sessions_only_returns_callers_interactive_sessions(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    mine = _create_session(admin_user)
    _send_one_message(admin_user, uuid.UUID(mine["id"]))

    other_user = UserManager.create(name=f"other-{uuid.uuid4().hex[:8]}")
    theirs = _create_session(other_user)
    _send_one_message(other_user, uuid.UUID(theirs["id"]))

    sessions = BuildSessionManager.list_sessions(admin_user)
    ids = {s["id"] for s in sessions}
    assert mine["id"] in ids
    assert theirs["id"] not in ids


def test_delete_session_returns_204_and_actually_deletes(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    body = _create_session(admin_user)
    session_id = body["id"]

    response = client.delete(
        f"{API_SERVER_URL}/build/sessions/{session_id}",
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 204

    follow_up = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}",
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert follow_up.status_code == 404


def test_pre_provisioned_check_returns_valid_for_empty_session(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    body = _create_session(admin_user)
    session_id = body["id"]

    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}/pre-provisioned-check",
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["valid"] is True
    assert payload["session_id"] == session_id


def test_pre_provisioned_check_returns_invalid_after_first_message(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    body = _create_session(admin_user)
    session_id = body["id"]

    _send_one_message(admin_user, uuid.UUID(session_id))

    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}/pre-provisioned-check",
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["valid"] is False
    assert payload["session_id"] is None


def test_rename_session_with_null_name_no_message_uses_id_fallback(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    # No first user message -> deterministic id fallback, no LLM call.
    body = _create_session(admin_user)
    session_id = body["id"]

    response = client.put(
        f"{API_SERVER_URL}/build/sessions/{session_id}/name",
        json={"name": None},
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == f"Build Session {session_id[:8]}"


def test_rename_session_with_null_name_falls_back_when_llm_call_fails(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001
) -> None:
    # Fake compose LLM key -> generate_session_name's llm.invoke raises -> name
    # falls back to the first user message (truncated to 40 chars).
    body = _create_session(admin_user)
    session_id = body["id"]

    prompt = "hello"
    BuildSessionManager.start_turn(
        admin_user,
        uuid.UUID(session_id),
        prompt,
        client_request_id=f"rename-{uuid.uuid4()}",
    )

    response = client.put(
        f"{API_SERVER_URL}/build/sessions/{session_id}/name",
        json={"name": None},
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] != f"Build Session {session_id[:8]}"
    assert payload["name"] == prompt


def test_limited_role_check_uses_account_type_not_permission_flags(
    admin_user: DATestUser,  # noqa: ARG001 — needed so admin exists for SettingsManager
) -> None:
    # An anonymous (limited account_type) user must be 401/403'd from Craft even
    # with anonymous browsing on, so the request reaches the is_limited_user gate.
    SettingsManager.update_settings(
        DATestSettings(anonymous_user_enabled=True),
        user_performing_action=admin_user,
    )

    anon_user = UserManager.get_anonymous_user()

    response = client.post(
        f"{API_SERVER_URL}/build/sessions",
        json={},
        headers=anon_user.headers,
        cookies=anon_user.cookies,
    )
    assert response.status_code in (401, 403)

    SettingsManager.update_settings(
        DATestSettings(anonymous_user_enabled=False),
        user_performing_action=admin_user,
    )
