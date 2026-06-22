"""Session lifecycle tests (real-sandbox half).

These tests exercise the FE-visible session HTTP API at ``/build/sessions``
against a real Onyx deployment (Postgres + Redis + a real sandbox backend),
using the :class:`BuildSessionManager` HTTP wrapper. They are kept in the
compose lane because they assert behavior that needs a real provisioned
sandbox (the actual sandbox shape in the create response, the live webapp
proxy, and the per-sandbox restore lock). The HTTP-contract assertions that
don't need a real sandbox live in ``tests/external_dependency_unit/craft/api``.
"""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

import httpx

from onyx.db.enums import SharingScope
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.test_models import DATestLLMProvider
from tests.integration.common_utils.test_models import DATestUser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_session(user: DATestUser) -> dict[str, Any]:
    """Create a session and return the parsed response body."""
    return BuildSessionManager.create(user)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_create_session_returns_200_with_session_and_sandbox_shape(
    admin_user: DATestUser,
    llm_provider: DATestLLMProvider,  # noqa: ARG001 — ensures a default LLM exists
) -> None:
    """POST creates a session owned by the caller with a loaded sandbox."""
    # FastAPI validates the full ``DetailedSessionResponse`` shape on the way
    # out, so we only pin the FE-load-bearing values the framework can't
    # guarantee: ownership, a non-null sandbox, and that the workspace was
    # actually loaded into it.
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
    """PATCH to public_org opens the webapp to other org members.

    With the default ``private`` scope, only the session owner can hit the
    webapp; another org user gets the auth-gate response (302/401/403/404).
    Flipping the scope to ``public_org`` via the PATCH endpoint must
    propagate to ``_check_webapp_access`` so the same other-user call now
    reaches the proxy. We don't pin a 200 from that call — the local
    sandbox has no Next.js dev server running and the proxy returns the
    offline page (status 5xx HTML), which still proves the auth gate is
    no longer applied.

    Shares the module session: it starts ``private`` (only this test flips
    scope) and the sibling ``get_session`` test is scope-independent.
    """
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

    # public_org: same other org user reaches the proxy; with no upstream
    # Next.js dev server, the proxy returns the branded offline HTML (5xx).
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
    """Two concurrent restores on the same sandbox: the second receives 409.

    The restore endpoint takes a non-blocking Redis lock keyed on
    ``sandbox_restore:{sandbox.id}``. We fire two restore POSTs in parallel
    threads and require at least one to come back 409. We can't reliably
    pin *which* request loses the race, so we assert the count instead.
    """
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
