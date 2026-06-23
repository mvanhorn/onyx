"""Webapp proxy tests (security + UX)."""

from __future__ import annotations

from uuid import UUID

import httpx

from onyx.db.enums import SharingScope
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.test_models import DATestUser


def _webapp_url(session_id: UUID, path: str = "") -> str:
    base = f"{API_SERVER_URL}/build/sessions/{session_id}/webapp"
    return f"{base}/{path.lstrip('/')}" if path else base


def _set_scope(user: DATestUser, session_id: UUID, scope: SharingScope) -> None:
    BuildSessionManager.set_sharing(user, session_id, scope)


def _unauth_get(
    session_id: UUID,
    path: str = "",
    follow_redirects: bool = False,
) -> httpx.Response:
    return client.get(
        _webapp_url(session_id, path),
        follow_redirects=follow_redirects,
    )


def _auth_get(
    user: DATestUser,
    session_id: UUID,
    path: str = "",
    follow_redirects: bool = False,
) -> httpx.Response:
    return client.get(
        _webapp_url(session_id, path),
        headers=user.headers,
        cookies=user.cookies,
        follow_redirects=follow_redirects,
    )


def test_proxy_requires_auth_when_private(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Auth-required surfaces as either 401 or a 302 to /auth/login."""
    owner, session_id = shared_session
    _set_scope(owner, session_id, SharingScope.PRIVATE)

    response = _unauth_get(session_id, follow_redirects=False)

    if response.status_code == 302:
        assert "/auth/login" in response.headers.get("location", "")
    else:
        assert response.status_code == 401


def test_proxy_allows_org_user_when_public_org(
    shared_session: tuple[DATestUser, UUID],
    basic_user: DATestUser,
) -> None:
    """Different user in same tenant + ``public_org`` -> access check passes."""
    owner, session_id = shared_session
    _set_scope(owner, session_id, SharingScope.PUBLIC_ORG)

    response = client.get(
        _webapp_url(session_id),
        headers=basic_user.headers,
        cookies=basic_user.cookies,
        follow_redirects=False,
    )

    assert response.status_code != 401
    location = response.headers.get("location", "")
    assert "/auth/login" not in location


def test_proxy_blocks_other_tenant_when_public_org(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Anonymous request on ``public_org`` (forged cookie) -> blocked."""
    owner, session_id = shared_session
    _set_scope(owner, session_id, SharingScope.PUBLIC_ORG)

    response = client.get(
        _webapp_url(session_id),
        cookies={"fastapiusersauth": "not-a-real-token"},
        follow_redirects=False,
    )

    if response.status_code == 302:
        assert "/auth/login" in response.headers.get("location", "")
    else:
        assert response.status_code == 401


def test_proxy_strips_set_cookie_header(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """``set-cookie`` is never forwarded from upstream."""
    owner, session_id = shared_session

    response = _auth_get(owner, session_id, follow_redirects=False)

    assert "set-cookie" not in {k.lower() for k in response.headers}


def test_proxy_unreachable_upstream_renders_branded_offline_page(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Unreachable upstream -> branded Craft offline HTML (5xx)."""
    owner, session_id = shared_session

    response = _auth_get(owner, session_id, follow_redirects=False)

    assert response.status_code in (502, 503, 504)
    assert "text/html" in response.headers.get("content-type", "").lower()
    body = response.text
    assert "Craft" in body
    assert "crafting_table" in body


def test_webapp_download_route_not_shadowed_by_catchall(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """``/webapp-download`` resolves to the zip endpoint, not the catch-all proxy."""
    owner, session_id = shared_session

    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}/webapp-download",
        headers=owner.headers,
        cookies=owner.cookies,
        follow_redirects=False,
    )

    content_type = response.headers.get("content-type", "").lower()
    assert "text/html" not in content_type, (
        "webapp-download was shadowed by the catch-all proxy route"
    )
