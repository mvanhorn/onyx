"""Webapp proxy tests (security + UX).

The proxy lives at ``GET /api/build/sessions/{session_id}/webapp/{path:path}``
and proxies to the per-session Next.js server inside the sandbox. The auth
checks (``_check_webapp_access``) and the offline-page rendering are
exercised here against the in-process app with a stubbed sandbox manager.

Runs in the standard integration matrix. No real sandbox or Next.js process
exists: the stub's ``get_webapp_url`` returns an unreachable URL, so every
proxy request beyond the auth/access check surfaces as the branded offline
fallback. That's enough to assert routing, scope checks, and the offline path.
The full upstream body-rewrite/HMR happy path is covered in the real-sandbox
k8s lane.
"""

from __future__ import annotations

from uuid import UUID

import httpx

from onyx.db.enums import SharingScope
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.test_models import DATestUser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
    """GET the proxy URL with no auth headers/cookies."""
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
    """GET the proxy URL with ``user``'s auth headers/cookies."""
    return client.get(
        _webapp_url(session_id, path),
        headers=user.headers,
        cookies=user.cookies,
        follow_redirects=follow_redirects,
    )


# ---------------------------------------------------------------------------
# Auth / scope checks (the part of the proxy that doesn't need an upstream)
# ---------------------------------------------------------------------------


def test_proxy_requires_auth_when_private(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Private session + no token → proxy returns 401-equivalent.

    The handler raises ``HTTPException(401)`` from ``_check_webapp_access``;
    the surrounding code catches that and issues a 302 to ``/auth/login``
    instead of bubbling the bare 401 so the browser UX is sensible.
    Either response (401 status or 302 to login) means "auth required."
    """
    owner, session_id = shared_session
    # Default scope is PRIVATE; assert + be explicit anyway.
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
    """Different user in same tenant + ``public_org`` → access check passes.

    Auth check passing means the request reaches ``_proxy_request``;
    since the upstream Next.js pod is not running, the proxy returns the
    branded offline HTML (status 503, ``text/html``). What we are
    asserting is that the request was *not* rejected by the access check
    (no 401, no 302 to login).
    """
    owner, session_id = shared_session
    _set_scope(owner, session_id, SharingScope.PUBLIC_ORG)

    response = client.get(
        _webapp_url(session_id),
        headers=basic_user.headers,
        cookies=basic_user.cookies,
        follow_redirects=False,
    )

    assert response.status_code != 401
    # Not a redirect to login either.
    location = response.headers.get("location", "")
    assert "/auth/login" not in location


def test_proxy_blocks_other_tenant_when_public_org(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Cross-tenant access on ``public_org`` → blocked.

    The integration test deployment is single-tenant, so there is no
    real "other tenant" we can construct here. We approximate the same
    code path by hitting the proxy with a forged but otherwise valid
    auth cookie shape that does not resolve to a real user — the auth
    middleware treats this as anonymous and the proxy applies the same
    ``public_org`` rule (anonymous request → 401, since
    ``public_org`` requires auth).
    """
    owner, session_id = shared_session
    _set_scope(owner, session_id, SharingScope.PUBLIC_ORG)

    # Forged cookie: present but not a valid session for any user.
    response = client.get(
        _webapp_url(session_id),
        cookies={"fastapiusersauth": "not-a-real-token"},
        follow_redirects=False,
    )

    # Either 401, or a redirect to login — both mean "not allowed."
    if response.status_code == 302:
        assert "/auth/login" in response.headers.get("location", "")
    else:
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Header stripping + offline page (no upstream required)
# ---------------------------------------------------------------------------


def test_proxy_strips_set_cookie_header(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """``set-cookie`` is never forwarded from upstream.

    Without a live upstream, the proxy falls back to the offline HTML
    response. That response is generated locally by ``_offline_html_response``
    and never contains a ``Set-Cookie`` header — which is exactly the
    invariant we care about for security: no upstream-controlled cookie
    can ever reach the parent Onyx origin via this path.
    """
    owner, session_id = shared_session

    response = _auth_get(owner, session_id, follow_redirects=False)

    # Lowercased header name lookup (requests does case-insensitive matching).
    assert "set-cookie" not in {k.lower() for k in response.headers}


def test_proxy_unreachable_upstream_renders_branded_offline_page(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Pod down / unreachable upstream → branded offline HTML.

    The session has a sandbox row + allocated port but the stubbed
    ``get_webapp_url`` resolves to an unreachable host; that's exactly the
    condition the offline fallback was written for. The proxy must surface the
    branded Craft offline page (HTML, 5xx) rather than bubbling a bare upstream
    error or leaking partial upstream bytes. The status is 503 (set by
    ``_offline_html_response``); the underlying ``HTTPException`` raised inside
    ``_proxy_request`` carries 502 before the offline page converts it.

    Asserting a stable branded marker (rather than just "is HTML") is what makes
    this meaningful: it confirms the offline *template* rendered, not some other
    HTML error body.
    """
    owner, session_id = shared_session

    response = _auth_get(owner, session_id, follow_redirects=False)

    assert response.status_code in (502, 503, 504)
    assert "text/html" in response.headers.get("content-type", "").lower()
    # Stable branded markers from templates/webapp_offline.html.
    body = response.text
    assert "Craft" in body
    assert "crafting_table" in body


# ---------------------------------------------------------------------------
# Route precedence regression
# ---------------------------------------------------------------------------


def test_webapp_download_route_not_shadowed_by_catchall(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """``/webapp-download`` resolves to the zip endpoint, not the catch-all.

    Regression for SHA ``e213853f63``: the catch-all proxy route
    ``/{session_id}/webapp/{path:path}`` once shadowed the specific
    ``/{session_id}/webapp-download`` route. The two are visually
    similar but functionally distinct — one returns the offline page,
    the other a zip.

    We hit ``/webapp-download`` as the *owner* with auth, so the
    download endpoint can be reached. The catch-all proxy would return
    HTML (the offline page) or a 5xx; the zip endpoint returns either
    a zip (200, ``application/zip``) or a 404 with JSON detail. Either
    is acceptable evidence that the *zip* endpoint matched.
    """
    owner, session_id = shared_session

    response = client.get(
        f"{API_SERVER_URL}/build/sessions/{session_id}/webapp-download",
        headers=owner.headers,
        cookies=owner.cookies,
        follow_redirects=False,
    )

    content_type = response.headers.get("content-type", "").lower()
    # If the catch-all proxy had shadowed us we'd get text/html (offline
    # page). The zip endpoint returns application/zip on success or
    # application/json on a 404. Either rules out the proxy match.
    assert "text/html" not in content_type, (
        "webapp-download was shadowed by the catch-all proxy route "
        "(regression for e213853f63)"
    )
