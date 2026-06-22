"""File ops security boundary tests (HTTP contract half).

Pins the hidden-entry, opencode.json-hiding, and cross-user rules across the
build session file-ops endpoints. These checks are resolved before (or
independently of) any real filesystem access, so they run in the standard
integration matrix against the in-process app with a stubbed sandbox manager
(see ``conftest.py``). The path-traversal / metachar / null-byte validation
and the real upload-stats assertions need the real sandbox manager and stay in
the compose lane.
"""

from __future__ import annotations

from uuid import UUID

from onyx.server.features.build.sandbox.models import FilesystemEntry
from tests.common.craft.stubs import StubSandboxManager
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.test_models import DATestUser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_session_id(user: DATestUser) -> UUID:
    session = BuildSessionManager.create(user)
    return UUID(session["id"])


def _files_url(session_id: UUID) -> str:
    return f"{API_SERVER_URL}/build/sessions/{session_id}/files"


def _artifact_url(session_id: UUID, path: str) -> str:
    return f"{API_SERVER_URL}/build/sessions/{session_id}/artifacts/{path}"


# ---------------------------------------------------------------------------
# download_artifact — opencode.json hiding
# ---------------------------------------------------------------------------


def test_download_artifact_hides_opencode_json(
    shared_session: tuple[DATestUser, UUID],
) -> None:
    """Direct download of ``opencode.json`` returns 404 even if the file exists."""
    owner, session_id = shared_session
    response = client.get(
        _artifact_url(session_id, "opencode.json"),
        headers=owner.headers,
        cookies=owner.cookies,
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# list_directory — hidden-entry filtering
# ---------------------------------------------------------------------------


def test_list_directory_filters_hidden_entries(
    shared_session: tuple[DATestUser, UUID],
    _stub_sandbox_manager: StubSandboxManager,
) -> None:
    """``opencode.json``, ``.env`` and other HIDDEN_PATTERNS entries are never
    surfaced by the list endpoint.

    The hidden filter lives in ``SessionManager.list_directory`` (it drops
    HIDDEN_PATTERNS names and any dotfile from the raw sandbox listing). We
    drive the raw listing directly via the stub so the filter is actually
    exercised: seed a mix of hidden and visible entries, then assert only the
    visible ones survive.
    """
    owner, session_id = shared_session

    def _entry(name: str, is_directory: bool = False) -> FilesystemEntry:
        return FilesystemEntry(
            name=name,
            path=name,
            is_directory=is_directory,
            size=None if is_directory else 1,
        )

    hidden = {".venv", ".git", "node_modules", ".DS_Store", "opencode.json", ".env"}
    visible = {"alpha.txt", "beta.txt", "src"}
    _stub_sandbox_manager.list_directory_returns = [
        _entry(".venv", is_directory=True),
        _entry(".git", is_directory=True),
        _entry("node_modules", is_directory=True),
        _entry(".DS_Store"),
        _entry("opencode.json"),
        _entry(".env"),
        _entry("alpha.txt"),
        _entry("beta.txt"),
        _entry("src", is_directory=True),
    ]

    listing = BuildSessionManager.list_files(owner, session_id)
    entries = listing.get("entries", [])
    names = {entry["name"] for entry in entries}

    assert names.isdisjoint(hidden), (
        f"Listing returned hidden entries: {names & hidden}"
    )
    # The filter must keep the non-hidden entries (proves it isn't just
    # returning an empty list).
    assert names == visible


# ---------------------------------------------------------------------------
# Cross-user isolation
# ---------------------------------------------------------------------------


def test_cross_user_file_access_returns_404(
    admin_user: DATestUser, basic_user: DATestUser
) -> None:
    """User A asking for User B's session via any file-op endpoint sees 404."""
    foreign_session_id = _create_session_id(basic_user)

    response = client.get(
        _files_url(foreign_session_id),
        headers=admin_user.headers,
        cookies=admin_user.cookies,
    )
    assert response.status_code == 404
