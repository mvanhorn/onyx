"""Self-contained fixtures for the Craft HTTP-contract lane, folded into the
external-dependency-unit (EDU) suite.

This directory used to live at ``tests/integration/tests/craft_api`` and lean on
the global integration ``conftest.py`` (which builds the in-process
``TestClient(app)`` and the ``admin_user`` / ``basic_user`` / ``llm_provider``
fixtures). The EDU lane has Postgres + Redis + OpenSearch + MinIO but a
different conftest tree and no api_server container, so this conftest rebuilds
everything those tests need:

* an in-process ``TestClient(onyx app)`` registered via
  ``http_client.set_test_client`` (so the tests' ``from ... http_client import
  client`` keeps working),
* a configured ``StubSandboxManager`` installed as the process-wide sandbox
  manager (no real pod is ever provisioned),
* the ``admin_user`` / ``basic_user`` / ``llm_provider`` / ``shared_session``
  fixtures the moved tests consume.

The first user registered against a freshly-migrated DB becomes the admin, so
``UserManager.create`` is sufficient — we never call ``reset_all`` (which would
wipe a developer's DB).
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime
from datetime import timezone
from unittest.mock import patch
from uuid import UUID
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

# Import onyx.main before the versioned dispatcher resolves get_application (see
# the integration conftest for the recursion this avoids).
import onyx.main  # noqa: F401
from onyx.auth.schemas import UserRole
from onyx.db.engine.sql_engine import get_session_with_current_tenant
from onyx.db.engine.sql_engine import SqlEngine
from onyx.db.enums import SandboxStatus
from onyx.db.models import User
from onyx.server.features.build.sandbox import factory
from onyx.server.features.build.sandbox.models import SandboxInfo
from onyx.utils.variable_functionality import fetch_versioned_implementation
from shared_configs.configs import POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE
from shared_configs.contextvars import CURRENT_TENANT_ID_CONTEXTVAR
from tests.common.craft.stubs import StubSandboxManager
from tests.integration.common_utils import http_client
from tests.integration.common_utils.constants import ADMIN_USER_NAME
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.managers.llm_provider import LLMProviderManager
from tests.integration.common_utils.managers.user import UserManager
from tests.integration.common_utils.test_models import DATestLLMProvider
from tests.integration.common_utils.test_models import DATestUser

BASIC_USER_NAME = "basic_user"

# An intentionally unreachable internal URL. The webapp proxy resolves this via
# ``get_webapp_url`` and then tries to connect; the connection fails fast and
# the proxy renders its offline page — exactly the path the webapp tests pin.
_UNREACHABLE_WEBAPP_URL = "http://127.0.0.1:1/unreachable"


# ---------------------------------------------------------------------------
# In-process app + TestClient
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _initialize_db() -> None:
    # The EDU CI lane runs `alembic upgrade head` before pytest, so the schema
    # exists; we just need the engine initialised before the app lifespan runs.
    SqlEngine.init_engine(pool_size=10, max_overflow=5)


@pytest.fixture(scope="session", autouse=True)
def _test_client(
    _initialize_db: None,  # noqa: ARG001
) -> Generator[TestClient, None, None]:
    """In-process api_server, registered on the shared http_client proxy.

    Uses the versioned dispatcher so EE builds get
    ``ee.onyx.main.get_application`` (registers the tenant-id middleware). Runs
    inside the ``TestClient`` context manager so the real lifespan
    (``setup_onyx`` / file store init) executes. ``setup_prometheus_metrics`` is
    patched out to avoid duplicated-timeseries errors on repeat construction.
    """
    get_application = fetch_versioned_implementation(
        module="onyx.main", attribute="get_application"
    )
    with patch("onyx.main.setup_prometheus_metrics"):
        app = get_application()
    with TestClient(app) as test_client:
        http_client.set_test_client(test_client)
        try:
            yield test_client
        finally:
            http_client.set_test_client(None)


# ---------------------------------------------------------------------------
# Stub sandbox manager
# ---------------------------------------------------------------------------


def _make_configured_stub() -> StubSandboxManager:
    """Build a ``StubSandboxManager`` covering every method the Craft build and
    session endpoints invoke in this lane.

    Provisioning is instant and in-memory, so tests create per-test sessions
    cheaply rather than sharing one.
    """
    stub = StubSandboxManager()

    # Provisioning + lifecycle.
    stub.provision_returns = SandboxInfo(
        sandbox_id=uuid4(),
        directory_path="/workspace",
        status=SandboxStatus.RUNNING,
        last_heartbeat=datetime.now(tz=timezone.utc),
    )
    stub.health_check_returns = True
    stub.session_workspace_exists_returns = True
    stub.setup_session_workspace_silent = True
    stub.cleanup_session_workspace_silent = True
    stub.terminate_silent = True
    stub.restore_snapshot_silent = True

    # Skills + user-library cold-start hydration both flow through
    # ``push_to_sandbox`` -> ``write_files_to_sandbox`` on session create.
    stub.write_files_to_sandbox_silent = True
    stub.write_sandbox_file_silent = True

    # Filesystem reads (list/download/upload/stats).
    stub.list_directory_returns = []
    stub.read_file_returns = b""
    stub.upload_file_returns = "attachments/file"
    stub.get_upload_stats_returns = (0, 0)

    # ``ensure_opencode_session`` is already defaulted on the stub; leave it.

    # Webapp proxy: resolvable but unreachable so the proxy serves its offline page.
    stub.get_webapp_url_returns = _UNREACHABLE_WEBAPP_URL

    return stub


@pytest.fixture(autouse=True)
def _stub_sandbox_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[StubSandboxManager, None, None]:
    """Install a configured stub as the process-wide sandbox manager.

    Setting ``factory._sandbox_manager_instance`` is sufficient because every
    caller goes through ``factory.get_sandbox_manager()`` (which returns the
    cached instance). Patching ``factory.get_sandbox_manager`` too is
    belt-and-suspenders for any direct reference.
    """
    stub = _make_configured_stub()
    monkeypatch.setattr(factory, "_sandbox_manager_instance", stub)
    monkeypatch.setattr(factory, "get_sandbox_manager", lambda: stub)
    yield stub


# ---------------------------------------------------------------------------
# Users + LLM provider (ported from the integration conftest, sans reset_all)
# ---------------------------------------------------------------------------


def _best_effort_delete_user(user_id: str) -> None:
    """Delete a user row on a fresh tenant session, swallowing errors.

    Deleting the user cascades its build sessions/sandboxes. For fixture
    teardown only: a failed delete must not fail the test (at worst the row
    leaks into a local dev DB).
    """
    try:
        token = CURRENT_TENANT_ID_CONTEXTVAR.set(POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE)
        try:
            with get_session_with_current_tenant() as session:
                session.execute(text("SET lock_timeout = '10s'"))
                row = session.get(User, UUID(user_id))
                if row is not None:
                    session.delete(row)
                session.commit()
        finally:
            CURRENT_TENANT_ID_CONTEXTVAR.reset(token)
    except Exception:
        pass


@pytest.fixture(scope="session")
def admin_user() -> DATestUser:
    """The first user registered against the freshly-migrated DB lands as admin.

    Session-scoped: ``UserManager.create`` does ``/auth/register`` +
    ``raise_for_status`` with no create-or-login fallback, and the EDU lane has
    no ``reset_all``, so registering the deterministic ``admin_user`` email more
    than once would 400. Created once and reused across the whole session.

    Unlike the integration fixture we never fall back to ``reset_all`` — the EDU
    lane runs against a freshly-migrated empty DB, so the first registration is
    always the admin.
    """
    user = UserManager.create(name=ADMIN_USER_NAME)
    if not UserManager.is_role(user, UserRole.ADMIN):
        raise RuntimeError(
            f"Created user {ADMIN_USER_NAME} does not have ADMIN role; the EDU "
            "DB was expected to be empty at session start."
        )
    return user


@pytest.fixture(scope="session")
def basic_user(
    # Ensure the admin exists first so this new user lands as BASIC.
    admin_user: DATestUser,  # noqa: ARG001
) -> DATestUser:
    """Session-scoped for the same idempotency reason as ``admin_user`` — the
    deterministic ``basic_user`` email can only be registered once per session.
    """
    user = UserManager.create(name=BASIC_USER_NAME)
    if user.role != UserRole.BASIC:
        raise RuntimeError(f"Created user {BASIC_USER_NAME} does not have BASIC role")
    return user


@pytest.fixture(scope="session")
def llm_provider(admin_user: DATestUser) -> DATestLLMProvider:
    """Session-scoped: depends on the session-scoped ``admin_user`` and only
    needs to provision a default provider once."""
    return LLMProviderManager.create(user_performing_action=admin_user)


@pytest.fixture
def shared_session(
    llm_provider: object,  # noqa: ARG001 — ensures a default LLM provider (and admin) exist
) -> Generator[tuple[DATestUser, UUID], None, None]:
    """A single created session owned by a dedicated user, for read-only /
    validation / ownership / offline-proxy checks.

    Provisioning is instant under the stub, so this is created fresh per test.
    Owned by a per-test user (a randomized email, so registration is unique each
    time) isolated from ``admin_user`` / ``basic_user`` so a sibling
    create/delete can't disturb it. ``llm_provider`` transitively guarantees an
    admin exists, so the created user lands as a non-admin basic account.

    Function-scoped while depending on the now session-scoped ``llm_provider``
    is allowed by pytest (narrower may depend on wider). The owner is
    best-effort-deleted on teardown (cascading its session) so per-test users
    don't accumulate.
    """
    owner = UserManager.create(name=f"craft-api-shared-{uuid4().hex[:8]}")
    body = BuildSessionManager.create(owner)
    yield owner, UUID(body["id"])
    _best_effort_delete_user(owner.id)
