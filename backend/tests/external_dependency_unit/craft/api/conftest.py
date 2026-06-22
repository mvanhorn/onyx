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

import os

# Mirror the integration conftest: enable mock_llm_response paths and any other
# behaviour gated on integration mode. Must be set before any onyx.* import that
# reads it at module load.
os.environ.setdefault("INTEGRATION_TESTS_MODE", "true")

from collections.abc import Generator  # noqa: E402
from datetime import datetime  # noqa: E402
from datetime import timezone  # noqa: E402
from unittest.mock import patch  # noqa: E402
from uuid import UUID  # noqa: E402
from uuid import uuid4  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

# Import onyx.main before the versioned dispatcher resolves get_application (see
# the integration conftest for the recursion this avoids).
import onyx.main  # noqa: E402, F401
from onyx.auth.schemas import UserRole  # noqa: E402
from onyx.db.engine.sql_engine import SqlEngine  # noqa: E402
from onyx.db.enums import SandboxStatus  # noqa: E402
from onyx.server.features.build.sandbox import factory  # noqa: E402
from onyx.server.features.build.sandbox.models import SandboxInfo  # noqa: E402
from onyx.utils.variable_functionality import (  # noqa: E402
    fetch_versioned_implementation,
)
from tests.common.craft.stubs import StubSandboxManager  # noqa: E402
from tests.integration.common_utils import http_client  # noqa: E402
from tests.integration.common_utils.constants import ADMIN_USER_NAME  # noqa: E402
from tests.integration.common_utils.managers.build_session import (  # noqa: E402
    BuildSessionManager,
)
from tests.integration.common_utils.managers.llm_provider import (  # noqa: E402
    LLMProviderManager,
)
from tests.integration.common_utils.managers.user import UserManager  # noqa: E402
from tests.integration.common_utils.test_models import DATestLLMProvider  # noqa: E402
from tests.integration.common_utils.test_models import DATestUser  # noqa: E402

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


@pytest.fixture
def admin_user() -> DATestUser:
    """The first user registered against the freshly-migrated DB lands as admin.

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


@pytest.fixture
def basic_user(
    # Ensure the admin exists first so this new user lands as BASIC.
    admin_user: DATestUser,  # noqa: ARG001
) -> DATestUser:
    user = UserManager.create(name=BASIC_USER_NAME)
    if user.role != UserRole.BASIC:
        raise RuntimeError(f"Created user {BASIC_USER_NAME} does not have BASIC role")
    return user


@pytest.fixture
def llm_provider(admin_user: DATestUser) -> DATestLLMProvider:
    return LLMProviderManager.create(user_performing_action=admin_user)


@pytest.fixture
def shared_session(
    llm_provider: object,  # noqa: ARG001 — ensures a default LLM provider (and admin) exist
) -> tuple[DATestUser, UUID]:
    """A single created session owned by a dedicated user, for read-only /
    validation / ownership / offline-proxy checks.

    Provisioning is instant under the stub, so this is created fresh per test.
    Owned by a per-test user isolated from ``admin_user`` / ``basic_user`` so a
    sibling create/delete can't disturb it. ``llm_provider`` transitively
    guarantees an admin exists, so the created user lands as a non-admin basic
    account.
    """
    owner = UserManager.create(name=f"craft-api-shared-{uuid4().hex[:8]}")
    body = BuildSessionManager.create(owner)
    return owner, UUID(body["id"])
