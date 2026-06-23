"""Fixtures for craft integration tests."""

from __future__ import annotations

from collections.abc import Generator
from uuid import UUID

import httpx
import pytest

from onyx.server.features.build.sandbox.factory import get_sandbox_manager
from tests.integration.common_utils import http_client
from tests.integration.common_utils.constants import ADMIN_USER_NAME
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.managers.llm_provider import LLMProviderManager
from tests.integration.common_utils.managers.user import UserManager
from tests.integration.common_utils.test_models import DATestLLMProvider
from tests.integration.common_utils.test_models import DATestUser


@pytest.fixture(scope="session", autouse=True)
def _test_client() -> Generator[httpx.Client, None, None]:
    """httpx client targeting the real out-of-process api_server."""
    real_client = httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))
    http_client.set_test_client(real_client)
    try:
        yield real_client
    finally:
        real_client.close()
        http_client.set_test_client(None)


@pytest.fixture(scope="session", autouse=True)
def _install_playwright() -> None:
    """No-op override: craft API-boundary tests don't use playwright."""
    return None


@pytest.fixture(scope="session", autouse=True)
def _start_celery_workers() -> Generator[None, None, None]:
    """No-op override: the deployed ``background`` worker runs the celery tasks."""
    yield None


@pytest.fixture(scope="session", autouse=True)
def _module_reset_and_seed() -> None:
    """Skip the parent's reset_all() (out-of-process downgrade deadlocks against
    the api_server's pooled connections); seed an admin + LLM provider."""
    admin = UserManager.create(name=ADMIN_USER_NAME)
    LLMProviderManager.create(user_performing_action=admin, api_key="test-api-key")


@pytest.fixture
def llm_provider(admin_user: DATestUser) -> DATestLLMProvider:
    """Override the global fixture: seed a provider with a fake key (the compose
    lane has no OPENAI_API_KEY and craft tests make no live call)."""
    return LLMProviderManager.create(
        user_performing_action=admin_user, api_key="test-api-key"
    )


@pytest.fixture(scope="module")
def shared_session(
    request: pytest.FixtureRequest,
) -> Generator[tuple[DATestUser, UUID], None, None]:
    """One provisioned session + sandbox, shared across a module's tests.

    Owned by a per-module user isolated from the function-scoped
    admin_user/basic_user so a sibling's create/delete can't terminate its
    sandbox. Use only for read-only / validation / ownership checks; tests that
    mutate-and-assert session state must create their own session.
    """
    slug = request.module.__name__.rsplit(".", 1)[-1].replace("_", "-")
    owner = UserManager.create(name=f"craft-shared-{slug}")
    body = BuildSessionManager.create(owner)
    sandbox = body.get("sandbox")
    try:
        yield owner, UUID(body["id"])
    finally:
        if sandbox and sandbox.get("id"):
            try:
                get_sandbox_manager().terminate(UUID(sandbox["id"]))
            except Exception:
                pass
