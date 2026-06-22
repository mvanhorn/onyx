"""Skill-push fault-injection (ext-dep, pure-mock).

Pins one behaviour the real K8s push lane cannot reproduce deterministically:
a ``FatalWriteError`` against a single sandbox must NOT abort pushes to the
others, and the partial failure must surface as a WARNING log line.

The full push pipeline (resolve affected users -> rebuild fileset -> write to
each sandbox) runs for real against Postgres; only the sandbox manager is
stubbed (``StubSandboxManager``) so we can inject the fatal write. Sandboxes are
DB-only rows (no pods), which is all ``push_skills_for_users`` needs — it reads
``RUNNING`` rows from the DB and calls the manager per sandbox.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from onyx.db.enums import SandboxStatus
from onyx.db.models import Skill
from onyx.server.features.build.sandbox.models import FatalWriteError
from onyx.skills.push import push_skills_for_users
from tests.common.craft.stubs import StubSandboxManager
from tests.external_dependency_unit.craft.db_helpers import make_sandbox
from tests.external_dependency_unit.craft.db_helpers import make_user


def test_one_failing_sandbox_does_not_abort_push_to_others(
    db_session: Session,
    tenant_context: None,  # noqa: ARG001
    seeded_skill: Callable[..., Skill],
    failing_sandbox_manager: Callable[..., StubSandboxManager],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    user_a = make_user(db_session)
    user_b = make_user(db_session)
    user_c = make_user(db_session)
    # RUNNING rows so get_sandbox_user_map resolves all three (no pods needed).
    make_sandbox(db_session, user_a, status=SandboxStatus.RUNNING)
    sandbox_b = make_sandbox(db_session, user_b, status=SandboxStatus.RUNNING)
    make_sandbox(db_session, user_c, status=SandboxStatus.RUNNING)
    db_session.commit()

    # user_b's push fatally fails; the other two succeed silently.
    stub = failing_sandbox_manager(
        fail_on={sandbox_b.id: FatalWriteError("Pod not found")}
    )

    # Redirect every get_sandbox_manager call site in the push module to the stub.
    monkeypatch.setattr(
        "onyx.skills.push.get_sandbox_manager",
        lambda: stub,
    )

    # Public skill so all three users are affected.
    seeded_skill(
        slug=f"partial-{uuid4().hex[:6]}",
        public=True,
        bundle_files={"SKILL.md": "p\n"},
    )

    with caplog.at_level(logging.WARNING):
        # Must not raise even though one sandbox errors.
        push_skills_for_users({user_a.id, user_b.id, user_c.id}, db_session)

    # Assert on the deterministic aggregate semantics rather than the raw
    # ``write_files_to_sandbox_count`` side-effect: that counter is bumped from
    # three concurrent ThreadPoolExecutor workers (push_to_sandboxes), so an
    # exact-count read of a plain int is racy. ``push_to_sandboxes`` derives its
    # "N/M targets failed" warning from the aggregated PushResult, which is
    # race-free. One of three sandboxes fails -> "1/3 targets failed".
    warning_messages = [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert any("1/3 targets failed" in m for m in warning_messages), (
        f"Expected a '1/3 targets failed' partial-failure warning; got: {warning_messages!r}"
    )
