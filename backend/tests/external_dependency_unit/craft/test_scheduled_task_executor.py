"""Scheduled-task dispatcher + stuck-run sweeper (ext-dep, pure-DB)."""

from __future__ import annotations

import datetime
import threading
from typing import Any
from unittest.mock import patch
from unittest.mock import PropertyMock
from uuid import UUID

import pytest
from sqlalchemy.orm import Session

from onyx.background.celery.tasks.scheduled_tasks.tasks import (
    cleanup_stuck_scheduled_runs,
)
from onyx.background.celery.tasks.scheduled_tasks.tasks import (
    dispatch_due_scheduled_tasks,
)
from onyx.db.enums import ScheduledTaskRunStatus
from onyx.db.enums import ScheduledTaskStatus
from onyx.db.enums import ScheduledTaskTriggerSource
from onyx.db.models import ScheduledTask
from onyx.db.models import ScheduledTaskRun
from onyx.db.models import User
from shared_configs.configs import POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE
from shared_configs.contextvars import CURRENT_TENANT_ID_CONTEXTVAR
from tests.external_dependency_unit.craft.db_helpers import make_user


@pytest.fixture(autouse=True)
def _tenant_context(tenant_context: None) -> None:  # noqa: ARG001
    """Autouse re-export: executor calls open their own session needing the tenant contextvar set."""
    return None


def test_dispatch_uses_skip_locked_to_avoid_dupes(
    db_session: Session,
    test_user: User,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two concurrent dispatchers (FOR UPDATE SKIP LOCKED) split the due tasks with no double-fire."""
    _ = monkeypatch
    user = make_user(db_session)
    now = datetime.datetime.now(datetime.timezone.utc)
    task_ids: list[UUID] = []
    for i in range(3):
        task = ScheduledTask(
            user_id=user.id,
            name=f"due-{i}",
            prompt=f"prompt-{i}",
            cron_expression="* * * * *",
            editor_mode="advanced",
            status=ScheduledTaskStatus.ACTIVE,
            next_run_at=now - datetime.timedelta(seconds=10),
        )
        db_session.add(task)
        db_session.flush()
        task_ids.append(task.id)
    db_session.commit()

    results: dict[int, int] = {}
    barrier = threading.Barrier(2)

    task_instance = dispatch_due_scheduled_tasks.run.__self__  # type: ignore[attr-defined]

    class _FakeApp:
        def send_task(
            self,
            *args: Any,  # noqa: ARG002
            **kwargs: Any,  # noqa: ARG002
        ) -> None:
            return None

    fake_app = _FakeApp()

    def _dispatch_in_thread(idx: int) -> None:
        token = CURRENT_TENANT_ID_CONTEXTVAR.set(POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE)
        try:
            barrier.wait(timeout=5)
            results[idx] = dispatch_due_scheduled_tasks.run(
                tenant_id=POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE
            )
        finally:
            CURRENT_TENANT_ID_CONTEXTVAR.reset(token)

    with patch.object(
        type(task_instance),
        "app",
        new_callable=PropertyMock,
        return_value=fake_app,
    ):
        t1 = threading.Thread(target=_dispatch_in_thread, args=(0,))
        t2 = threading.Thread(target=_dispatch_in_thread, args=(1,))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert not t1.is_alive() and not t2.is_alive()

    db_session.expire_all()
    runs = (
        db_session.query(ScheduledTaskRun)
        .filter(ScheduledTaskRun.task_id.in_(task_ids))
        .all()
    )
    assert len(runs) == 3
    seen_task_ids = {r.task_id for r in runs}
    assert seen_task_ids == set(task_ids)
    by_task: dict[UUID, list[ScheduledTaskRun]] = {}
    for r in runs:
        by_task.setdefault(r.task_id, []).append(r)
    assert all(len(v) == 1 for v in by_task.values())

    assert len(results) == 2, (
        f"Expected results from both dispatcher threads; got {results}"
    )
    assert all(isinstance(v, int) and v >= 0 for v in results.values()), (
        f"Dispatcher thread returned invalid result: {results}"
    )
    assert sum(results.values()) == 3


def test_cleanup_stuck_runs_marks_queued_over_threshold_failed(
    db_session: Session,
    test_user: User,  # noqa: ARG001
    tenant_context: None,  # noqa: ARG001
) -> None:
    user = make_user(db_session)
    task = ScheduledTask(
        user_id=user.id,
        name="stale",
        prompt="...",
        cron_expression="0 9 * * *",
        editor_mode="advanced",
        status=ScheduledTaskStatus.ACTIVE,
        next_run_at=datetime.datetime.now(datetime.timezone.utc)
        + datetime.timedelta(days=1),
    )
    db_session.add(task)
    db_session.flush()
    stale_started = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        minutes=20
    )
    run = ScheduledTaskRun(
        task_id=task.id,
        status=ScheduledTaskRunStatus.QUEUED,
        trigger_source=ScheduledTaskTriggerSource.SCHEDULED,
        started_at=stale_started,
    )
    db_session.add(run)
    db_session.commit()

    marked = cleanup_stuck_scheduled_runs.run(
        tenant_id=POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE
    )
    assert marked >= 1

    db_session.expire_all()
    refreshed = db_session.get(ScheduledTaskRun, run.id)
    assert refreshed is not None
    assert refreshed.status == ScheduledTaskRunStatus.FAILED
    assert refreshed.error_class == "stuck"


def test_cleanup_stuck_runs_marks_running_over_threshold_failed(
    db_session: Session,
    test_user: User,  # noqa: ARG001
    tenant_context: None,  # noqa: ARG001
) -> None:
    # RUNNING threshold is DEFAULT_EXECUTOR_BUDGET_SECONDS + 15 min (45 min); 50 min is past it.
    user = make_user(db_session)
    task = ScheduledTask(
        user_id=user.id,
        name="long-running",
        prompt="...",
        cron_expression="0 9 * * *",
        editor_mode="advanced",
        status=ScheduledTaskStatus.ACTIVE,
        next_run_at=datetime.datetime.now(datetime.timezone.utc)
        + datetime.timedelta(days=1),
    )
    db_session.add(task)
    db_session.flush()
    stale_started = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        minutes=50
    )
    run = ScheduledTaskRun(
        task_id=task.id,
        status=ScheduledTaskRunStatus.RUNNING,
        trigger_source=ScheduledTaskTriggerSource.SCHEDULED,
        started_at=stale_started,
    )
    db_session.add(run)
    db_session.commit()

    marked = cleanup_stuck_scheduled_runs.run(
        tenant_id=POSTGRES_DEFAULT_SCHEMA_STANDARD_VALUE
    )
    assert marked >= 1

    db_session.expire_all()
    refreshed = db_session.get(ScheduledTaskRun, run.id)
    assert refreshed is not None
    assert refreshed.status == ScheduledTaskRunStatus.FAILED
    assert refreshed.error_class == "stuck"
