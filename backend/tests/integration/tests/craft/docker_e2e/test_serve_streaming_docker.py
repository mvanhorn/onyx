"""Docker-backend opencode-serve streaming end-to-end tests.

The integration-lane port of the EDU ``test_docker_sandbox_serve_streaming``
suite. The EDU version drove ``DockerSandboxManager.send_message`` directly and
asserted on the in-process ``SandboxEvent`` stream; here we drive the same
behavior through the **real** api_server -- POST ``send-message`` to start an
interactive turn, then attach to ``turns/{turn_id}/events`` and parse the SSE
the frontend actually consumes. The streamed event ``type`` strings
(``agent_message_chunk``, ``tool_call_start``, ``tool_call_progress``,
``prompt_response``, ``error``) come straight from the sandbox-event schema, so
any divergence between the Docker serve path and the rendered stream surfaces
here.

Why these run in the compose lane (not EDU)
-------------------------------------------
The Docker serve port is mostly cross-process orchestration: provision injects
a password + opencode config, ``docker run`` boots the container, the
entrypoint exec's ``opencode serve``, the api_server polls ``GET /doc`` until
ready, then drives prompts over HTTP into a separate process. Almost every
load-bearing hop crosses into ``opencode serve`` -- something a mock can't
validate. The matching K8s tests run on every PR via ``pr-craft-k8s-tests.yml``;
this file does the same for the Docker lane via the compose stack.

Skip conditions
---------------
- The whole module is a no-op unless ``SANDBOX_BACKEND=docker`` (the compose
  lane sets it; the K8s lane does not).
- The text/tool-call/multi-turn tests additionally need a real
  ``OPENAI_API_KEY`` -- they make live LLM calls. The compose lane seeds a fake
  provider key by default, so those tests ``pytest.skip`` unless a real key is
  present (and they then seed a real OpenAI provider so the provisioned sandbox
  picks it up). The env-injection and concurrent-turn-rejection tests make no
  LLM call and run on the bare ``SANDBOX_BACKEND=docker`` gate.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from dataclasses import dataclass
from dataclasses import field
from uuid import UUID
from uuid import uuid4

import pytest

from onyx.server.features.build.configs import OPENCODE_SERVER_PASSWORD
from onyx.server.features.build.configs import SANDBOX_BACKEND
from onyx.server.features.build.configs import SandboxBackend
from tests.integration.common_utils.constants import API_SERVER_URL
from tests.integration.common_utils.http_client import client
from tests.integration.common_utils.managers.build_session import BuildSessionManager
from tests.integration.common_utils.managers.llm_provider import LLMProviderManager
from tests.integration.common_utils.managers.user import UserManager
from tests.integration.common_utils.test_models import DATestUser
from tests.integration.tests.craft.docker_e2e.conftest import DockerExec
from tests.integration.tests.craft.docker_e2e.conftest import ProvisionSandbox

pytestmark = pytest.mark.skipif(
    SANDBOX_BACKEND != SandboxBackend.DOCKER,
    reason="Docker integration tests require SANDBOX_BACKEND=docker.",
)

# gpt-5-mini is the project's cheap-and-fast tier for live-LLM tests.
_LIVE_MODEL = "gpt-5-mini"

_SKIP_NO_LLM_KEY = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="docker-serve streaming tests that drive real turns need a real "
    "OPENAI_API_KEY (the compose lane seeds a fake provider key by default).",
)


# ----------------------------------------------------------------------
# SSE event collection (mirrors the EDU `_Collected` / `_drive_turn`)
# ----------------------------------------------------------------------


@dataclass
class _Collected:
    """Events parsed off one turn's SSE stream, bucketed by ``type``."""

    text: str = ""
    thoughts: list[dict] = field(default_factory=list)
    tool_starts: list[dict] = field(default_factory=list)
    tool_progress: list[dict] = field(default_factory=list)
    terminators: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)

    @property
    def term(self) -> dict | None:
        return self.terminators[0] if self.terminators else None


def _iter_sse_events(
    raw_lines: Generator[str, None, None],
) -> Generator[dict, None, None]:
    """Yield decoded ``data:`` JSON payloads from an SSE line stream.

    The interactive-turn stream emits ``event: message`` records whose ``data:``
    line is the JSON event, plus ``: keepalive`` comment lines we skip.
    """
    for line in raw_lines:
        if not line.startswith("data:"):
            continue
        raw = line[len("data:") :].strip()
        if not raw:
            continue
        try:
            yield json.loads(raw)
        except json.JSONDecodeError:
            continue


def _drive_turn(
    user: DATestUser,
    session_id: UUID,
    prompt: str,
    *,
    timeout: float = 180.0,
) -> _Collected:
    """One turn end-to-end through the real api_server.

    POSTs ``send-message`` to mint an interactive turn, then attaches to the
    turn's SSE event stream and collects events until the server closes the
    stream. The server returns right after the single terminal
    (``prompt_response`` / ``error``) packet, so the iteration ends naturally --
    we don't break early, which lets callers assert on the terminator *count*.
    """
    turn = BuildSessionManager.start_turn(user, session_id, prompt)
    turn_id = turn["turn_id"]

    out = _Collected()
    url = f"{API_SERVER_URL}/build/sessions/{session_id}/turns/{turn_id}/events"
    with client.stream(
        "GET",
        url,
        headers=user.headers,
        cookies=user.cookies,
        timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        for event in _iter_sse_events(resp.iter_lines()):
            etype = event.get("type")
            if etype == "agent_message_chunk":
                out.text += _chunk_text(event)
            elif etype == "agent_thought_chunk":
                out.thoughts.append(event)
            elif etype == "tool_call_start":
                out.tool_starts.append(event)
            elif etype == "tool_call_progress":
                out.tool_progress.append(event)
            elif etype == "prompt_response":
                out.terminators.append(event)
            elif etype == "error":
                out.errors.append(event)
    return out


def _chunk_text(event: dict) -> str:
    """Pull text out of an ``agent_message_chunk`` payload's ``content``."""
    content = event.get("content")
    if isinstance(content, dict) and content.get("type") == "text":
        return content.get("text") or ""
    if isinstance(content, list):
        return "".join(
            block.get("text") or ""
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def streaming_user() -> DATestUser:
    return UserManager.create(name=f"craft_docker_streaming_{uuid4().hex[:8]}")


@pytest.fixture
def live_session(
    admin_user: DATestUser,
    streaming_user: DATestUser,
    provision_sandbox: ProvisionSandbox,
) -> tuple[DATestUser, UUID]:
    """A provisioned session whose sandbox runs against a real OpenAI key.

    Skips unless ``OPENAI_API_KEY`` is set. Seeds a real OpenAI provider (with
    ``gpt-5-mini`` as the default/visible model) so the session created
    afterwards provisions its sandbox with the real key -- without this the
    compose lane's fake ``test-api-key`` would make every live turn 401.
    """
    real_key = os.environ.get("OPENAI_API_KEY")
    if not real_key:
        pytest.skip("OPENAI_API_KEY not set; live-turn streaming tests need it.")
    LLMProviderManager.create(
        user_performing_action=admin_user,
        api_key=real_key,
        default_model_name=_LIVE_MODEL,
    )
    session_id, _container = provision_sandbox(streaming_user)
    return streaming_user, session_id


# ----------------------------------------------------------------------
# Container-boundary test (no LLM call) -- runs on the bare docker gate
# ----------------------------------------------------------------------


def test_provision_injects_serve_env_into_real_container(
    provision_sandbox: ProvisionSandbox,
    docker_exec: DockerExec,
) -> None:
    """The provisioned container actually received the serve password +
    opencode config in its env. The EDU analogue read this via ``docker
    inspect`` against ``DockerSandboxManager._docker``; here we assert on what
    the live api_server's provision flow handed Docker, observed from inside the
    container."""
    user = UserManager.create(name=f"craft_docker_env_{uuid4().hex[:8]}")
    _session_id, container = provision_sandbox(user)

    env_dump = docker_exec(container, ["env"])
    assert env_dump.returncode == 0, f"env failed: {env_dump.stderr!r}"
    env_keys = {
        line.split("=", 1)[0] for line in env_dump.stdout.splitlines() if "=" in line
    }
    assert OPENCODE_SERVER_PASSWORD in env_keys, (
        f"{OPENCODE_SERVER_PASSWORD} not injected into container env: {env_keys}"
    )
    assert "OPENCODE_CONFIG_CONTENT" in env_keys, (
        f"OPENCODE_CONFIG_CONTENT not injected into container env: {env_keys}"
    )


# ----------------------------------------------------------------------
# Concurrent-turn rejection (no LLM call) -- API analogue of the EDU
# `prompt_slot` lock test. The send-message endpoint refuses a second
# turn while one is in flight (HTTP 409 / CONFLICT).
# ----------------------------------------------------------------------


def test_concurrent_turn_is_rejected(
    streaming_user: DATestUser,
    provision_sandbox: ProvisionSandbox,
) -> None:
    """A second ``send-message`` while a turn is already active must be refused.

    The EDU test acquired ``prompt_slot`` twice on the manager and asserted the
    second returned ``False``; the API surface of that invariant is the active-
    turn lock, which rejects a concurrent ``send-message`` with CONFLICT."""
    session_id, _container = provision_sandbox(streaming_user)

    first = BuildSessionManager.start_turn(
        streaming_user, session_id, "Say hi briefly."
    )
    assert first["turn_id"]

    second = client.post(
        f"{API_SERVER_URL}/build/sessions/{session_id}/send-message",
        json={"content": "and again"},
        headers=streaming_user.headers,
        cookies=streaming_user.cookies,
    )
    assert second.status_code == 409, (
        f"Concurrent turn was not rejected with CONFLICT: "
        f"{second.status_code} {second.text!r}"
    )


# ----------------------------------------------------------------------
# Live-LLM streaming tests -- gated on a real OPENAI_API_KEY
# ----------------------------------------------------------------------


@_SKIP_NO_LLM_KEY
def test_simple_message_streams_text_and_terminates(
    live_session: tuple[DATestUser, UUID],
) -> None:
    """End-to-end smoke: one real turn against opencode-serve inside the Docker
    sandbox, driven through the api_server. We must get text deltas and a clean
    terminator -- proving password injection, bridge reachability, serve
    binding :4096, the prompt POST + event SSE roundtrip, and the translator
    emitting sandbox events all work."""
    user, session_id = live_session
    out = _drive_turn(user, session_id, "Say hi briefly.")

    assert out.term is not None, "turn never produced a prompt_response terminator"
    assert out.term.get("stopReason") == "end_turn", (
        f"unexpected stop reason: {out.term!r}"
    )
    assert out.errors == [], f"unexpected errors: {out.errors}"
    assert len(out.text) > 0, "expected at least one agent_message_chunk"
    # Regression: the user prompt must not leak into assistant text.
    assert "Say hi briefly" not in out.text, (
        f"user prompt leaked into assistant text: {out.text!r}"
    )


@_SKIP_NO_LLM_KEY
def test_bash_tool_call_lifecycle(
    live_session: tuple[DATestUser, UUID],
) -> None:
    """Tool-call lifecycle parity with K8s: at least one bash ToolCallStart, and
    each tool call's progress sequence reaches ``status=completed``."""
    user, session_id = live_session
    out = _drive_turn(
        user,
        session_id,
        "Run the bash command `echo DOCKER_SERVE_OK` and then say DONE.",
    )

    assert out.term is not None, "turn never terminated"
    assert out.errors == [], f"unexpected errors: {out.errors}"
    assert len(out.tool_starts) >= 1, "expected at least one tool_call_start"
    bash_starts = [s for s in out.tool_starts if s.get("kind") == "execute"]
    assert len(bash_starts) >= 1, (
        f"no bash tool call seen; kinds: {[s.get('kind') for s in out.tool_starts]}"
    )
    for cid in {s.get("toolCallId") for s in out.tool_starts}:
        progress = [p for p in out.tool_progress if p.get("toolCallId") == cid]
        assert any(p.get("status") == "completed" for p in progress), (
            f"tool call {cid} never reached status=completed; "
            f"statuses: {[p.get('status') for p in progress]}"
        )


@_SKIP_NO_LLM_KEY
def test_multi_turn_session_terminates_each_turn(
    live_session: tuple[DATestUser, UUID],
) -> None:
    """Three back-to-back turns on the same session must each terminate cleanly.
    Catches event-bus cross-talk and stuck active-turn locks -- either would
    block a subsequent turn."""
    user, session_id = live_session
    for i, prompt in enumerate(
        [
            "Say 'one' and nothing else.",
            "Say 'two' and nothing else.",
            "Say 'three' and nothing else.",
        ]
    ):
        out = _drive_turn(user, session_id, prompt)
        assert out.term is not None, f"turn {i + 1} did not terminate"
        assert out.errors == [], f"turn {i + 1} had errors: {out.errors}"
        assert len(out.text) > 0, f"turn {i + 1} produced no text"


@_SKIP_NO_LLM_KEY
def test_yields_at_most_one_terminator(
    live_session: tuple[DATestUser, UUID],
) -> None:
    """opencode emits several end-of-turn signals (``message.updated`` completed,
    ``session.idle``, ``session.status``->idle). The stream must surface exactly
    one ``prompt_response`` per turn; the rest must be suppressed. Catches a
    regression in the terminator de-dup on the shared serve path."""
    user, session_id = live_session
    extra_terms = 0
    for i in range(3):
        out = _drive_turn(user, session_id, f"Say '{i}'.")
        if len(out.terminators) != 1:
            extra_terms += 1
    assert extra_terms == 0, (
        f"{extra_terms} turn(s) yielded != 1 prompt_response -- terminator "
        "de-dup is broken"
    )
