"""Tests for the ``/reload-skills`` gateway slash command handler.

Verifies:
  * dispatcher routes ``/reload-skills`` to ``_handle_reload_skills_command``
  * the underscored alias ``/reload_skills`` is not flagged as unknown
  * the handler invokes ``agent.skill_commands.reload_skills`` and renders a
    human-readable diff
  * when any skills changed, a one-shot note is queued on
    ``runner._pending_skills_reload_notes[session_key]`` (the agent loop
    consumes and clears it on the next user turn — see ``gateway/run.py``
    near the ``_has_fresh_tool_tail`` block)
  * the handler does NOT append to the session transcript out-of-band —
    message alternation must not be broken by a phantom user turn
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    # Use the real _session_key_for_source binding so the key matches what
    # the agent-loop consumer will look up later.
    from gateway.run import GatewayRunner as _GR
    runner._session_key_for_source = _GR._session_key_for_source.__get__(runner, _GR)
    return runner


@pytest.mark.asyncio
async def test_reload_skills_handler_queues_note_on_diff(monkeypatch):
    """Diff non-empty → handler queues a one-shot note and does NOT touch transcript."""
    fake_result = {
        "added": [
            {"name": "alpha", "description": "Run alpha to do xyz"},
            {"name": "beta", "description": "Run beta to do abc"},
        ],
        "removed": [
            {"name": "gamma", "description": "Old removed skill"},
        ],
        "unchanged": ["delta"],
        "total": 3,
        "commands": 3,
    }

    import agent.skill_commands as skill_commands_mod
    monkeypatch.setattr(skill_commands_mod, "reload_skills", lambda: fake_result)

    runner = _make_runner()
    event = _make_event("/reload-skills")
    out = await runner._handle_reload_skills_command(event)

    assert out is not None
    assert "Skills Reloaded" in out
    assert "Added Skills:" in out
    assert "- alpha: Run alpha to do xyz" in out
    assert "- beta: Run beta to do abc" in out
    assert "Removed Skills:" in out
    assert "- gamma: Old removed skill" in out
    assert "3 skill(s) available" in out

    # MUST NOT write to the session transcript — that would break alternation.
    runner.session_store.append_to_transcript.assert_not_called()

    # MUST have queued a one-shot note keyed on the session.
    pending = getattr(runner, "_pending_skills_reload_notes", None)
    assert pending is not None
    session_key = runner._session_key_for_source(event.source)
    assert session_key in pending
    note = pending[session_key]
    assert note.startswith("[USER INITIATED SKILLS RELOAD:")
    assert note.endswith("Use skills_list to see the updated catalog.]")
    assert "Added Skills:" in note
    assert "    - alpha: Run alpha to do xyz" in note
    assert "    - beta: Run beta to do abc" in note
    assert "Removed Skills:" in note
    assert "    - gamma: Old removed skill" in note


def test_turn_refreshes_changed_skill_manifest_and_queues_diff(monkeypatch):
    import agent.skill_commands as skill_commands_mod
    import agent.system_prompt as system_prompt_mod
    from gateway.run_turn_runner import TurnRunner

    result = {
        "added": [{"name": "fresh", "description": "Fresh skill"}],
        "removed": [],
        "unchanged": [],
        "total": 1,
        "commands": 1,
    }
    monkeypatch.setattr(skill_commands_mod, "skills_source_manifest", lambda: {"skills": {"fresh/SKILL.md": [2, 3]}})
    reloaded = []
    monkeypatch.setattr(skill_commands_mod, "reload_skills", lambda manifest=None: reloaded.append(manifest) or result)
    invalidated = []
    monkeypatch.setattr(system_prompt_mod, "invalidate_system_prompt", invalidated.append)

    runner = SimpleNamespace(_skills_source_manifests={
        ("skills",): {"skills": {"old/SKILL.md": [1, 2]}},
    })
    ctx = SimpleNamespace(session_key="desktop:one")
    turn = TurnRunner(runner, ctx)
    agent = SimpleNamespace()

    turn._refresh_skills_for_turn(agent)

    assert invalidated == [agent]
    assert reloaded == [{"skills": {"fresh/SKILL.md": [2, 3]}}]
    note = runner._pending_skills_reload_notes[ctx.session_key]
    assert note.startswith("[AUTOMATIC SKILLS RELOAD:")
    assert "    - fresh: Fresh skill" in note


def test_auto_skill_manifest_check_is_coalesced_and_detects_later_change(monkeypatch):
    import agent.skill_commands as skill_commands_mod
    import agent.system_prompt as system_prompt_mod
    import gateway.run_turn_runner as turn_runner_mod
    from gateway.run_turn_runner import TurnRunner

    stale = {"skills": {"old/SKILL.md": [1, 2]}}
    fresh = {"skills": {"fresh/SKILL.md": [2, 3]}}
    manifests, reloaded, now, manifest_calls = [stale, fresh], [], [100.0], []

    def source_manifest():
        manifest_calls.append(True)
        return manifests.pop(0)

    monkeypatch.setattr(skill_commands_mod, "skills_source_manifest", source_manifest)
    monkeypatch.setattr(skill_commands_mod, "reload_skills", lambda manifest=None: reloaded.append(manifest) or {
        "added": [{"name": "fresh", "description": "Fresh skill"}], "removed": [], "unchanged": [], "total": 1,
    })
    monkeypatch.setattr(system_prompt_mod, "invalidate_system_prompt", lambda agent: None)
    monkeypatch.setattr(turn_runner_mod.time, "monotonic", lambda: now[0])
    runner = SimpleNamespace(_skills_source_manifests={("skills",): stale})
    turn = TurnRunner(runner, SimpleNamespace(session_key="desktop:one"))
    agent = SimpleNamespace()

    turn._refresh_skills_for_turn(agent)
    turn._refresh_skills_for_turn(agent)
    now[0] += 30.0
    turn._refresh_skills_for_turn(agent)

    assert reloaded == [fresh]
    assert len(manifest_calls) == 2


def test_auto_skill_manifest_first_check_compares_published_snapshot(monkeypatch):
    import agent.skill_commands as skill_commands_mod
    import agent.system_prompt as system_prompt_mod
    from gateway.run_turn_runner import TurnRunner

    stale = {"skills": {"old/SKILL.md": [1, 2]}}
    fresh = {"skills": {"fresh/SKILL.md": [2, 3]}}
    reloaded = []
    monkeypatch.setattr(skill_commands_mod, "skills_source_manifest", lambda: fresh)
    monkeypatch.setattr(skill_commands_mod, "published_skills_source_manifest", lambda: stale)
    monkeypatch.setattr(skill_commands_mod, "reload_skills", lambda manifest=None: reloaded.append(manifest) or {
        "added": [{"name": "fresh", "description": "Fresh skill"}], "removed": [], "unchanged": [], "total": 1,
    })
    monkeypatch.setattr(system_prompt_mod, "invalidate_system_prompt", lambda agent: None)
    runner = SimpleNamespace()
    turn = TurnRunner(runner, SimpleNamespace(session_key="desktop:one"))

    turn._refresh_skills_for_turn(SimpleNamespace())

    assert reloaded == [fresh]
