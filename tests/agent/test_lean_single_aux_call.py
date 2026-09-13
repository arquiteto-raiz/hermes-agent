"""Lean compaction makes EXACTLY ONE auxiliary LLM request per attempt.

Contract (#96603 — the per-chunk digest loop made up to 28 extra aux calls
and pushed compactions to 7-11 minutes on slow aux routes):

(a) exactly one ``call_llm`` per compaction attempt in lean mode;
(b) the single response's detailed-session-log section lands in the summary;
(c) an oversized region is EVEN-SAMPLED into the one request's input (with
    explicit elision markers), never split into extra requests;
(d) the LLM-free anchor index and the session_search recovery footer are
    still appended.
"""

from unittest.mock import patch, MagicMock

import pytest

from agent.context_compressor import (
    ContextCompressor,
    _LEAN_ANCHOR_HEADING,
    _LEAN_RECOVERY_HEADING,
    _LEAN_SESSION_LOG_HEADING,
    _LEAN_STATE_EVIDENCE_HEADING,
    _build_anchor_index,
    _build_recovery_footer,
    _lean_recovery_stub,
    _summarize_tool_result,
)


def _mk_compressor(**overrides):
    kwargs = dict(
        model="test/model",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=2,
        quiet_mode=True,
        tail_mode="lean",
    )
    kwargs.update(overrides)
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-lean-1call"
    return c


def _llm_response(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    return resp


def _ledger_rows(summary: str) -> list[str]:
    """The State Evidence ledger as a list of full '- [...]' rows (oldest first)."""
    marker = _LEAN_STATE_EVIDENCE_HEADING + "\n"
    start = summary.find(marker)
    assert start >= 0, "ledger section missing"
    body = summary[start + len(marker):]
    end = body.find("\n## ")
    section = body[:end] if end >= 0 else body
    return [ln for ln in section.splitlines() if ln.startswith("- [")]


def _big_region(n_rounds=60, tool_chars=6_000):
    """Synthetic compacted region: user + assistant/tool rounds, ~360K chars."""
    turns = [
        {"role": "user", "content": "Please fix PR #12345 in agent/foo.py"},
    ]
    for i in range(n_rounds):
        turns.append({
            "role": "assistant",
            "content": f"Working on step {i}: editing agent/foo.py line {i}",
        })
        turns.append({
            "role": "tool",
            "tool_call_id": f"tc{i}",
            "tool_name": "terminal",
            "content": f"round {i} output: " + ("x" * tool_chars),
        })
    return turns


SUMMARY_BODY = (
    "## Historical Task Snapshot\nUser asked: 'Please fix PR #12345 in agent/foo.py'\n\n"
    "## Goal\nFix the bug.\n\n"
    "## Completed Actions\n1. EDIT agent/foo.py — done [tool: patch]\n\n"
    f"{_LEAN_SESSION_LOG_HEADING}\n- Edited agent/foo.py; PR #12345; ran pytest.\n"
)


class TestLeanSingleAuxiliaryCall:
    def test_anchor_index_preserves_absolute_and_relative_paths(self):
        index = _build_anchor_index([
            {
                "role": "user",
                "content": "Compare /srv/holly/omega/config.yaml with agent/foo.py",
            }
        ])
        assert "/srv/holly/omega/config.yaml" in index
        assert "agent/foo.py" in index

    def test_generic_tool_summary_preserves_state_preview(self):
        summary = _summarize_tool_result(
            "custom_status_probe", '{"scope":"blue"}',
            "noise\nStatus: migration=paused; pid=48127; resume only after checksum 9f31b7.",
        )
        assert "state: Status: migration=paused; pid=48127; resume only after checksum 9f31b7." in summary

    def test_state_evidence_survives_sampling_and_terminal_prune(self):
        terminal = _summarize_tool_result(
            "terminal",
            '{"command":"inspect-step-90"}',
            "migration=paused; pid=48127; resume only after checksum 9f31b7.\n" + ("x" * 6_000),
        )
        turns = [
            {"role": "user", "content": "Initial setting: retry count is 7."},
            *(
                {"role": "assistant", "content": "noise " * 1_000}
                for _ in range(30)
            ),
            {"role": "user", "content": "Correction: supersede retry count 7; corrected retry count is exactly 3."},
            {"role": "user", "content": "Active task remains: verify glacier checksum 9f31b7."},
            {"role": "tool", "tool_call_id": "tc90", "content": terminal},
        ]
        c = _mk_compressor()
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            summary = c._generate_summary(turns)
        assert mock_call.call_count == 1
        assert _LEAN_STATE_EVIDENCE_HEADING in summary
        assert "Initial setting: retry count is 7." in summary
        assert "corrected retry count is exactly 3." in summary
        assert "verify glacier checksum 9f31b7" in summary
        assert "migration=paused; pid=48127" in summary

    def test_state_evidence_is_carried_and_rebuilt_on_later_compaction(self):
        c = _mk_compressor()
        c._previous_summary = (
            SUMMARY_BODY + "\n\n" + _LEAN_STATE_EVIDENCE_HEADING
            + "\n- [user] Constraint: keep region eu-west-3."
        )
        model_body = (
            SUMMARY_BODY + "\n\n" + _LEAN_STATE_EVIDENCE_HEADING
            + "\n- [user] Model-invented state must not survive."
        )
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(model_body),
        ):
            summary = c._generate_summary([
                {"role": "user", "content": "Correction: region is now eu-central-2."},
            ])
        assert summary.count(_LEAN_STATE_EVIDENCE_HEADING) == 1
        assert "keep region eu-west-3" in summary
        assert "region is now eu-central-2" in summary
        assert "Model-invented state" not in summary

    def test_state_evidence_user_rows_survive_budget_eviction_before_tool_rows(self):
        """When the 12k char budget forces eviction, user-verbatim rows are kept
        and tool rows go first. Under the old newest-first allocation the user
        decision below would have been the FIRST row evicted."""
        c = _mk_compressor()
        # 18 distinct tool rows, each excerpted to ~700 chars: ~12.9k of tool
        # noise — with the two user rows the 12k budget MUST evict, and under
        # the old newest-first allocation the OLDEST row (the user decision)
        # was the first out. Under user-priority it is the newest tool noise
        # that goes.
        tool_turns = []
        for i in range(18):
            line = (f"Status: build-{i:02d} failed exit=1 " + "x" * 700).strip()
            tool_turns.append({
                "role": "tool",
                "tool_call_id": f"tc{i}",
                "content": "noise\n" + line,
            })
        turns = [
            {"role": "user", "content": "Decision: ship behind the feature flag, do not force rollout."},
            *tool_turns,
            {"role": "user", "content": "Correction: ship behind the flag only on staging, not prod."},
        ]
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            out = c._generate_summary(turns)
        assert out is not None
        rows = _ledger_rows(out)
        joined = "\n".join(rows)
        # Both user rows survive...
        assert any("Decision: ship behind the feature flag" in r for r in rows)
        assert any("Correction: ship behind the flag only on staging" in r for r in rows)
        # ...while oldest tool rows were evicted and newest kept.
        assert "Status: build-00 failed" not in joined
        assert "Status: build-15 failed" in joined
        assert out.count(_LEAN_STATE_EVIDENCE_HEADING) == 1

    def test_state_evidence_repeated_user_statement_still_dedupes(self):
        """Exact-text dedupe is unchanged for verbatim repeats: a repeated
        identical user statement collapses to one ledger row."""
        c = _mk_compressor()
        turns = [
            {"role": "user", "content": "Constraint: keep the region pinned to eu-west-3."},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "Constraint: keep the region pinned to eu-west-3."},
        ]
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            out = c._generate_summary(turns)
        assert out is not None
        rows = _ledger_rows(out)
        assert sum("keep the region pinned to eu-west-3" in r for r in rows) == 1
        # The verbatim user-messages section keeps BOTH occurrences (by design).
        assert out.count("> Constraint: keep the region pinned to eu-west-3.") == 2
        assert out.count(_LEAN_STATE_EVIDENCE_HEADING) == 1

    def test_state_evidence_output_order_stays_oldest_first(self):
        """Selection-priority change must not reorder the printed ledger."""
        c = _mk_compressor()
        turns = [
            {"role": "user", "content": "Decision: A first."},
            {"role": "tool", "tool_call_id": "tc0", "content": "Status: B middle."},
            {"role": "user", "content": "Decision: C last."},
        ]
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            out = c._generate_summary(turns)
        assert out is not None
        rows = _ledger_rows(out)
        ia = next(i for i, r in enumerate(rows) if "Decision: A first." in r)
        ib = next(i for i, r in enumerate(rows) if "Status: B middle." in r)
        ic = next(i for i, r in enumerate(rows) if "Decision: C last." in r)
        assert ia < ib < ic

    def test_exactly_one_call_llm_per_lean_attempt(self):
        c = _mk_compressor()
        turns = _big_region()
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as main_call, patch(
            "agent.auxiliary_client.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as aux_call:
            summary = c._generate_summary(turns)
        assert summary is not None
        # THE contract: one auxiliary request per compaction attempt, total.
        assert main_call.call_count + aux_call.call_count == 1

    def test_session_log_heading_lands_in_summary(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_SESSION_LOG_HEADING in summary

    def test_prompt_requests_session_log_section(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            c._generate_summary(turns)
        prompt = mock_call.call_args.kwargs["messages"][0]["content"]
        assert _LEAN_SESSION_LOG_HEADING in prompt
        # The digest HARD RULES carried over into the single request.
        assert "PRESERVE EXACTLY" in prompt

    def test_recovery_hints_use_search_mode_not_session_read_mode(self):
        footer = _build_recovery_footer("sess-lean-1call", 5)
        tool_stub = _lean_recovery_stub("terminal", 1_234, "sess-lean-1call")

        assert "session_id=" not in footer
        assert "session_id=" not in tool_stub
        assert "exact quoted phrase or 2–4 distinctive anchors" in footer
        assert "anchor1 anchor2" in footer
        assert "anchor1 OR anchor2" in footer
        assert "Only if that result is empty or weak" in footer
        assert "scope='lineage'" in footer
        assert "role_filter='tool'" in tool_stub
        assert "exact quoted phrase or 2-4 distinctive AND anchors" in tool_stub
        assert "scope='lineage'" in tool_stub
        assert "retry once with OR only if the result is empty or weak" in tool_stub

    def test_anchor_index_and_recovery_footer_present(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_ANCHOR_HEADING in summary
        assert _LEAN_RECOVERY_HEADING in summary
        assert "session_search" in summary

    def test_oversized_region_sampled_not_split_into_more_requests(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=120, tool_chars=6_000)  # ~720K chars raw
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = mock_call.call_args.kwargs["messages"][0]["content"]
        # Bounded input with explicit elision markers, not a second request.
        assert len(prompt) <= c._SUMMARY_INPUT_MAX_CHARS + 20_000
        assert "chars elided" in prompt


class TestSampledSummaryInput:
    def test_small_input_passes_through(self):
        content = "abc" * 100
        assert ContextCompressor._sample_summary_input(content) == content

    def test_sampling_is_bounded_ordered_and_marked(self):
        # Distinct decade markers let us verify oldest-to-newest order and
        # uniform coverage across the whole region.
        content = "".join(
            f"<seg{i:02d}>" + ("x" * 50_000) for i in range(10)
        )
        out = ContextCompressor._sample_summary_input(content)
        assert len(out) <= ContextCompressor._SUMMARY_INPUT_MAX_CHARS
        assert "chars elided" in out
        seen = [i for i in range(10) if f"<seg{i:02d}>" in out]
        # Coverage reaches past the head AND includes the newest end.
        assert seen == sorted(seen)
        assert any(i >= 5 for i in seen)
        assert ("<seg09>" in out) or (content[-500:] in out)

    def test_legacy_mode_keeps_head_tail_bound(self):
        c = _mk_compressor(tail_mode="legacy")
        turns = _big_region(n_rounds=120, tool_chars=6_000)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = mock_call.call_args.kwargs["messages"][0]["content"]
        assert "summary input truncated" in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
