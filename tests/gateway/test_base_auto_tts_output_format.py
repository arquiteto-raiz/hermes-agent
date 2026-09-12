"""Base-adapter auto-TTS must pass a platform-aware explicit output path.

Regression tests for the cleared-contextvar bug (#57049, #36685): the
post-handler auto-TTS block in ``BasePlatformAdapter._process_message_background``
runs AFTER ``_clear_session_env`` wiped ``HERMES_SESSION_PLATFORM``, so the
TTS tool's contextvar-based ``want_opus`` detection always resolved False on
that path and Opus platforms received MP3 (audio attachment, not a native
voice bubble). The fix passes an explicit output path from
``build_auto_tts_output_path(platform)``, which consults the TTS tool's
``OPUS_VOICE_PLATFORMS`` set — the single source of truth.
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
    _parse_tone_markers,
    build_auto_tts_output_path,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from tools.tts_tool import OPUS_VOICE_PLATFORMS


class _DummyAdapter(BasePlatformAdapter):
    def __init__(self, platform: Platform):
        super().__init__(PlatformConfig(enabled=True, token="fake-token"), platform)
        self.sent = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append({"chat_id": chat_id, "content": content, "reply_to": reply_to})
        return SendResult(success=True, message_id="1")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


def _make_voice_event(platform: Platform) -> MessageEvent:
    return MessageEvent(
        text="Please send the final report when everything is ready.",
        message_type=MessageType.VOICE,
        source=SessionSource(
            platform=platform,
            chat_id="-1001",
            chat_type="group",
        ),
        message_id="voice-1",
    )


def _hold_typing():
    async def hold(*_args, **_kwargs):
        await asyncio.Event().wait()

    return hold


# ---------------------------------------------------------------------------
# build_auto_tts_output_path: OPUS_VOICE_PLATFORMS is the single source of truth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "platform", [Platform.DISCORD, Platform.SLACK, "irc", None]
)
def test_output_path_is_mp3_for_non_opus_platforms(platform):
    path = build_auto_tts_output_path(platform)
    assert path.endswith(".mp3"), path


# ---------------------------------------------------------------------------
# Base-adapter auto-TTS block: explicit output_path, no contextvar reliance
# ---------------------------------------------------------------------------

async def _run_auto_tts(adapter: _DummyAdapter, platform: Platform):
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    long_reply = "x" * 2000  # avoid the telegram caption-collapse path
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result=long_reply))
    event = _make_voice_event(platform)
    requested = []

    def fake_tts(*, text, output_path=None):
        requested.append(output_path)
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"fake audio")
        return json.dumps({"success": True, "file_path": output_path})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts
    ):
        await adapter._process_message_background(
            event, build_session_key(event.source)
        )
    return requested, adapter


@pytest.mark.asyncio
async def test_base_auto_tts_skips_playback_when_tool_reports_failure():
    """A success=False tool result must not deliver a stale/partial file."""
    adapter = _DummyAdapter(Platform.TELEGRAM)
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result="reply text"))
    event = _make_voice_event(Platform.TELEGRAM)

    def fake_tts(*, text, output_path=None):
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"partial")
        return json.dumps({"success": False, "error": "backend exploded"})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts
    ):
        await adapter._process_message_background(
            event, build_session_key(event.source)
        )

    adapter.play_tts.assert_not_awaited()
    # Text reply still goes out.
    assert adapter.sent and adapter.sent[0]["content"] == "reply text"


@pytest.mark.parametrize(
    ("text", "spoken", "display"),
    [
        (
            "Details.\n::speak{Short spoken line.}",
            "Short spoken line.",
            "Details.",
        ),
        (
            "Everything is frozen and the report is complete.\n::speak{Tá tudo fechado.}",
            "",
            "Everything is frozen and the report is complete.",
        ),
        (
            "The final check passed and the report is complete.\n"
            "::speak{Everything passed. The result is ready.}",
            "Everything passed. The result is ready.",
            "The final check passed and the report is complete.",
        ),
        (
            "O relatório está completo e a última checagem passou.\n"
            "::speak{Tá tudo certo. A verificação terminou.}",
            "Tá tudo certo. A verificação terminou.",
            "O relatório está completo e a última checagem passou.",
        ),
        (
            "Il rapporto è completo e l'ultimo controllo è passato.\n"
            "::speak{Tutto a posto. La verifica è finita.}",
            "Tutto a posto. La verifica è finita.",
            "Il rapporto è completo e l'ultimo controllo è passato.",
        ),
        (
            "The final check passed and the report is complete.\n"
            "::speak{The final check passed and the report is complete.}",
            "",
            "The final check passed and the report is complete.",
        ),
        ("::speak{Voice only.}", "Voice only.", ""),
        ("Details.\n::speak{}", "", "Details."),
        ("plain reply", "", "plain reply"),
        (
            "Details.:: speak{Mangled close.}",
            "Mangled close.",
            "Details.",
        ),
    ],
)
def test_voice_marker_contract(text, spoken, display):
    assert BasePlatformAdapter.prepare_tts_text(object(), text) == spoken
    assert BasePlatformAdapter.strip_voice_markers_for_display(text) == display


@pytest.mark.parametrize("user_text", ["Yep.", "Go ahead."])
@pytest.mark.parametrize("spoken", ["Tá tudo fechado.", "Tudo certo.", "Pronto."])
def test_ambiguous_user_language_fails_closed_instead_of_speaking_portuguese(
    user_text, spoken,
):
    adapter = _DummyAdapter(Platform.TELEGRAM)

    assert adapter.prepare_tts_text(
        f"Done.\n::speak{{{spoken}}}", language_reference=user_text,
    ) == ""


def test_ambiguous_user_language_never_defers_to_model_authored_portuguese():
    adapter = _DummyAdapter(Platform.TELEGRAM)

    assert adapter.prepare_tts_text(
        "Tudo está pronto.\n::speak{Tá tudo certo. A verificação terminou.}",
        language_reference="Yep.",
    ) == ""


@pytest.mark.parametrize(
    "markers",
    [
        "::speak{Everything is ready now.}\n"
        "::speak{All checks passed and the result is ready.}",
        "::speak{Everything is ready now.}\n::speak{}",
        "::speak{}\n::speak{Everything is ready now.}",
    ],
)
def test_multiple_spoken_closes_fail_closed(markers):
    adapter = _DummyAdapter(Platform.TELEGRAM)

    assert adapter.prepare_tts_text(
        f"The report is complete.\n{markers}",
        language_reference="Please check the report and tell me when it is ready.",
    ) == ""


def test_stream_display_strips_voice_markers():
    from gateway.stream_consumer import GatewayStreamConsumer

    assert GatewayStreamConsumer._clean_for_display(
        "Details.\n::speak{close}\n::tone{ex=0.5}"
    ) == "Details."


@pytest.mark.parametrize(
    ("partial", "visible"),
    [
        ("::", "Details."),
        ("::spe", "Details."),
        ("::speak{Português", "Details."),
        ("Details. ::", "Details."),
        ("Details. ::speak{Português", "Details."),
        ("Details. ::speak{hidden}", "Details."),
    ],
)
def test_stream_display_withholds_trailing_voice_control(partial, visible):
    from gateway.stream_consumer import GatewayStreamConsumer

    text = partial if partial.startswith("Details.") else f"Details.\n{partial}"
    assert GatewayStreamConsumer._clean_for_display(text) == visible


def test_typed_voice_reply_is_text_first_and_uses_tone_sidecar():
    adapter = _DummyAdapter(Platform.TELEGRAM)
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    adapter.set_message_handler(lambda _event: asyncio.sleep(
        0, result=(
            "The final report is complete.\n"
            "::speak{Everything is ready now.}\n"
            "::tone{ex=0.5|cfg=0.8}"
        )
    ))
    event = _make_voice_event(Platform.TELEGRAM)
    event.message_type = MessageType.TEXT
    requested = []

    def fake_tts(*, text, output_path=None):
        requested.append(output_path)
        assert text == "Everything is ready now."
        assert json.loads(Path(output_path + ".tone.json").read_text()) == {
            "exaggeration": 0.5,
            "cfg_weight": 0.8,
        }
        Path(output_path).write_bytes(b"fake audio")
        return json.dumps({"success": True, "file_path": output_path})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts
    ):
        asyncio.run(adapter._process_message_background(event, build_session_key(event.source)))

    assert adapter.sent == [{
        "chat_id": "-1001",
        "content": "The final report is complete.",
        "reply_to": "voice-1",
    }]
    adapter.play_tts.assert_awaited_once()
    assert adapter.play_tts.await_args.kwargs["reply_to"] == "1"
    assert adapter.play_tts.await_args.kwargs["caption"] is None
    assert requested and not Path(requested[0] + ".tone.json").exists()


def test_auto_tts_uses_user_text_captured_before_prompt_augmentation():
    adapter = _DummyAdapter(Platform.TELEGRAM)
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    event = MessageEvent(
        text="Você pode verificar o relatório e me dizer quando está pronto?",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="-1001", chat_type="group"),
        message_id="voice-2",
    )

    async def handler(mutated_event):
        mutated_event.text = (
            "[IMPORTANT ENGLISH SKILL INSTRUCTIONS WITH THE FINAL CHECK AND REPORT]\n\n"
            + mutated_event.text
        )
        return (
            "O relatório está completo e a última checagem passou.\n"
            "::speak{Tá tudo certo. A verificação terminou.}"
        )

    adapter.set_message_handler(handler)

    def fake_tts(*, text, output_path=None):
        assert text == "Tá tudo certo. A verificação terminou."
        Path(output_path).write_bytes(b"fake audio")
        return json.dumps({"success": True, "file_path": output_path})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts,
    ):
        asyncio.run(adapter._process_message_background(event, build_session_key(event.source)))

    adapter.play_tts.assert_awaited_once()


def test_tone_marker_parser_drops_unknown_keys():
    assert _parse_tone_markers("::tone{ex=0.5|unknown=3}") == {"exaggeration": 0.5}
