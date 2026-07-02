"""Unit tests for IAM.py — MemoryManager, handle_special_commands, stream_ollama."""
import os
import sqlite3
import json
import tempfile
from unittest.mock import patch, MagicMock

import pytest

# Ensure imports resolve from the project root
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from IAM import MemoryManager, handle_special_commands, stream_ollama, ASSISTANT_NAME


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    """Return a path to a temporary database file."""
    return str(tmp_path / "test_memory.db")


@pytest.fixture
def mm(tmp_db):
    """Return a MemoryManager backed by a temporary database."""
    return MemoryManager(db_path=tmp_db)


# ---------------------------------------------------------------------------
# MemoryManager — init_db
# ---------------------------------------------------------------------------

class TestMemoryManagerInit:
    def test_creates_tables(self, mm, tmp_db):
        conn = sqlite3.connect(tmp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        conn.close()
        assert "chat_history" in tables
        assert "long_term_memory" in tables
        assert "user_context" in tables
        assert "sessions" in tables

    def test_idempotent(self, tmp_db):
        mm1 = MemoryManager(db_path=tmp_db)
        mm2 = MemoryManager(db_path=tmp_db)
        conn = sqlite3.connect(tmp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        conn.close()
        assert len(tables) >= 4


# ---------------------------------------------------------------------------
# MemoryManager — chat history
# ---------------------------------------------------------------------------

class TestChatHistory:
    def test_save_and_get_message(self, mm):
        mm.save_message("user", "Hello", "s1")
        mm.save_message("assistant", "Hi there", "s1")
        history = mm.get_chat_history(limit=10, session_id="s1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["message"] == "Hello"
        assert history[1]["role"] == "assistant"

    def test_get_chat_history_respects_limit(self, mm):
        for i in range(10):
            mm.save_message("user", f"msg{i}", "s1")
        history = mm.get_chat_history(limit=3, session_id="s1")
        assert len(history) == 3

    def test_get_chat_history_filters_session(self, mm):
        mm.save_message("user", "a", "s1")
        mm.save_message("user", "b", "s2")
        assert len(mm.get_chat_history(limit=100, session_id="s1")) == 1
        assert len(mm.get_chat_history(limit=100, session_id="s2")) == 1

    def test_get_chat_history_default_session(self, mm):
        mm.save_message("user", "hi")
        history = mm.get_chat_history()
        assert len(history) == 1

    def test_get_recent_context(self, mm):
        mm.save_message("user", "what is life?", "s1")
        mm.save_message("assistant", "42", "s1")
        ctx = mm.get_recent_context(limit=5, session_id="s1")
        assert "what is life?" in ctx
        assert "42" in ctx

    def test_get_recent_context_empty(self, mm):
        ctx = mm.get_recent_context(limit=5, session_id="empty")
        assert ctx == ""

    def test_clear_chat_history(self, mm):
        mm.save_message("user", "hi", "s1")
        mm.save_message("user", "hi", "s2")
        mm.clear_chat_history("s1")
        assert len(mm.get_chat_history(limit=100, session_id="s1")) == 0
        assert len(mm.get_chat_history(limit=100, session_id="s2")) == 1


# ---------------------------------------------------------------------------
# MemoryManager — long-term memory (facts)
# ---------------------------------------------------------------------------

class TestFacts:
    def test_save_and_get_fact(self, mm):
        mm.save_fact("name", "João")
        assert mm.get_fact("name") == "João"

    def test_update_existing_fact(self, mm):
        mm.save_fact("city", "Lisbon")
        mm.save_fact("city", "Porto")
        assert mm.get_fact("city") == "Porto"

    def test_get_nonexistent_fact(self, mm):
        assert mm.get_fact("missing") is None

    def test_get_all_facts(self, mm):
        mm.save_fact("a", "1")
        mm.save_fact("b", "2")
        facts = mm.get_all_facts()
        assert facts == {"a": "1", "b": "2"}

    def test_get_all_facts_empty(self, mm):
        assert mm.get_all_facts() == {}


# ---------------------------------------------------------------------------
# MemoryManager — user context
# ---------------------------------------------------------------------------

class TestUserContext:
    def test_save_and_get_user_context(self, mm):
        mm.save_user_context("lang", "pt-BR")
        assert mm.get_user_context("lang") == "pt-BR"

    def test_update_existing_user_context(self, mm):
        mm.save_user_context("theme", "dark")
        mm.save_user_context("theme", "light")
        assert mm.get_user_context("theme") == "light"

    def test_get_nonexistent_user_context(self, mm):
        assert mm.get_user_context("nope") is None

    def test_get_all_user_context(self, mm):
        mm.save_user_context("x", "1")
        mm.save_user_context("y", "2")
        ctx = mm.get_all_user_context()
        assert ctx == {"x": "1", "y": "2"}

    def test_get_all_user_context_empty(self, mm):
        assert mm.get_all_user_context() == {}


# ---------------------------------------------------------------------------
# MemoryManager — clear_all_memory
# ---------------------------------------------------------------------------

class TestClearAllMemory:
    def test_clears_everything(self, mm):
        mm.save_message("user", "hi", "s1")
        mm.save_fact("a", "1")
        mm.save_user_context("x", "y")
        mm.clear_all_memory()
        assert mm.get_chat_history(limit=100, session_id="s1") == []
        assert mm.get_all_facts() == {}
        assert mm.get_all_user_context() == {}


# ---------------------------------------------------------------------------
# handle_special_commands
# ---------------------------------------------------------------------------

class TestHandleSpecialCommands:
    def test_lembrar_saves_fact(self, mm, capsys):
        result = handle_special_commands("!lembrar nome João", mm, "s1")
        assert result is True
        assert mm.get_fact("nome") == "João"
        out = capsys.readouterr().out
        assert "Lembrado" in out

    def test_lembrar_insufficient_parts(self, mm):
        result = handle_special_commands("!lembrar only", mm)
        # Not enough parts — should return None (falsy)
        assert not result

    def test_memorizar_saves_context(self, mm, capsys):
        result = handle_special_commands("!memorizar lang pt-BR", mm, "s1")
        assert result is True
        assert mm.get_user_context("lang") == "pt-BR"

    def test_memorizar_insufficient_parts(self, mm):
        result = handle_special_commands("!memorizar only", mm)
        assert not result

    def test_fatos_displays_facts(self, mm, capsys):
        mm.save_fact("a", "1")
        result = handle_special_commands("!fatos", mm)
        assert result is True
        out = capsys.readouterr().out
        assert "a" in out and "1" in out

    def test_fatos_empty(self, mm, capsys):
        handle_special_commands("!fatos", mm)
        out = capsys.readouterr().out
        assert "Nenhum fato" in out

    def test_contexto_displays_context(self, mm, capsys):
        mm.save_user_context("x", "y")
        handle_special_commands("!contexto", mm)
        out = capsys.readouterr().out
        assert "x" in out and "y" in out

    def test_contexto_empty(self, mm, capsys):
        handle_special_commands("!contexto", mm)
        out = capsys.readouterr().out
        assert "Nenhum contexto" in out

    def test_historico_displays(self, mm, capsys):
        mm.save_message("user", "hello", "s1")
        handle_special_commands("!histórico", mm, "s1")
        out = capsys.readouterr().out
        assert "hello" in out

    def test_historico_empty(self, mm, capsys):
        handle_special_commands("!histórico", mm, "empty")
        out = capsys.readouterr().out
        assert "vazio" in out

    def test_limpar_confirmed(self, mm, capsys):
        mm.save_message("user", "hi", "s1")
        with patch("builtins.input", return_value="s"):
            handle_special_commands("!limpar", mm, "s1")
        assert mm.get_chat_history(limit=100, session_id="s1") == []

    def test_limpar_cancelled(self, mm):
        mm.save_message("user", "hi", "s1")
        with patch("builtins.input", return_value="n"):
            handle_special_commands("!limpar", mm, "s1")
        assert len(mm.get_chat_history(limit=100, session_id="s1")) == 1

    def test_ajuda_output(self, mm, capsys):
        result = handle_special_commands("!ajuda", mm)
        assert result is True
        out = capsys.readouterr().out
        assert "Comandos" in out

    def test_unknown_command(self, mm):
        result = handle_special_commands("hello world", mm)
        assert result is False


# ---------------------------------------------------------------------------
# stream_ollama (network call mocked)
# ---------------------------------------------------------------------------

class TestStreamOllama:
    def _fake_response_lines(self, tokens):
        """Build mock iter_lines output."""
        lines = []
        for t in tokens:
            lines.append(json.dumps({"response": t}).encode("utf-8"))
        return lines

    def test_returns_concatenated_response(self, mm, capsys):
        fake_resp = MagicMock()
        fake_resp.iter_lines.return_value = self._fake_response_lines(["Hello", " world"])

        with patch("IAM.requests.post", return_value=fake_resp):
            result = stream_ollama("hi", mm, "s1")

        assert result == "Hello world"
        out = capsys.readouterr().out
        assert "Hello world" in out

    def test_saves_assistant_message(self, mm):
        fake_resp = MagicMock()
        fake_resp.iter_lines.return_value = self._fake_response_lines(["reply"])

        with patch("IAM.requests.post", return_value=fake_resp):
            stream_ollama("hi", mm, "s1")

        history = mm.get_chat_history(limit=100, session_id="s1")
        assert any(m["role"] == "assistant" and m["message"] == "reply" for m in history)

    def test_includes_context_in_prompt(self, mm):
        mm.save_user_context("name", "João")
        mm.save_fact("hobby", "coding")
        mm.save_message("user", "previous msg", "s1")

        fake_resp = MagicMock()
        fake_resp.iter_lines.return_value = self._fake_response_lines(["ok"])

        with patch("IAM.requests.post", return_value=fake_resp) as mock_post:
            stream_ollama("test", mm, "s1")

        called_json = mock_post.call_args[1]["json"]
        prompt = called_json["prompt"]
        assert "João" in prompt
        assert "coding" in prompt
        assert "previous msg" in prompt

    def test_handles_json_decode_error_gracefully(self, mm, capsys):
        fake_resp = MagicMock()
        fake_resp.iter_lines.return_value = [b"not json", b'{"response": "ok"}']

        with patch("IAM.requests.post", return_value=fake_resp):
            result = stream_ollama("hi", mm, "s1")

        assert result == "ok"

    def test_handles_exception_during_streaming(self, mm, capsys):
        fake_resp = MagicMock()
        fake_resp.iter_lines.side_effect = Exception("network error")

        with patch("IAM.requests.post", return_value=fake_resp):
            result = stream_ollama("hi", mm, "s1")

        assert result == ""
        out = capsys.readouterr().out
        assert "Erro" in out
