"""Unit tests for IAMconfig.py — IAMConfig, ContextAnalyzer, InformationExtractor, SessionManager."""
import os
import sys
import json
import sqlite3
import tempfile
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from IAMconfig import IAMConfig, ContextAnalyzer, InformationExtractor, SessionManager
from IAM import MemoryManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def mm(tmp_db):
    return MemoryManager(db_path=tmp_db)


@pytest.fixture
def config_file(tmp_path):
    return str(tmp_path / "test_config.json")


# ---------------------------------------------------------------------------
# IAMConfig
# ---------------------------------------------------------------------------

class TestIAMConfig:
    def test_load_default_when_no_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(IAMConfig, "CONFIG_FILE", str(tmp_path / "missing.json"))
        cfg = IAMConfig()
        assert cfg.config == IAMConfig.DEFAULT_CONFIG

    def test_load_from_file(self, tmp_path, monkeypatch):
        custom = {"model": "custom", "extra": True}
        p = tmp_path / "config.json"
        p.write_text(json.dumps(custom), encoding="utf-8")
        monkeypatch.setattr(IAMConfig, "CONFIG_FILE", str(p))
        cfg = IAMConfig()
        assert cfg.config["model"] == "custom"
        assert cfg.config["extra"] is True

    def test_save_creates_file(self, tmp_path, monkeypatch):
        p = tmp_path / "out.json"
        monkeypatch.setattr(IAMConfig, "CONFIG_FILE", str(p))
        cfg = IAMConfig()
        cfg.save()
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data == cfg.config

    def test_get_top_level(self):
        cfg = IAMConfig.__new__(IAMConfig)
        cfg.config = {"model": "I.A.M"}
        assert cfg.get("model") == "I.A.M"

    def test_get_nested_dot_notation(self):
        cfg = IAMConfig.__new__(IAMConfig)
        cfg.config = {"personality": {"tone": "coloquial"}}
        assert cfg.get("personality.tone") == "coloquial"

    def test_get_missing_returns_default(self):
        cfg = IAMConfig.__new__(IAMConfig)
        cfg.config = {}
        assert cfg.get("missing.key", "fallback") == "fallback"

    def test_get_deep_missing_returns_default(self):
        cfg = IAMConfig.__new__(IAMConfig)
        cfg.config = {"a": "not_a_dict"}
        assert cfg.get("a.b.c", 42) == 42

    def test_get_returns_none_for_none_value_without_default(self):
        cfg = IAMConfig.__new__(IAMConfig)
        cfg.config = {"key": None}
        assert cfg.get("key", "default") == "default"


# ---------------------------------------------------------------------------
# ContextAnalyzer
# ---------------------------------------------------------------------------

class TestContextAnalyzer:
    def test_analyze_empty_conversation(self, tmp_db, mm):
        analyzer = ContextAnalyzer(db_path=tmp_db)
        analysis = analyzer.analyze_conversation("empty_session")
        assert analysis["total_messages"] == 0
        assert analysis["user_messages"] == 0
        assert analysis["assistant_messages"] == 0
        assert analysis["avg_user_message_length"] == 0
        assert analysis["avg_assistant_message_length"] == 0

    def test_analyze_conversation_with_messages(self, tmp_db, mm):
        mm.save_message("user", "Hello", "s1")
        mm.save_message("assistant", "Hi there!", "s1")
        mm.save_message("user", "How are you?", "s1")
        analyzer = ContextAnalyzer(db_path=tmp_db)
        analysis = analyzer.analyze_conversation("s1")
        assert analysis["total_messages"] == 3
        assert analysis["user_messages"] == 2
        assert analysis["assistant_messages"] == 1
        assert analysis["avg_user_message_length"] > 0
        assert analysis["avg_assistant_message_length"] > 0

    def test_analyze_conversation_avg_lengths(self, tmp_db, mm):
        mm.save_message("user", "ab", "s1")       # len 2
        mm.save_message("user", "abcd", "s1")     # len 4
        analyzer = ContextAnalyzer(db_path=tmp_db)
        analysis = analyzer.analyze_conversation("s1")
        assert analysis["avg_user_message_length"] == 3.0

    def test_get_session_summary(self, tmp_db, mm):
        mm.save_message("user", "hi", "s1")
        mm.save_message("assistant", "hello", "s1")
        analyzer = ContextAnalyzer(db_path=tmp_db)
        summary = analyzer.get_session_summary("s1")
        assert "2 mensagens" in summary
        assert "1 mensagens" in summary or "1 vezes" in summary


# ---------------------------------------------------------------------------
# InformationExtractor
# ---------------------------------------------------------------------------

class TestInformationExtractor:
    @pytest.mark.parametrize("text,info_type,expected", [
        ("meu nome é João", "nome", "João"),
        ("me chame de Maria", "nome", "Maria"),
        ("trabalho com dados", "profissão", "dados"),
        ("moro em São Paulo.", "localização", "São Paulo"),
        ("gosto de programar!", "interesse", "programar"),
    ])
    def test_extract_known_patterns(self, text, info_type, expected):
        result = InformationExtractor.extract_info(text, info_type)
        assert result == expected

    def test_extract_stops_at_separator(self):
        result = InformationExtractor.extract_info("meu nome é Ana, prazer", "nome")
        assert result == "Ana"

    def test_extract_returns_none_for_unknown(self):
        result = InformationExtractor.extract_info("random text", "nome")
        assert result is None

    def test_extract_unknown_info_type(self):
        result = InformationExtractor.extract_info("anything", "unknown_type")
        assert result is None

    def test_case_insensitive_matching(self):
        result = InformationExtractor.extract_info("MEU NOME É Pedro", "nome")
        assert result is not None


# ---------------------------------------------------------------------------
# SessionManager
# ---------------------------------------------------------------------------

class TestSessionManager:
    def test_create_session(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        sid = sm.create_session("Test Session")
        assert sid.startswith("session_")

    def test_create_session_without_name(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        sid = sm.create_session()
        assert sid.startswith("session_")

    def test_list_sessions(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        sm.create_session("First")
        # Insert a second session directly to avoid timestamp collision
        conn = sqlite3.connect(tmp_db)
        conn.execute(
            "INSERT INTO sessions (session_id, summary) VALUES (?, ?)",
            ("session_manual_2", "Second"),
        )
        conn.commit()
        conn.close()
        sessions = sm.list_sessions()
        assert len(sessions) == 2

    def test_list_sessions_empty(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        assert sm.list_sessions() == []

    def test_get_session_messages(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        mm.save_message("user", "hi", "s1")
        mm.save_message("assistant", "hello", "s1")
        messages = sm.get_session_messages("s1")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"

    def test_get_session_messages_empty(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        assert sm.get_session_messages("nonexistent") == []

    def test_export_session_json(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        mm.save_message("user", "test", "s1")
        exported = sm.export_session("s1", "json")
        data = json.loads(exported)
        assert len(data) == 1
        assert data[0]["message"] == "test"

    def test_export_session_txt(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        mm.save_message("user", "hello", "s1")
        exported = sm.export_session("s1", "txt")
        assert "hello" in exported
        assert "Sessão" in exported

    def test_export_session_markdown(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        mm.save_message("user", "md test", "s1")
        exported = sm.export_session("s1", "markdown")
        assert "# Sessão" in exported
        assert "md test" in exported

    def test_export_session_unknown_format(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        mm.save_message("user", "x", "s1")
        exported = sm.export_session("s1", "csv")
        assert exported == ""

    def test_export_empty_session(self, tmp_db, mm):
        sm = SessionManager(db_path=tmp_db)
        exported = sm.export_session("nonexistent", "json")
        data = json.loads(exported)
        assert data == []
