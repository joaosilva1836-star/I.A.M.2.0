"""Unit tests for sessionmgr.py — SessionManagerCLI."""
import os
import sys
import json
from unittest.mock import patch, MagicMock
from io import StringIO

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from IAM import MemoryManager
from IAMconfig import SessionManager, ContextAnalyzer, IAMConfig
from sessionmgr import SessionManagerCLI, main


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
def cli(tmp_db, mm, monkeypatch):
    """Return a SessionManagerCLI wired to a temp database."""
    monkeypatch.setattr("sessionmgr.SessionManager.__init__", lambda self: setattr(self, 'db_path', tmp_db))
    monkeypatch.setattr("sessionmgr.ContextAnalyzer.__init__", lambda self: setattr(self, 'db_path', tmp_db))
    monkeypatch.setattr(IAMConfig, "CONFIG_FILE", str(tmp_path / "cfg.json") if hasattr(tmp_path := None, '__fspath__') else "/tmp/_test_cfg.json")

    cli_obj = SessionManagerCLI.__new__(SessionManagerCLI)
    cli_obj.session_manager = SessionManager(db_path=tmp_db)
    cli_obj.analyzer = ContextAnalyzer(db_path=tmp_db)
    cli_obj.config = IAMConfig.__new__(IAMConfig)
    cli_obj.config.config = IAMConfig.DEFAULT_CONFIG
    return cli_obj


@pytest.fixture
def cli_simple(tmp_db, mm):
    """Simpler CLI fixture without monkeypatch complications."""
    cli_obj = SessionManagerCLI.__new__(SessionManagerCLI)
    cli_obj.session_manager = SessionManager(db_path=tmp_db)
    cli_obj.analyzer = ContextAnalyzer(db_path=tmp_db)
    cli_obj.config = IAMConfig.__new__(IAMConfig)
    cli_obj.config.config = IAMConfig.DEFAULT_CONFIG
    return cli_obj


# ---------------------------------------------------------------------------
# SessionManagerCLI.list_sessions
# ---------------------------------------------------------------------------

class TestCLIListSessions:
    def test_list_empty(self, cli_simple, capsys):
        cli_simple.list_sessions()
        out = capsys.readouterr().out
        assert "Nenhuma sessão" in out

    def test_list_with_sessions(self, cli_simple, mm, capsys):
        cli_simple.session_manager.create_session("Test")
        cli_simple.list_sessions()
        out = capsys.readouterr().out
        assert "session_" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.view_session
# ---------------------------------------------------------------------------

class TestCLIViewSession:
    def test_view_existing(self, cli_simple, mm, tmp_db, capsys):
        mm.save_message("user", "hello world", "s1")
        mm.save_message("assistant", "hi back", "s1")
        cli_simple.view_session("s1")
        out = capsys.readouterr().out
        assert "hello world" in out
        assert "hi back" in out
        assert "SESSÃO" in out

    def test_view_empty(self, cli_simple, capsys):
        cli_simple.view_session("nonexistent")
        out = capsys.readouterr().out
        assert "não encontrada" in out or "vazia" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.export_session
# ---------------------------------------------------------------------------

class TestCLIExportSession:
    def test_invalid_format(self, cli_simple, capsys):
        cli_simple.export_session("s1", "csv")
        out = capsys.readouterr().out
        assert "inválido" in out.lower() or "Formato" in out

    def test_export_json(self, cli_simple, mm, tmp_path, capsys, monkeypatch):
        mm.save_message("user", "data", "s1")
        monkeypatch.chdir(tmp_path)
        cli_simple.export_session("s1", "json")
        out = capsys.readouterr().out
        assert "exportada" in out

    def test_export_txt(self, cli_simple, mm, tmp_path, capsys, monkeypatch):
        mm.save_message("user", "txt data", "s1")
        monkeypatch.chdir(tmp_path)
        cli_simple.export_session("s1", "txt")
        out = capsys.readouterr().out
        assert "exportada" in out

    def test_export_markdown(self, cli_simple, mm, tmp_path, capsys, monkeypatch):
        mm.save_message("user", "md data", "s1")
        monkeypatch.chdir(tmp_path)
        cli_simple.export_session("s1", "markdown")
        out = capsys.readouterr().out
        assert "exportada" in out

    def test_export_empty_session(self, cli_simple, tmp_path, capsys, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cli_simple.export_session("nonexistent", "json")
        out = capsys.readouterr().out
        # Either exports an empty list or says not found
        assert "exportada" in out or "não encontrada" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.search_sessions
# ---------------------------------------------------------------------------

class TestCLISearchSessions:
    def test_search_no_results(self, cli_simple, capsys):
        cli_simple.search_sessions("xyz")
        out = capsys.readouterr().out
        assert "Nenhuma mensagem" in out

    def test_search_with_results(self, cli_simple, mm, capsys):
        sid = cli_simple.session_manager.create_session("test")
        mm.save_message("user", "I love Python programming", sid)
        cli_simple.search_sessions("Python")
        out = capsys.readouterr().out
        assert "Python" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.show_config
# ---------------------------------------------------------------------------

class TestCLIShowConfig:
    def test_show_config(self, cli_simple, capsys):
        cli_simple.show_config()
        out = capsys.readouterr().out
        assert "CONFIGURAÇÃO" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.get_stats
# ---------------------------------------------------------------------------

class TestCLIGetStats:
    def test_stats_empty(self, cli_simple, capsys):
        cli_simple.get_stats()
        out = capsys.readouterr().out
        assert "Total de sessões: 0" in out

    def test_stats_with_data(self, cli_simple, mm, capsys):
        sid = cli_simple.session_manager.create_session("s")
        mm.save_message("user", "hi", sid)
        cli_simple.get_stats()
        out = capsys.readouterr().out
        assert "Total de sessões: 1" in out
        assert "Total de mensagens: 1" in out


# ---------------------------------------------------------------------------
# SessionManagerCLI.show_help
# ---------------------------------------------------------------------------

class TestCLIShowHelp:
    def test_show_help(self, cli_simple, capsys):
        cli_simple.show_help()
        out = capsys.readouterr().out
        assert "GERENCIADOR" in out
        assert "list" in out


# ---------------------------------------------------------------------------
# main() entry point
# ---------------------------------------------------------------------------

class TestMain:
    def test_no_args_shows_help(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py"])
        main()
        out = capsys.readouterr().out
        assert "GERENCIADOR" in out or "COMANDOS" in out

    def test_unknown_command(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "foobar"])
        main()
        out = capsys.readouterr().out
        assert "desconhecido" in out.lower() or "GERENCIADOR" in out

    def test_help_command(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "help"])
        main()
        out = capsys.readouterr().out
        assert "GERENCIADOR" in out

    def test_list_command(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "list"])
        main()
        # Should not crash

    def test_view_missing_arg(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "view"])
        main()
        out = capsys.readouterr().out
        assert "Uso" in out or "session_id" in out

    def test_export_missing_arg(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "export"])
        main()
        out = capsys.readouterr().out
        assert "Uso" in out or "session_id" in out

    def test_search_missing_arg(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "search"])
        main()
        out = capsys.readouterr().out
        assert "Uso" in out or "palavra" in out

    def test_config_command(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "config"])
        main()
        # Should not crash

    def test_stats_command(self, capsys, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sessionmgr.py", "stats"])
        main()
        # Should not crash
