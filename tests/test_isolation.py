import subprocess
import sys
from pathlib import Path


def test_imports_with_network_blocked_and_synthetic_credentials() -> None:
    code = """
import socket

def blocked(*args, **kwargs):
    raise AssertionError("unexpected network access during imports")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.getaddrinfo = blocked
import enterprise_rag.api
import enterprise_rag.ui
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.config import Settings
service = KnowledgeBase(Settings())
assert service.settings.mode == "offline"
print("offline imports passed")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[1],
        timeout=60,
        env={"PATH": str(Path(sys.executable).parent), "RAG_CHAT_API_KEY": "synthetic-do-not-read"},
    )
    assert result.returncode == 0, result.stderr
    assert "offline imports passed" in result.stdout
