"""Block Python network access before test collection; do not inspect credentials."""

import socket
from typing import NoReturn

import pytest

_network_guard = pytest.MonkeyPatch()


def _deny_network(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("Network access is disabled in offline tests")


def pytest_sessionstart(session: pytest.Session) -> None:
    for name in ("connect", "connect_ex", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            _network_guard.setattr(socket.socket, name, _deny_network)
    for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        _network_guard.setattr(socket, name, _deny_network)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    _network_guard.undo()
