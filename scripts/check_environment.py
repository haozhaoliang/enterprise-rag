"""Print local interpreter/package metadata without reading configuration or credentials."""

import json
import platform
import sys
from importlib.metadata import version

PACKAGES = (
    "enterprise-rag",
    "numpy",
    "faiss-cpu",
    "pypdf",
    "pydantic",
    "fastapi",
    "uvicorn",
    "httpx",
    "pytest",
    "ruff",
    "mypy",
)


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "os": platform.system(),
                "macos": platform.mac_ver()[0],
                "machine": platform.machine(),
                "isolated_venv": sys.prefix != sys.base_prefix,
                "packages": {name: version(name) for name in PACKAGES},
            },
            indent=2,
        )
    )
