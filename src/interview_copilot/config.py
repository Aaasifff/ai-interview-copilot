"""Settings, all read from environment variables (see .env.example)."""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    # "provider:model", for example "ollama:qwen2.5:7b".
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "ollama:qwen2.5:7b"))
    ollama_base_url: str = field(
        default_factory=lambda: _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    # Empty: start the MCP server as a subprocess. Set: connect to it over HTTP.
    mcp_url: str = field(default_factory=lambda: _env("MCP_URL", ""))
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "base.en"))
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")).resolve())

    @property
    def history_db(self) -> Path:
        return self.data_dir / "history.db"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.db"

    def mcp_target(self) -> str | dict:
        """What MCPAdapter should connect to."""
        if self.mcp_url:
            return self.mcp_url
        # Only what the server needs: API keys in this process stay out of it.
        env = {"DATA_DIR": str(self.data_dir), "PYTHONUTF8": "1"}
        return {
            "mcpServers": {
                "interview": {
                    "command": sys.executable,
                    "args": ["-m", "interview_copilot.mcp_server"],
                    "env": env,
                }
            }
        }
