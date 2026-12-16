"""Daemon-owned inference configuration and provider catalogs for v2."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphonse.agent_v2.core.inference import InferenceRouter
from alphonse.agent_v2.core.inference import ModelProfile
from alphonse.agent_v2.core.inference import OpenAICodexProvider
from alphonse.agent_v2.core.inference import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.model_context import catalog_context
from alphonse.agent_v2.core.inference.openai_codex import _resolve_cli
from alphonse.agent_v2.database import connect_database, default_database_path

OPENAI_CODEX_PROVIDER = "openai_codex"
CODEX_DEFAULT_MODEL = "__codex_default__"


@dataclass(frozen=True)
class InferenceSettingsRecord:
    provider_key: str = OPENAI_CODEX_PROVIDER
    model_id: str = ""
    validated_at: str = ""
    cli_version: str = ""
    validation_error: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "provider_key": self.provider_key,
            "model_id": self.model_id,
            "validated_at": self.validated_at,
            "cli_version": self.cli_version,
            "validation_error": self.validation_error,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class ModelOption:
    model_id: str
    display_name: str
    description: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"model_id": self.model_id, "display_name": self.display_name, "description": self.description}


@dataclass(frozen=True)
class InferenceProviderDescriptor:
    provider_key: str
    display_name: str
    description: str

    def list_models(self, *, catalog: dict[str, Any] | None = None) -> tuple[ModelOption, ...]:
        if self.provider_key != OPENAI_CODEX_PROVIDER:
            return ()
        if catalog is None:
            catalog = _read_codex_cache_metadata(_codex_cache_path())
        return tuple(_codex_model_options(catalog))

    def build_router(self, model_id: str) -> InferenceRouter:
        if self.provider_key != OPENAI_CODEX_PROVIDER:
            raise ValueError(f"inference_provider_not_supported: {self.provider_key}")
        model = _normalize_model_id(model_id)
        return InferenceRouter(
            provider=OpenAICodexProvider(
                OpenAICodexProviderConfig(cli_bin=_codex_cli_bin(), require_explicit_model=True)
            ),
            default_profile=ModelProfile(
                provider=OPENAI_CODEX_PROVIDER,
                model=model,
                profile_id="chatgpt-plus-codex",
                supports_tool_calling=False,
                supports_structured_output=False,
                supports_json_mode=True,
                cost_tier="subscription",
                metadata=catalog_context(_read_codex_cache_metadata(_codex_cache_path()), model),
            ),
        )

    def validate(self, model_id: str) -> tuple[str, str]:
        if self.provider_key != OPENAI_CODEX_PROVIDER:
            raise ValueError(f"inference_provider_not_supported: {self.provider_key}")
        model = _normalize_model_id(model_id)
        if not model:
            raise ValueError("inference_model_not_configured")
        provider = OpenAICodexProvider(
            OpenAICodexProviderConfig(
                cli_bin=_codex_cli_bin(),
                timeout_seconds=60.0,
                require_explicit_model=True,
            )
        )
        provider.validate_model(model)
        return _codex_cli_version(), _now_iso()


class SQLiteInferenceSettingsStore:
    """Stores the daemon-wide inference selection, never provider credentials."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._memory_connection: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_connection = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_connection.row_factory = sqlite3.Row
        self._ensure_schema()

    @classmethod
    def default(cls) -> "SQLiteInferenceSettingsStore":
        return cls(_default_db_path())

    def get(self) -> InferenceSettingsRecord:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM v2_inference_settings WHERE settings_id = 1").fetchone()
        if row is None:
            return InferenceSettingsRecord()
        return InferenceSettingsRecord(
            provider_key=str(row["provider_key"]),
            model_id=str(row["model_id"]),
            validated_at=str(row["validated_at"]),
            cli_version=str(row["cli_version"]),
            validation_error=str(row["validation_error"]),
            updated_at=str(row["updated_at"]),
        )

    def save(self, record: InferenceSettingsRecord) -> InferenceSettingsRecord:
        provider = str(record.provider_key or "").strip().lower()
        if provider != OPENAI_CODEX_PROVIDER:
            raise ValueError(f"inference_provider_not_supported: {provider}")
        model = _normalize_model_id(record.model_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO v2_inference_settings
                  (settings_id, provider_key, model_id, validated_at, cli_version, validation_error, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?)
                """,
                (provider, model, record.validated_at, record.cli_version, record.validation_error, _now_iso()),
            )
        return self.get()

    def update_validation_error(self, current: InferenceSettingsRecord, error: str) -> None:
        """Attach diagnostics only to the selection observed by the caller."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE v2_inference_settings
                SET validation_error = ?, updated_at = ?
                WHERE settings_id = 1 AND updated_at = ?
                """,
                (error, _now_iso(), current.updated_at),
            )

    def _connect(self) -> sqlite3.Connection | "_ConnectionProxy":
        if self._memory_connection is not None:
            return _ConnectionProxy(self._memory_connection)
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return connect_database(path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS v2_inference_settings (
                  settings_id INTEGER PRIMARY KEY CHECK (settings_id = 1),
                  provider_key TEXT NOT NULL,
                  model_id TEXT NOT NULL DEFAULT '',
                  validated_at TEXT NOT NULL DEFAULT '',
                  cli_version TEXT NOT NULL DEFAULT '',
                  validation_error TEXT NOT NULL DEFAULT '',
                  updated_at TEXT NOT NULL
                ) STRICT;
                """
            )


def inference_provider_descriptors() -> tuple[InferenceProviderDescriptor, ...]:
    return (
        InferenceProviderDescriptor(
            provider_key=OPENAI_CODEX_PROVIDER,
            display_name="OpenAI Codex",
            description="Uses the signed-in local Codex CLI subscription provider.",
        ),
    )


def get_inference_provider(provider_key: str) -> InferenceProviderDescriptor:
    normalized = str(provider_key or "").strip().lower()
    for descriptor in inference_provider_descriptors():
        if descriptor.provider_key == normalized:
            return descriptor
    raise ValueError(f"inference_provider_not_supported: {normalized}")


def build_inference_router_from_settings(settings: InferenceSettingsRecord) -> InferenceRouter:
    return get_inference_provider(settings.provider_key).build_router(settings.model_id)


def validate_and_save_inference_settings(
    store: SQLiteInferenceSettingsStore,
    *,
    provider_key: str,
    model_id: str,
) -> InferenceSettingsRecord:
    descriptor = get_inference_provider(provider_key)
    try:
        cli_version, validated_at = descriptor.validate(model_id)
    except ValueError as exc:
        # Failed choices never become active, but retaining the diagnostic helps
        # the next configuration screen explain why validation did not succeed.
        current = store.get()
        active_model_failed = _normalize_model_id(model_id) == current.model_id
        error = str(exc)
        transient_access_rejection = error.split(":", 1)[0] in {
            "openai_codex_model_access_rejected",
            "openai_codex_model_unavailable",
        }
        store.save(
            InferenceSettingsRecord(
                provider_key=current.provider_key,
                model_id=current.model_id,
                validated_at=current.validated_at,
                cli_version=current.cli_version,
                validation_error=(
                    error
                    if active_model_failed or not transient_access_rejection
                    else current.validation_error
                ),
            )
        )
        raise
    return store.save(
        InferenceSettingsRecord(
            provider_key=descriptor.provider_key,
            model_id=_normalize_model_id(model_id),
            validated_at=validated_at,
            cli_version=cli_version,
        )
    )


def provider_status(provider_key: str) -> dict[str, Any]:
    descriptor = get_inference_provider(provider_key)
    cache_path = _codex_cache_path()
    metadata = _read_codex_cache_metadata(cache_path)
    catalog_cli_version = str(metadata.get("client_version") or "")
    cli_version = _codex_cli_version()
    catalog_version_number = _version_number(catalog_cli_version)
    runtime_version_number = _version_number(cli_version)
    return {
        "provider_key": descriptor.provider_key,
        "display_name": descriptor.display_name,
        "description": descriptor.description,
        "models": [option.to_dict() for option in descriptor.list_models(catalog=metadata)],
        "catalog_path": str(cache_path),
        "catalog_fetched_at": str(metadata.get("fetched_at") or ""),
        "catalog_cli_version": catalog_cli_version,
        "cli_version": cli_version,
        "cli_path": _codex_cli_bin(),
        "catalog_cli_matches_runtime": (
            catalog_version_number == runtime_version_number
            if catalog_version_number and runtime_version_number
            else None
        ),
    }


def _codex_model_options(metadata: dict[str, Any]) -> list[ModelOption]:
    entries = metadata.get("models")
    if not isinstance(entries, list):
        return []
    options: list[ModelOption] = []
    for entry in entries:
        if not isinstance(entry, dict) or str(entry.get("visibility") or "list") != "list":
            continue
        slug = str(entry.get("slug") or "").strip()
        if not slug:
            continue
        options.append(
            ModelOption(
                model_id=slug,
                display_name=str(entry.get("display_name") or slug).strip() or slug,
                description=str(entry.get("description") or "").strip(),
            )
        )
    return options


def _read_codex_cache_metadata(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _codex_cache_path() -> Path:
    configured = os.getenv("ALPHONSE_V2_CODEX_MODELS_CACHE_PATH")
    if configured:
        return Path(configured).expanduser()
    codex_home = os.getenv("CODEX_HOME")
    return (Path(codex_home).expanduser() if codex_home else Path.home() / ".codex") / "models_cache.json"


def _codex_cli_version() -> str:
    try:
        cli_bin, fallback_path = _resolve_cli(_codex_cli_bin())
        env = None
        if fallback_path:
            env = dict(os.environ)
            env['PATH'] = fallback_path + os.pathsep + env.get('PATH', '')
        completed = subprocess.run([cli_bin, "--version"], capture_output=True, text=True, timeout=5, check=False, env=env)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return ""
    return str(completed.stdout or "").strip() if completed.returncode == 0 else ""


def _codex_cli_bin() -> str:
    configured = str(os.getenv("ALPHONSE_V2_CODEX_CLI_BIN") or "").strip()
    binary = configured or "codex"
    located = shutil.which(binary)
    if located:
        return os.path.abspath(located)
    if configured:
        return configured
    try:
        path, _ = _resolve_cli(binary)
    except ValueError:
        return binary
    return path


def _version_number(value: str) -> str:
    match = re.search(r"\d+\.\d+\.\d+", str(value or ""))
    return match.group(0) if match else ""


def _normalize_model_id(value: str) -> str:
    normalized = str(value or "").strip()
    return "" if normalized == CODEX_DEFAULT_MODEL else normalized


def _default_db_path() -> Path:
    return default_database_path()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _ConnectionProxy:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        return self.conn

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        return False
