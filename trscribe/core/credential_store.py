"""Per-user storage for LLM provider API keys, readable only by the owner."""

import os
from pathlib import Path
import tempfile
from typing import Annotated

from pydantic import Field, SecretStr
from trscribe.model.options import LLMProvider, ValidatedModel

ApiKeyText = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.\-]{8,512}$")]

ENV_VARS = {
    LLMProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
    LLMProvider.OPENAI: "OPENAI_API_KEY",
}


class StoredCredentials(ValidatedModel):
    keys: dict[LLMProvider, ApiKeyText] = Field(default_factory=dict)


def credentials_path() -> Path:
    """Locate the credentials file next to presets in the XDG config directory."""
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "trscribe" / "credentials.json"


def load_credentials() -> StoredCredentials:
    """Load validated saved keys, returning an empty collection on first use."""
    path = credentials_path()
    if not path.exists():
        return StoredCredentials()
    return StoredCredentials.model_validate_json(path.read_text(encoding="utf-8"))


def _write(credentials: StoredCredentials):
    """Atomically write credentials with owner-only (0600) permissions."""
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        # NamedTemporaryFile creates the file with mode 0600.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(credentials.model_dump_json(indent=2) + "\n")
        os.chmod(temporary, 0o600)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_api_key(provider: LLMProvider, api_key: SecretStr | str) -> Path:
    """Validate and save a provider's API key, replacing any earlier one."""
    value = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
    current = load_credentials()
    _write(StoredCredentials(keys={**current.keys, LLMProvider(provider): value.strip()}))
    return credentials_path()


def remove_api_key(provider: LLMProvider) -> bool:
    """Delete a saved key; return whether one was present."""
    current = load_credentials()
    if provider not in current.keys:
        return False
    _write(StoredCredentials(keys={k: v for k, v in current.keys.items() if k != provider}))
    return True


def mask(api_key: str) -> str:
    """Show only the last four characters of a key."""
    return "*" * 8 + api_key[-4:]


def resolve_api_key(provider: LLMProvider, explicit: SecretStr | None = None) -> SecretStr | None:
    """Pick a key in order: explicit argument, environment variable, saved key; None lets the SDK decide."""
    if explicit is not None:
        return explicit
    env = os.environ.get(ENV_VARS[provider])

    if env:
        return SecretStr(env)
    saved = load_credentials().keys.get(provider)

    return SecretStr(saved) if saved else None
