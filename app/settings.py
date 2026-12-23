"""Runtime settings: the user's own Gemini API key, held in memory only.

Security contract:
- A key saved through the Settings UI lives ONLY in this process's memory.
  It is never written to disk or to the database, and never logged.
- It is lost on restart (by design). For a durable deployment, set the
  GEMINI_API_KEY environment variable on the server instead.
- The API only ever returns a masked form (bullets + last 4 characters).
"""
import os
import threading


def mask_key(key):
    """Return a masked form that never reveals the full key.

    Short keys reveal nothing at all (last-4 of a 4-char key would be the
    whole key).
    """
    if not key:
        return None
    if len(key) <= 8:
        return "••••••••"
    return "••••" + key[-4:]


class RuntimeSettings:
    """Effective Gemini key = session key (Settings UI) or env var."""

    def __init__(self, env_key=None):
        if env_key is None:
            env_key = os.environ.get("GEMINI_API_KEY") or None
        self._env_key = env_key.strip() if env_key else None
        self._session_key = None
        self._lock = threading.Lock()

    @property
    def effective_key(self):
        with self._lock:
            return self._session_key or self._env_key

    @property
    def key_source(self):
        """'session' (Settings UI), 'env' (GEMINI_API_KEY), or None."""
        with self._lock:
            if self._session_key:
                return "session"
            if self._env_key:
                return "env"
            return None

    @property
    def mode(self):
        return "gemini" if self.effective_key else "local"

    def set_session_key(self, key):
        key = (key or "").strip()
        if not key:
            raise ValueError("api key is empty")
        with self._lock:
            self._session_key = key

    def clear_session_key(self):
        """Remove the session key. An env-var key, if set, takes over again."""
        with self._lock:
            self._session_key = None

    def public_dict(self, database_mode):
        """Safe-to-return view: mode + masked key only, never the key itself."""
        return {
            "mode": self.mode,
            "key_masked": mask_key(self.effective_key),
            "key_source": self.key_source,
            "database": database_mode,
        }
