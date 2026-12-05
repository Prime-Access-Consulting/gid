"""
This script processes images, generating short and long descriptions via the OpenAI API.
It can process either a single image or a folder of images.

Single image mode:
  Outputs short and long descriptions directly to standard output.

Folder mode:
  Processes images in a specified folder, storing results in an Excel workbook, and
  optionally copying them into a 'Described' subfolder.

  The workbook has six columns:
    1) OriginalFilename
    2) ShortDescription
    3) LongDescription
    4) Context
    5) Composite
    6) SHA1

Features:
  - SHA-1-based checks for previously processed images
  - Reviewers edit the workbook in Excel; edited rows are kept, unusable ones are regenerated
  - Optional no-copy behavior via --no-copy
  - Control temperature and max tokens via CLI flags
  - Preserves alphabetical order of files as typically seen in Explorer/Finder
  - Shows simple progress '1 of N'
"""

import sys
import os
import re
import io
import math
import base64
import shutil
import hashlib
import argparse
import logging
import json
import csv
import copy
import tempfile
import secrets
import time
import uuid
import webbrowser
import zipfile
import zlib
import xml.etree.ElementTree as ET
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from xml.sax.saxutils import escape as xml_escape
from typing import Tuple, List, Dict, Optional, Any, Set
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, BoundedSemaphore

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

if Image is not None:
    # GID only opens the user's own local files, and museum scans can be very large,
    # so Pillow's decompression-bomb guard would only get in the way.
    Image.MAX_IMAGE_PIXELS = None

try:
    import pillow_heif
except ImportError:
    pillow_heif = None
else:
    # Lets Pillow open HEIC photos, the iPhone camera default. libheif turns the pixels
    # upright as it decodes and resets the EXIF orientation to match, so nothing is turned twice.
    pillow_heif.register_heif_opener()

# Configure logging - simple output with just the message
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger('gid')

# OpenAI SDK and HTTP client loggers. Newer SDKs send requests through httpx2, which logs
# under its own name. Only warnings and errors are shown unless --verbose is given.
HTTP_LOGGERS = ("openai", "httpx", "httpx2")
for http_logger in HTTP_LOGGERS:
    logging.getLogger(http_logger).setLevel(logging.WARNING)

# Per-image notes about how a file was prepared for upload; shown with --verbose.
upload_logger = logging.getLogger("gid.upload")
upload_logger.setLevel(logging.WARNING)

# HEIC/HEIF photos need the pillow-heif package. They are converted to JPEG for upload, and
# their copies in the Described folder are JPEGs, because many computers cannot open HEIC.
HEIF_EXTENSIONS = (".heic", ".heif")

# Valid image extensions
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp") + HEIF_EXTENSIONS

# Formats the Responses API accepts as they are, keyed by Pillow's format name.
# MPO is the multi-picture JPEG that phone cameras write; its bytes are a valid JPEG.
# Anything else (BMP, TIFF) is converted before upload.
API_IMAGE_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif"
}
# Formats that can hold several frames, of which the API reads only a still.
MULTI_FRAME_FORMATS = ("GIF", "WEBP", "PNG")
# EXIF orientation values that turn the frame a quarter turn, swapping width and height.
EXIF_ORIENTATION_TAG = 0x0112
EXIF_QUARTER_TURN_ORIENTATIONS = (5, 6, 7, 8)
# Largest image sent to the model, in megapixels. Bigger images are resampled down to
# this size as a whole frame. See FileHelper.prepare_image for why.
DEFAULT_MAX_IMAGE_MEGAPIXELS = 16.0
# Only this many images are decoded and redrawn at once, to bound memory in large batches.
IMAGE_REDRAW_SLOTS = BoundedSemaphore(2)

DEFAULT_MODEL = "gpt-6.2-sol"
# Models accept different subsets: gpt-6.2-sol takes low through max but rejects none.
REASONING_EFFORT_VALUES = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "medium"
RECURSE_SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    "described",
    "env",
    "node_modules",
    "venv"
}


class UnsupportedModelParameterError(ValueError):
    """Raised when the selected model rejects a requested API parameter."""


class ResponseIncompleteError(ValueError):
    """Raised when the model stopped before finishing its response."""


class ChatGPTError(ValueError):
    """A ChatGPT connection or plan problem that should stop the run."""

    @classmethod
    def request_failed(cls, code, message, *, status=None, request_id=None):
        details = [str(value) for value in (status, code, request_id) if value]
        diagnostic = f" ({', '.join(details)})" if details else ""
        if code == "subscription_sharing_usage_limit_exceeded" or status == 429:
            recovery = f"Review your plan limits at {ChatGPTLogin.USAGE} and rerun GID when usage is available."
        elif status == 401 or code == "subscription_sharing_invalid_user":
            recovery = "Run python gid.py --login to reconnect the selected account."
        elif status == 403 or code == "subscription_sharing_user_not_eligible":
            recovery = "Check whether the selected account or workspace permits ChatGPT plan usage in GID."
        elif status == 503 or code in ("subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"):
            recovery = "Your login is saved. Try again later."
        else:
            recovery = ""
        return cls(f"ChatGPT request failed{diagnostic}. {message} {recovery}".strip())


class ChatGPTSignInRequired(ChatGPTError):
    """The user must authorize a session in their browser."""


def plan_model_unavailable(code, param):
    """Only a model-specific rejection permits trying another model on the same plan."""
    return code in ("model_not_found", "model_not_available", "model_access_denied", "unsupported_model", "model_not_supported") or (
        param == "model" and code == "subscription_sharing_unsupported_capability"
    )


class ChatGPTLogin:
    """A local public OAuth client. Registrations and rotating tokens stay on this device."""

    ISSUER = "https://auth.openai.com"
    RESOURCE = "https://api.openai.com/v1"
    USAGE = "https://chatgpt.com/settings/usage"
    PLAN_SCOPE = "chatgpt.tokens.use.direct"
    NEW_CLIENT = "dynamic_agent_client"
    INVALID_REFRESH = {
        "invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
        "refresh_token_invalidated", "refresh_token_reused"
    }

    def __init__(self):
        self.path = Path(Config.user_config_dir()) / "chatgpt.session"

    def read(self):
        try:
            data = self.path.read_bytes()
            if os.name == "nt":
                import win32crypt
                _, data = win32crypt.CryptUnprotectData(data, None, None, None, 1)
            state = json.loads(data)
            if not isinstance(state["profiles"], dict) or not state["host"]:
                raise ValueError()
            return state
        except FileNotFoundError:
            return {"host": uuid.uuid4().urn, "profiles": {}, "active": None}
        except Exception as exc:
            raise ChatGPTError(f"Cannot read your protected GID sign-in file at {self.path}.") from exc

    def save(self, state):
        # mkstemp creates a private file on Unix. DPAPI binds its contents to the Windows user.
        data = json.dumps(state).encode("utf-8")
        if os.name == "nt":
            import win32crypt
            data = win32crypt.CryptProtectData(data, "GID ChatGPT session", None, None, None, 1)
        fd, name = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    @contextmanager
    def locked(self):
        from filelock import FileLock, Timeout
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with FileLock(str(self.path) + ".lock", timeout=30):
                yield
        except Timeout as exc:
            raise ChatGPTError("Another GID process is updating your ChatGPT sign-in. Try again shortly.") from exc

    @classmethod
    def browser_code(cls, profile, host, verifier, nonce):
        state = secrets.token_urlsafe(32)
        launch_path = "/continue/" + secrets.token_urlsafe(24)
        result = {}

        class Callback(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # Callback URLs contain one-time credentials.

            def do_GET(self):
                url = urlsplit(self.path)
                status, message = 404, "Unknown GID sign-in page."
                if self.headers.get("Host") != address:
                    status, message = 400, "Invalid GID callback host."
                elif url.path == launch_path:
                    self.send_response(302)
                    self.send_header("Location", authorize_url)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.end_headers()
                    return
                elif url.path == "/auth/callback":
                    values = parse_qs(url.query)
                    if values.get("state") == [state]:
                        result.update(values)
                        status, message = 200, "Return to GID in your terminal to finish signing in."
                    else:
                        status, message = 400, "This callback does not match the pending GID sign-in."
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(message.encode())

            def setup(self):
                self.request.settimeout(5)
                super().setup()

        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            address = f"127.0.0.1:{server.server_port}"
            redirect_uri = f"http://{address}/auth/callback"
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            params = {
                "client_id": profile.get("client_id", cls.NEW_CLIENT), "ext_agent_host_id": host,
                "response_type": "code", "redirect_uri": redirect_uri, "resource": cls.RESOURCE,
                "scope": f"openid profile email offline_access resource.invoke {cls.PLAN_SCOPE}",
                "state": state, "nonce": nonce, "code_challenge_method": "S256",
                "code_challenge": challenge.rstrip(b"=").decode()
            }
            if "client_id" not in profile:
                params["agent_name_hint"] = "GID"
            else:
                tokens = profile.get("tokens", {})
                if tokens.get("id_token"):
                    params["id_token_hint"] = tokens["id_token"]
                if profile.get("email"):
                    params["login_hint"] = profile["email"]
                if tokens and cls.PLAN_SCOPE not in tokens["scopes"]:
                    params["prompt"] = "consent"
            authorize_url = cls.ISSUER + "/api/accounts/authorize?" + urlencode(params)
            launch_url = f"http://{address}{launch_path}"
            print("Continue with ChatGPT in your browser. If it does not open, visit this link "
                  f"on this computer:\n{launch_url}", file=sys.stderr)
            webbrowser.open(launch_url)
            deadline = time.monotonic() + 300
            server.timeout = 1
            while not result and time.monotonic() < deadline:
                server.handle_request()
        if not result:
            raise ChatGPTError("ChatGPT sign-in timed out. Run --login to try again.")
        if "error" in result:
            raise ChatGPTError("ChatGPT did not authorize this sign-in. Run --login to try again.")
        client_ids = result.get("client_id", [profile.get("client_id")])
        codes = result.get("code", [])
        if (len(codes) != 1 or len(client_ids) != 1 or not client_ids[0]
                or client_ids[0] == cls.NEW_CLIENT or profile.get("client_id", client_ids[0]) != client_ids[0]):
            raise ChatGPTError("ChatGPT returned an incomplete or mismatched registration. Run --login again.")
        return client_ids[0], codes[0], redirect_uri

    @classmethod
    def verify_identity(cls, encoded_token, client_id, nonce):
        import jwt
        try:
            jwks = jwt.PyJWKClient(cls.ISSUER + "/.well-known/jwks.json", timeout=10)
            key = jwks.get_signing_key_from_jwt(encoded_token)
            claims = jwt.decode(encoded_token, key.key, algorithms=["RS256"], issuer=cls.ISSUER,
                                audience=client_id, options={"require": ["sub", "exp", "iat", "nonce"]})
            if (claims["nonce"] != nonce or not claims["sub"]
                    or claims.get("azp", client_id) != client_id
                    or (isinstance(claims["aud"], list) and len(claims["aud"]) > 1 and "azp" not in claims)):
                raise ValueError()
            return claims
        except (ValueError, TypeError, jwt.PyJWTError) as exc:
            raise ChatGPTError("GID could not verify the identity returned by ChatGPT. Run --login again.") from exc

    def exchange(self, state, profile, **grant):
        import httpx
        try:
            response = httpx.post(self.ISSUER + "/api/accounts/oauth/token", timeout=20, data={
                "client_id": profile["client_id"], "resource": self.RESOURCE, **grant
            })
            if not response.is_success:
                code = response.json().get("error")
                if isinstance(code, dict):
                    code = code.get("code")
                if grant["grant_type"] == "refresh_token" and code in self.INVALID_REFRESH:
                    profile.pop("tokens", None)
                    self.save(state)
                    raise ChatGPTSignInRequired("Your ChatGPT session expired. Run python gid.py --login.")
                raise ChatGPTError(f"ChatGPT token exchange failed (HTTP {response.status_code}). "
                                   "Run --login again if authorization has expired.")
            raw = response.json()
            previous = profile.get("tokens", {}) if grant["grant_type"] == "refresh_token" else {}
            scopes = raw["scope"].split() if "scope" in raw else previous.get("scopes", [])
            if not raw["access_token"] or raw["token_type"].lower() != "bearer" or int(raw["expires_in"]) < 1:
                raise ValueError()
            return {
                "access_token": raw["access_token"],
                "refresh_token": raw.get("refresh_token") or previous.get("refresh_token"),
                "expires_at": time.time() + int(raw["expires_in"]), "scopes": scopes,
                "id_token": raw.get("id_token") or previous.get("id_token")
            }
        except ChatGPTError:
            raise
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ChatGPTError("Could not exchange credentials with OpenAI. Check your connection and try again.") from exc

    def login(self, name):
        with self.locked():
            state = self.read()
            name = name or state["active"] or "default"
            profile = state["profiles"].setdefault(name, {})
            self.save(state)  # Keep the host ID stable even if the browser flow is interrupted.
            verifier, nonce = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
            client_id, code, redirect = self.browser_code(profile, state["host"], verifier, nonce)
            if any(p.get("client_id") == client_id for n, p in state["profiles"].items() if n != name):
                raise ChatGPTError("That registration already belongs to a different GID profile.")
            profile["client_id"] = client_id
            self.save(state)  # An expired code can be retried with this issued client ID.
            tokens = self.exchange(state, profile, grant_type="authorization_code", code=code,
                                   code_verifier=verifier, redirect_uri=redirect)
            claims = self.verify_identity(tokens["id_token"], client_id, nonce)
            if profile.get("subject", claims["sub"]) != claims["sub"]:
                raise ChatGPTError("The account returned by ChatGPT differs from this saved registration.")
            profile.update(subject=claims["sub"], email=claims.get("email", ""), tokens=tokens)
            state["active"] = name
            self.save(state)
            if self.PLAN_SCOPE not in tokens["scopes"]:
                raise ChatGPTError("Signed in, but ChatGPT plan usage is disabled. Run --login to enable it.")
            print(f"Using the ChatGPT plan for {name} ({profile['email'] or 'verified account'}). "
                  f"Manage usage at {self.USAGE}.", file=sys.stderr)

    def logout(self):
        import httpx
        with self.locked():
            state = self.read()
            profile = state["profiles"].get(state["active"], {})
            tokens = profile.pop("tokens", None)
            if not tokens:
                print("GID is already signed out of ChatGPT.")
                return
            confirmed = False
            if tokens.get("refresh_token"):
                try:
                    discovery = httpx.get(self.ISSUER + "/.well-known/openid-configuration", timeout=10)
                    discovery.raise_for_status()
                    endpoint = discovery.json()["revocation_endpoint"]
                    if urlsplit(endpoint)[:2] != ("https", "auth.openai.com"):
                        raise ValueError()
                    for attempt in range(2):
                        try:
                            response = httpx.post(endpoint, timeout=10, data={
                                "client_id": profile["client_id"], "token": tokens["refresh_token"],
                                "token_type_hint": "refresh_token"
                            })
                            confirmed = response.status_code == 200
                            if response.status_code < 500:
                                break
                        except httpx.RequestError:
                            pass
                        if attempt == 0:
                            time.sleep(1)
                except (httpx.HTTPError, KeyError, TypeError, ValueError):
                    pass
            self.save(state)
            print("Signed out of ChatGPT on this device.")
            if not confirmed:
                print("Remote revocation was unconfirmed. You can disconnect GID in ChatGPT Settings.", file=sys.stderr)

    def access_token(self, name):
        state = self.read()
        tokens = state["profiles"].get(name, {}).get("tokens") or {}
        if (state["active"] == name and self.PLAN_SCOPE in tokens.get("scopes", [])
                and tokens.get("expires_at", 0) > time.time() + 60):
            return tokens["access_token"]
        # Another process may already have rotated the token while we waited.
        with self.locked():
            state = self.read()
            profile = state["profiles"].get(name, {})
            tokens = profile.get("tokens")
            if state["active"] != name or not tokens:
                raise ChatGPTSignInRequired("ChatGPT sign-in changed or expired. Run --login before continuing.")
            if self.PLAN_SCOPE not in tokens["scopes"]:
                raise ChatGPTSignInRequired("ChatGPT plan usage is disabled. Run --login to enable it.")
            if tokens["expires_at"] <= time.time() + 60:
                if not tokens["refresh_token"]:
                    raise ChatGPTSignInRequired("Your ChatGPT session needs renewal. Run --login.")
                tokens = self.exchange(state, profile, grant_type="refresh_token", refresh_token=tokens["refresh_token"])
                profile["tokens"] = tokens
                self.save(state)
                if self.PLAN_SCOPE not in tokens["scopes"]:
                    raise ChatGPTSignInRequired("ChatGPT plan permission has changed. Run --login.")
            return tokens["access_token"]


# Smart punctuation is normalized to ASCII in workbook text and in generated filenames.
SMART_PUNCTUATION_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201A": "'",
    "\u201B": "'",
    "\u201C": '"',
    "\u201D": '"',
    "\u201E": '"',
    "\u201F": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u00A0": " "
})


def render_prompt_template(
    template: str,
    short_description_max_words: int,
    context: Optional[str] = None,
    extra: Optional[Dict[str, str]] = None
) -> str:
    """Render supported config prompt placeholders."""
    rendered = template.replace(
        "{short_description_max_words}",
        str(short_description_max_words)
    )
    if context is not None:
        rendered = rendered.replace("{context}", context)
    for key, value in (extra or {}).items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


class Config:
    """Class to handle configuration from config.json, environment variables, and CLI args."""

    DEFAULT_CONFIG: Dict[str, Any] = {
        "api": {
            "model": DEFAULT_MODEL
        },
        "parameters": {
            "temperature": 1.0,
            "max_tokens": 4000,
            "reasoning_effort": DEFAULT_REASONING_EFFORT
        },
        "processing": {
            "no_copy": False,
            "no_composites": True,
            "max_workers": 0,
            "max_image_megapixels": DEFAULT_MAX_IMAGE_MEGAPIXELS,
            "verbose": False
        },
        "output": {
            "output_folder_name": "Described",
            "workbook_filename": "descriptions.xlsx"
        },
        "prompt": {
            "system_prompt": "default",
            "instructions_prompt": "instructions",
            "single_image_prompt": "Describe the following image using the required SHORT/LONG output format.",
            "composite_image_prompt": (
                "Describe the following images together as a single composite using the required "
                "SHORT/LONG output format."
            ),
            "context_template": (
                "Additional image facts provided by the user (treat as true and naturally incorporate that "
                "knowledge if helpful or necessary to inform the description): {context}"
            ),
            "orientation_template": "Frame orientation, measured from the image file: {orientation}.",
            "format_retry_prompt": (
                "Your previous response was rejected because it {problems}. The rejected response was:\n\n"
                "{previous_response}\n\n"
                "Describe the image or images again, following the required SHORT/LONG output format exactly."
            ),
            "short_retry_prompt": (
                "The short description below was rejected because it {problems}. Rewrite it as a complete, "
                "self-contained phrase of no more than {short_description_max_words} words that names the main "
                "subject. Keep the original meaning, and use the long description only to decide what matters "
                "most. Do not use quotation marks of any kind or the characters \\ / : * ? \" < > |. Do not end "
                "with punctuation, an article, a preposition, a conjunction, or a possessive. Reply with exactly "
                "one line in the form: SHORT: <short description>\n\n"
                "Rejected short description: {short_description}\n\n"
                "Long description: {long_description}"
            ),
            "short_description_max_words": 10
        }
    }
    SAMPLE_CONFIG_OVERRIDES: Dict[str, Any] = {
        "api": {
            "api_key": "..."
        }
    }
    REQUIRED_PROMPT_FIELDS = (
        "system_prompt",
        "instructions_prompt",
        "single_image_prompt",
        "composite_image_prompt",
        "context_template",
        "format_retry_prompt",
        "short_retry_prompt",
        "short_description_max_words"
    )
    PROMPT_FILE_FIELDS = (
        "system_prompt",
        "instructions_prompt",
        "single_image_prompt",
        "composite_image_prompt",
        "context_template",
        "orientation_template",
        "format_retry_prompt",
        "short_retry_prompt"
    )

    CONFIG_FILENAME = "config.json"

    @staticmethod
    def script_dir() -> str:
        """Return the folder containing gid.py, where bundled prompts and an optional config live."""
        return str(Path(__file__).resolve().parent)

    @staticmethod
    def _unique_dirs(dirs: List[Optional[str]]) -> List[str]:
        """Normalize folder paths, dropping empties and duplicates while keeping order."""
        unique: List[str] = []
        for base_dir in dirs:
            if not base_dir:
                continue
            normalized = os.path.abspath(os.path.expanduser(base_dir))
            if normalized not in unique:
                unique.append(normalized)
        return unique

    @staticmethod
    def target_dir_for(path: Optional[str]) -> Optional[str]:
        """Return the folder a target refers to: the folder itself, or the folder holding an image file."""
        if not path:
            return None
        if os.path.isdir(path):
            return path
        if os.path.isfile(path):
            return os.path.dirname(os.path.abspath(path))
        return None

    @staticmethod
    def config_search_dirs(target_dir: Optional[str] = None) -> List[str]:
        """Folders searched for config.json, highest priority first."""
        return Config._unique_dirs([target_dir, Config.script_dir(), Config.user_config_dir()])

    @staticmethod
    def find_config_file(target_dir: Optional[str] = None) -> Optional[str]:
        """Return the first config.json found in the search folders, or None."""
        for base_dir in Config.config_search_dirs(target_dir):
            candidate = os.path.join(base_dir, Config.CONFIG_FILENAME)
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def _load_json_config(config_path: str) -> Dict[str, Any]:
        """Load a JSON config file."""
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def sample_config() -> Dict[str, Any]:
        """Return a complete sample config, including non-runtime placeholders."""
        config = copy.deepcopy(Config.DEFAULT_CONFIG)
        api_config = config.get("api", {})
        config["api"] = {
            "api_key": Config.SAMPLE_CONFIG_OVERRIDES["api"]["api_key"],
            **api_config
        }
        return config

    @staticmethod
    def write_sample_config(output_path: str) -> None:
        """Write the built-in defaults as a sample config file."""
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(Config.sample_config(), f, indent=2)
            f.write("\n")

    @staticmethod
    def user_config_dir() -> str:
        """Return the user-level GID config directory."""
        return os.path.expanduser("~/.config/gid")

    @staticmethod
    def prompt_base_dirs(target_dir: Optional[str], config_path: Optional[str]) -> List[str]:
        """Folders whose prompts/ subfolder is searched, highest priority first."""
        config_dir = os.path.dirname(os.path.abspath(config_path)) if config_path else None
        return Config._unique_dirs([target_dir, config_dir, Config.script_dir(), Config.user_config_dir()])

    @staticmethod
    def prompt_dirs(target_dir: Optional[str], config_path: Optional[str]) -> List[str]:
        """Return existing prompts/ directories for the active config search scope."""
        dirs = []
        for base_dir in Config.prompt_base_dirs(target_dir, config_path):
            prompt_dir = os.path.join(base_dir, "prompts")
            if os.path.isdir(prompt_dir):
                dirs.append(prompt_dir)
        return dirs

    @staticmethod
    def _is_prompt_reference(value: str) -> bool:
        """Return True if a value looks like a prompt file name rather than inline text."""
        token = value.strip()
        if not token or "\n" in token or "\r" in token:
            return False
        return re.fullmatch(r"[A-Za-z0-9_.~/\\-]+(?:\.md)?", token) is not None

    @staticmethod
    def _prompt_candidates(reference: str, prompt_dirs: List[str]) -> List[str]:
        """Return possible prompt file paths for a reference."""
        reference = reference.strip()
        candidates = []

        def add(path: str) -> None:
            normalized = os.path.abspath(os.path.expanduser(path))
            if normalized not in candidates:
                candidates.append(normalized)

        expanded_reference = os.path.expanduser(reference)
        has_path_separator = os.sep in reference or (os.altsep is not None and os.altsep in reference)
        if os.path.isabs(expanded_reference) or has_path_separator:
            add(reference)
            if not reference.lower().endswith(".md"):
                add(f"{reference}.md")

        for prompt_dir in prompt_dirs:
            add(os.path.join(prompt_dir, reference))
            if not reference.lower().endswith(".md"):
                add(os.path.join(prompt_dir, f"{reference}.md"))
        return candidates

    @staticmethod
    def _read_prompt_file(prompt_path: str) -> str:
        """Read a prompt Markdown file."""
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    @staticmethod
    def _resolve_prompt_value(
        field: str,
        value: Any,
        prompt_dirs: List[str],
        required_reference_fields: Set[str]
    ) -> Any:
        """Resolve a prompt config value from prompts/<name>.md when applicable."""
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            return value
        is_reference = Config._is_prompt_reference(stripped)
        if not is_reference and field not in required_reference_fields:
            return value

        for candidate in Config._prompt_candidates(stripped, prompt_dirs):
            if os.path.isfile(candidate):
                return Config._read_prompt_file(candidate)

        if field in required_reference_fields or is_reference:
            searched = ", ".join(prompt_dirs) if prompt_dirs else "no prompts directories found"
            raise FileNotFoundError(
                f"Prompt file not found for prompt.{field}: {stripped!r}. "
                f"Expected prompts/{stripped}.md in: {searched}"
            )
        return value

    @staticmethod
    def resolve_prompt_references(config: Dict[str, Any]) -> None:
        """Resolve prompt field file references in-place."""
        prompt_config = config.get("prompt")
        if not isinstance(prompt_config, dict):
            return
        metadata = config.setdefault("_gid", {})
        if metadata.get("prompts_resolved"):
            return
        prompt_dirs = metadata.setdefault("prompt_dirs", Config.prompt_dirs(None, None))
        required_reference_fields = set(metadata.setdefault("required_prompt_reference_fields", []))
        for field in Config.PROMPT_FILE_FIELDS:
            if field not in prompt_config:
                continue
            prompt_config[field] = Config._resolve_prompt_value(
                field,
                prompt_config[field],
                prompt_dirs,
                required_reference_fields
            )
        metadata["prompts_resolved"] = True

    @staticmethod
    def load_config(config_path: Optional[str] = None, require_exists: bool = False) -> Dict[str, Any]:
        """Return the built-in defaults, deep-merged with the JSON file at config_path when given."""
        config = copy.deepcopy(Config.DEFAULT_CONFIG)
        if not config_path:
            return config
        if not os.path.exists(config_path):
            if require_exists:
                raise FileNotFoundError(f"Config file not found: {config_path}")
            return config
        try:
            Config._merge_configs(config, Config._load_json_config(config_path))
            logger.info(f"Loaded configuration from {os.path.abspath(config_path)}")
        except Exception as e:
            if require_exists:
                raise ValueError(f"Error loading config from {config_path}: {str(e)}") from e
            logger.warning(f"Error loading config from {config_path}: {str(e)}")
        return config
    
    @staticmethod
    def _merge_configs(target: Dict[str, Any], source: Dict[str, Any]) -> None:
        """Recursively merge source config into target config."""
        for key, value in source.items():
            if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                Config._merge_configs(target[key], value)
            else:
                target[key] = value

    @staticmethod
    def validate_prompt_config(config: Dict[str, Any]) -> None:
        """Ensure API prompt settings come from config."""
        Config.resolve_prompt_references(config)
        prompt_config = config.get("prompt")
        if not isinstance(prompt_config, dict):
            raise ValueError(
                "Missing prompt configuration. Copy config.json.sample to config.json "
                "or provide a config file with a prompt section."
            )

        missing = [
            field
            for field in Config.REQUIRED_PROMPT_FIELDS
            if field not in prompt_config or prompt_config[field] in (None, "")
        ]
        if missing:
            missing_fields = ", ".join(missing)
            raise ValueError(
                f"Missing prompt configuration value(s): {missing_fields}. "
                "Use config.json.sample as a reference."
            )

        max_words = prompt_config["short_description_max_words"]
        if not isinstance(max_words, int) or max_words < 1:
            raise ValueError("prompt.short_description_max_words must be an integer of at least 1.")

    @staticmethod
    def normalize_model_name(model_name: Any) -> str:
        """Validate and normalize a model ID before sending it to OpenAI."""
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("api.model must be a non-empty OpenAI model ID.")
        return model_name.strip()

    @staticmethod
    def normalize_reasoning_effort(reasoning_effort: Any) -> Optional[str]:
        """Validate and normalize a reasoning effort value."""
        if reasoning_effort is None:
            return None
        if not isinstance(reasoning_effort, str):
            raise ValueError("parameters.reasoning_effort must be a string.")
        normalized = reasoning_effort.strip().lower()
        if normalized not in REASONING_EFFORT_VALUES:
            valid_values = ", ".join(REASONING_EFFORT_VALUES)
            raise ValueError(f"parameters.reasoning_effort must be one of: {valid_values}.")
        return normalized

    @staticmethod
    def normalize_max_workers(max_workers: Any) -> Optional[int]:
        """Validate worker count. Zero means use ThreadPoolExecutor's default."""
        if max_workers is None:
            return None
        if isinstance(max_workers, bool) or not isinstance(max_workers, int):
            raise ValueError("processing.max_workers must be an integer.")
        if max_workers < 0:
            raise ValueError("processing.max_workers must be 0 for auto or at least 1.")
        return None if max_workers == 0 else max_workers

    @staticmethod
    def normalize_max_image_megapixels(max_megapixels: Any) -> float:
        """Validate the size, in megapixels, above which images are resampled down before upload."""
        if isinstance(max_megapixels, bool) or not isinstance(max_megapixels, (int, float)):
            raise ValueError("processing.max_image_megapixels must be a number.")
        if max_megapixels <= 0:
            raise ValueError("processing.max_image_megapixels must be greater than 0.")
        return float(max_megapixels)


@dataclass
class PreparedImage:
    """An image as it is uploaded: the bytes, their type, and the size of the upright frame."""
    data: bytes
    mime_type: str
    width: int
    height: int
    changes: List[str]

    def data_url(self) -> str:
        """Return the image as a base64 data URL for the Responses API."""
        return f"data:{self.mime_type};base64,{base64.b64encode(self.data).decode('ascii')}"

    def frame_orientation(self) -> str:
        """
        Return landscape, portrait, or square for the upright frame, from its pixel size.

        Sides within five percent of each other count as square: no common photo
        or print format is that close to square without being meant as one.
        """
        if abs(self.width - self.height) <= 0.05 * max(self.width, self.height):
            return "square"
        return "landscape" if self.width > self.height else "portrait"


@dataclass
class ImageResult:
    """Data class to store image processing results."""
    original_filename: str
    image_path: str
    file_hash: str
    short_desc: str
    long_desc: str
    context: str


@dataclass
class DescriptionRow:
    """One row of the descriptions workbook."""
    original_filename: str
    short_desc: str
    long_desc: str
    context: str
    composite: bool
    file_hash: str


@dataclass
class CompositeResult:
    """Data class to store composite image processing results."""
    entry: DescriptionRow
    composite_hash: str
    short_desc: str
    long_desc: str


class MetadataError(ValueError):
    """The description could not be written into a copy's metadata."""


class DescriptionMetadata:
    """
    Writes a long description into an image's XMP metadata as the
    Iptc4xmpExt:ArtworkContentDescription attribute on rdf:Description.

    Only copies in the Described folder are written, never source files. JPEG and
    PNG files are edited at the container level, so their pixels are never
    re-encoded. Existing XMP is kept, and only this one property is replaced.
    """

    XMP_NS = "adobe:ns:meta/"
    RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    IPTC_EXT_NS = "http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
    PROPERTY = "{" + IPTC_EXT_NS + "}ArtworkContentDescription"
    PREFIXES = (("x", XMP_NS), ("rdf", RDF_NS), ("Iptc4xmpExt", IPTC_EXT_NS))
    PACKET_START = '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    PACKET_END = '<?xpacket end="w"?>'
    JPEG_XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
    JPEG_MPF_HEADER = b"MPF\x00"
    PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
    PNG_XMP_KEYWORD = b"XML:com.adobe.xmp"

    @classmethod
    def can_write(cls, head: bytes) -> bool:
        """Return True if a file starting with these bytes is a JPEG or PNG."""
        return head.startswith(b"\xff\xd8\xff") or head.startswith(cls.PNG_SIGNATURE)

    @classmethod
    def with_description(cls, data: bytes, description: str, existing_xmp: Optional[bytes] = None) -> bytes:
        """
        Return the file's bytes with the description in its XMP.

        existing_xmp stands in for the file's own XMP, for a copy converted from
        another format that should keep the original's XMP.
        """
        if data.startswith(cls.PNG_SIGNATURE):
            return cls._png_with_description(data, description, existing_xmp)
        if data.startswith(b"\xff\xd8\xff"):
            return cls._jpeg_with_description(data, description, existing_xmp)
        raise MetadataError("only JPEG and PNG copies can carry it")

    @classmethod
    def packet(cls, description: str, existing_xmp: Optional[bytes] = None) -> bytes:
        """Return a complete XMP packet holding the description, merged into existing XMP if given."""
        # Characters that XML 1.0 cannot carry at all.
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]", "", description)
        if existing_xmp and existing_xmp.strip(b" \t\r\n\x00"):
            body = cls._merged_xmp(existing_xmp, text)
        else:
            value = xml_escape(text, {'"': "&quot;", "\n": "&#10;", "\r": "&#13;", "\t": "&#9;"})
            body = (
                f'<x:xmpmeta xmlns:x="{cls.XMP_NS}">\n'
                f' <rdf:RDF xmlns:rdf="{cls.RDF_NS}">\n'
                f'  <rdf:Description rdf:about=""\n'
                f'    xmlns:Iptc4xmpExt="{cls.IPTC_EXT_NS}"\n'
                f'    Iptc4xmpExt:ArtworkContentDescription="{value}"/>\n'
                f' </rdf:RDF>\n'
                f'</x:xmpmeta>'
            )
        return f"{cls.PACKET_START}\n{body}\n{cls.PACKET_END}".encode("utf-8")

    @classmethod
    def _merged_xmp(cls, existing_xmp: bytes, text: str) -> str:
        """Set the property on the first rdf:Description of existing XMP, dropping any earlier value."""
        try:
            source = existing_xmp.decode("utf-8")
        except UnicodeDecodeError as e:
            raise MetadataError("its existing XMP is not UTF-8") from e
        source = re.sub(r"<\?xpacket.*?\?>", "", source, flags=re.DOTALL).strip(" \t\r\n\x00﻿")
        try:
            prefixes = [ns for _event, ns in ET.iterparse(io.StringIO(source), events=("start-ns",))]
            root = ET.fromstring(source)
        except ET.ParseError as e:
            raise MetadataError("its existing XMP could not be read") from e
        rdf_tag = "{" + cls.RDF_NS + "}RDF"
        rdf = root if root.tag == rdf_tag else root.find(".//" + rdf_tag)
        if rdf is None:
            raise MetadataError("its existing XMP has no rdf:RDF element")
        if root is rdf:
            root = ET.Element("{" + cls.XMP_NS + "}xmpmeta")
            root.append(rdf)
        description_tag = "{" + cls.RDF_NS + "}Description"
        descriptions = rdf.findall(description_tag)
        for element in descriptions:
            element.attrib.pop(cls.PROPERTY, None)
            for child in element.findall(cls.PROPERTY):
                element.remove(child)
        if not descriptions:
            descriptions = [ET.SubElement(rdf, description_tag, {"{" + cls.RDF_NS + "}about": ""})]
        descriptions[0].set(cls.PROPERTY, text)
        # Keep the file's own prefixes so other XMP readers see familiar names.
        # Only the main thread writes copies, so the global prefix registry is safe to change here.
        for prefix, uri in prefixes + list(cls.PREFIXES):
            if prefix:
                try:
                    ET.register_namespace(prefix, uri)
                except ValueError:
                    pass
        return ET.tostring(root, encoding="unicode")

    @classmethod
    def _jpeg_with_description(cls, data: bytes, description: str, existing_xmp: Optional[bytes]) -> bytes:
        """Replace the JPEG's XMP segment, or add one after its leading APP0/APP1 segments."""
        pos, insert_at, leading = 2, 2, True
        xmp_span: Optional[Tuple[int, int]] = None
        file_xmp: Optional[bytes] = None
        mpf_pos: Optional[int] = None
        while True:
            if pos + 4 > len(data) or data[pos] != 0xFF:
                raise MetadataError("the JPEG structure is damaged")
            marker = data[pos + 1]
            if marker == 0xFF:
                pos += 1
                continue
            if marker in (0xDA, 0xD9):
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                pos += 2
                continue
            end = pos + 2 + int.from_bytes(data[pos + 2:pos + 4], "big")
            if end <= pos + 3 or end > len(data):
                raise MetadataError("the JPEG structure is damaged")
            payload = data[pos + 4:end]
            if marker == 0xE1 and payload.startswith(cls.JPEG_XMP_HEADER) and xmp_span is None:
                xmp_span = (pos, end)
                file_xmp = payload[len(cls.JPEG_XMP_HEADER):]
            elif marker == 0xE2 and payload.startswith(cls.JPEG_MPF_HEADER) and mpf_pos is None:
                mpf_pos = pos
            if leading and marker in (0xE0, 0xE1):
                insert_at = end
            else:
                leading = False
            pos = end

        segment_payload = cls.JPEG_XMP_HEADER + cls.packet(
            description, existing_xmp if existing_xmp is not None else file_xmp
        )
        if len(segment_payload) + 2 > 0xFFFF:
            raise MetadataError("the description is too long for a JPEG XMP segment")
        segment = b"\xff\xe1" + (len(segment_payload) + 2).to_bytes(2, "big") + segment_payload
        start, end = xmp_span or (insert_at, insert_at)
        if mpf_pos is not None:
            data = cls._shift_mpf_entries(data, mpf_pos, len(segment) - (end - start), start > mpf_pos)
        return data[:start] + segment + data[end:]

    @staticmethod
    def _shift_mpf_entries(data: bytes, mpf_pos: int, delta: int, after_header: bool) -> bytes:
        """
        Keep a multi-picture JPEG's index right after the first image grows by delta bytes.

        Phones store extra images, such as HDR gain maps, after the first image and
        index them in an APP2 MPF segment. The first image's size always changes;
        the other images' offsets, counted from the MPF header, change only when
        the edit comes after that header.
        """
        if not delta:
            return data
        segment_end = mpf_pos + 2 + int.from_bytes(data[mpf_pos + 2:mpf_pos + 4], "big")
        tiff = mpf_pos + 8
        order = {b"II": "little", b"MM": "big"}.get(data[tiff:tiff + 2])

        def read(offset: int, size: int) -> int:
            if order is None or offset + size > segment_end:
                raise MetadataError("its multi-picture index is damaged")
            return int.from_bytes(data[offset:offset + size], order)

        patched = bytearray(data)
        ifd = tiff + read(tiff + 4, 4)
        for index in range(read(ifd, 2)):
            tag_pos = ifd + 2 + 12 * index
            if read(tag_pos, 2) != 0xB002:
                continue
            entries = tiff + read(tag_pos + 8, 4)
            for number in range(read(tag_pos + 4, 4) // 16):
                entry = entries + 16 * number
                if number == 0:
                    patched[entry + 4:entry + 8] = (read(entry + 4, 4) + delta).to_bytes(4, order)
                elif after_header and read(entry + 8, 4):
                    patched[entry + 8:entry + 12] = (read(entry + 8, 4) + delta).to_bytes(4, order)
            return bytes(patched)
        raise MetadataError("its multi-picture index is damaged")

    @classmethod
    def _png_with_description(cls, data: bytes, description: str, existing_xmp: Optional[bytes]) -> bytes:
        """Replace the PNG's XMP iTXt chunk, or add one right after IHDR."""
        pos = len(cls.PNG_SIGNATURE)
        ihdr_end: Optional[int] = None
        xmp_span: Optional[Tuple[int, int]] = None
        file_xmp: Optional[bytes] = None
        while pos + 12 <= len(data):
            length = int.from_bytes(data[pos:pos + 4], "big")
            chunk_type = data[pos + 4:pos + 8]
            end = pos + 12 + length
            if end > len(data):
                raise MetadataError("the PNG structure is damaged")
            body = data[pos + 8:pos + 8 + length]
            if chunk_type == b"IHDR":
                ihdr_end = end
            elif chunk_type == b"iTXt" and xmp_span is None and body.startswith(cls.PNG_XMP_KEYWORD + b"\x00"):
                rest = body[len(cls.PNG_XMP_KEYWORD) + 1:]
                try:
                    language_end = rest.index(b"\x00", 2)
                    text = rest[rest.index(b"\x00", language_end + 1) + 1:]
                    file_xmp = zlib.decompress(text) if rest[0] else text
                except (ValueError, zlib.error) as e:
                    raise MetadataError("its existing XMP could not be read") from e
                xmp_span = (pos, end)
            elif chunk_type == b"IEND":
                break
            pos = end
        if ihdr_end is None:
            raise MetadataError("the PNG structure is damaged")

        # Keyword, then uncompressed text with no language tag or translated keyword.
        chunk_data = cls.PNG_XMP_KEYWORD + b"\x00\x00\x00\x00\x00" + cls.packet(
            description, existing_xmp if existing_xmp is not None else file_xmp
        )
        chunk = (
            len(chunk_data).to_bytes(4, "big") + b"iTXt" + chunk_data
            + zlib.crc32(b"iTXt" + chunk_data).to_bytes(4, "big")
        )
        start, end = xmp_span or (ihdr_end, ihdr_end)
        return data[:start] + chunk + data[end:]


class FileHelper:
    """Helper class for file operations."""
    
    @staticmethod
    def hash_file(file_path: str, chunk_size: int = 65536) -> str:
        """
        Compute SHA-1 hash of a file to facilitate binary comparison.
        """
        sha1 = hashlib.sha1()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                sha1.update(chunk)
        return sha1.hexdigest()

    @staticmethod
    def is_heif(image_path: str) -> bool:
        """Return True for HEIC/HEIF photos, judged by extension."""
        return image_path.lower().endswith(HEIF_EXTENSIONS)

    @staticmethod
    def require_image_support(image_path: str) -> None:
        """Fail with an install hint when the packages needed to open this image are missing."""
        if Image is None or ImageOps is None:
            raise ImportError(
                "The Pillow package is required to prepare images for upload. "
                "Install it with: pip install Pillow"
            )
        if pillow_heif is None and FileHelper.is_heif(image_path):
            raise ImportError(
                "The pillow-heif package is required to read HEIC photos. "
                "Install it with: pip install pillow-heif"
            )

    @staticmethod
    def copy_extension(image_path: str) -> str:
        """Return the extension for the image's copy in the Described folder."""
        return ".jpg" if FileHelper.is_heif(image_path) else os.path.splitext(image_path)[1].lower()

    @staticmethod
    def heif_as_jpeg(image_path: str) -> Tuple[bytes, Optional[bytes]]:
        """
        Return a HEIC photo as a full-size, upright JPEG for the Described folder, with its XMP.

        The EXIF data and color profile are written into the JPEG, so the copy looks
        and sorts like the original. The XMP is returned for DescriptionMetadata to
        merge with the description.
        """
        FileHelper.require_image_support(image_path)
        with IMAGE_REDRAW_SLOTS:
            with Image.open(image_path) as img:
                icc_profile = img.info.get("icc_profile")
                xmp = img.info.get("xmp")
                frame = ImageOps.exif_transpose(img)
                if frame.mode not in ("RGB", "L"):
                    frame = frame.convert("RGB")
                save_options: Dict[str, Any] = {"quality": 95}
                if icc_profile:
                    save_options["icc_profile"] = icc_profile
                exif = frame.getexif()
                if exif:
                    save_options["exif"] = exif.tobytes()
                buffer = io.BytesIO()
                frame.save(buffer, "JPEG", **save_options)
        return buffer.getvalue(), xmp if isinstance(xmp, bytes) else None

    @staticmethod
    def write_described_copy(image_path: str, copy_path: str, long_description: str) -> None:
        """
        Write the image's copy into the Described folder, never replacing an existing file.

        HEIC photos are written as JPEGs. JPEG and PNG copies carry the long
        description in their XMP metadata; other formats are copied byte for byte.
        The source file is only read, and the copy keeps its modification time.
        """
        name = os.path.basename(image_path)
        source_xmp: Optional[bytes] = None
        if FileHelper.is_heif(image_path):
            data, source_xmp = FileHelper.heif_as_jpeg(image_path)
        else:
            with open(image_path, "rb") as image_file:
                head = image_file.read(16)
                data = head + image_file.read() if DescriptionMetadata.can_write(head) else None
        if data is None:
            logger.info(f"{name}: only JPEG and PNG copies can carry the description in their metadata; copied as is.")
            source = open(image_path, "rb")
        else:
            try:
                data = DescriptionMetadata.with_description(data, long_description, source_xmp)
            except MetadataError as e:
                logger.warning(f"{name}: copied without the description in its metadata, because {e}.")
            source = io.BytesIO(data)
        with source, open(copy_path, "xb") as copy_file:
            try:
                shutil.copyfileobj(source, copy_file)
            except BaseException:
                # Do not leave a partial copy behind.
                copy_file.close()
                os.remove(copy_path)
                raise
        shutil.copystat(image_path, copy_path)

    @staticmethod
    def prepare_image(image_path: str, max_megapixels: float) -> PreparedImage:
        """
        Return the image as it should be uploaded.

        The file's own bytes are sent when the model can take them as they are.
        Otherwise the whole frame is redrawn, for any of three reasons:

        - It has more pixels than max_megapixels. The API passes a large image
          through at full size and charges image tokens in proportion to its
          pixels. With gpt-5.6, frames above about twelve megapixels came back
          with people and objects misplaced or counted twice and with upright
          photos reported as sideways or upside down, so the cap was ten. In a
          blind review of eight exhibit photos, gpt-6.2-sol and gpt-6.2-astra
          made none of those errors at 16 or 24.5 megapixels, and gpt-6.2-sol
          read fine print best at 16, so 16 is the default. Frames above it are
          untested and cost more.
        - The camera stored it turned and left a rotation note in the EXIF data.
          The API has honored that note in testing, but a redrawn file no
          longer carries it and GID should not depend on it, so the pixels
          themselves are turned upright.
        - The format is one the API does not accept, such as HEIC, or it has
          several frames.

        The frame is always kept whole and in proportion: it is never cropped,
        never split into parts, and never enlarged.
        """
        FileHelper.require_image_support(image_path)
        with Image.open(image_path) as img:
            source_format = (img.format or "").upper()
            stored_width, stored_height = img.size
            exif_orientation = img.getexif().get(EXIF_ORIENTATION_TAG, 1)
            turned = exif_orientation in range(2, 9)
            if exif_orientation in EXIF_QUARTER_TURN_ORIENTATIONS:
                width, height = stored_height, stored_width
            else:
                width, height = stored_width, stored_height

            scale = min(1.0, math.sqrt(max_megapixels * 1_000_000 / (width * height)))
            target_width = max(1, int(width * scale))
            target_height = max(1, int(height * scale))
            multi_frame = source_format in MULTI_FRAME_FORMATS and getattr(img, "is_animated", False)

            changes: List[str] = []
            if scale < 1.0:
                changes.append(f"resampled from {width} x {height} to {target_width} x {target_height}")
            if turned:
                changes.append("turned upright")
            if source_format not in API_IMAGE_MIME_TYPES:
                changes.append(f"converted from {source_format or 'an unrecognized format'}")
            elif multi_frame:
                changes.append("reduced to its first frame")

            if not changes:
                with open(image_path, "rb") as image_file:
                    data = image_file.read()
                return PreparedImage(data, API_IMAGE_MIME_TYPES[source_format], width, height, changes)

            with IMAGE_REDRAW_SLOTS:
                if scale < 1.0 and source_format in ("JPEG", "MPO"):
                    # Let the JPEG decoder skip detail that the resample would discard anyway.
                    draft_scale = scale * 2
                    img.draft(None, (int(stored_width * draft_scale), int(stored_height * draft_scale)))
                keep_profile = img.mode in ("RGB", "RGBA")
                icc_profile = img.info.get("icc_profile") if keep_profile else None
                frame = ImageOps.exif_transpose(img)
                has_alpha = frame.mode in ("RGBA", "LA", "PA") or "transparency" in frame.info
                if frame.mode == "I" or frame.mode.startswith("I;16"):
                    # Deep grayscale scans: bring 16-bit values into the 8-bit range before converting.
                    frame = frame.convert("I").point(lambda value: value * (1 / 256)).convert("L")
                frame = frame.convert("RGBA" if has_alpha else "RGB")
                if frame.size != (target_width, target_height):
                    frame = frame.resize((target_width, target_height), Image.LANCZOS)

                buffer = io.BytesIO()
                save_options: Dict[str, Any] = {"icc_profile": icc_profile} if icc_profile else {}
                if has_alpha or source_format in ("PNG", "GIF"):
                    # Graphics and screenshots stay lossless so small text keeps its edges.
                    frame.save(buffer, "PNG", **save_options)
                    mime_type = "image/png"
                else:
                    frame.save(buffer, "JPEG", quality=90, subsampling=0, **save_options)
                    mime_type = "image/jpeg"
            return PreparedImage(buffer.getvalue(), mime_type, target_width, target_height, changes)

    @staticmethod
    def sanitize_filename(name: str) -> str:
        """
        Replace invalid Windows filename characters (\\/:*?"<>|) with spaces,
        and remove trailing periods/spaces. Smart punctuation is normalized first
        so filenames match the workbook text exactly.
        """
        name = name.translate(SMART_PUNCTUATION_TRANSLATION)
        name = re.sub(r'[\\/:*?"<>|]+', " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        name = name.rstrip(" .")
        return name or "image"
    
    @staticmethod
    def described_folder_path(folder_path: str, output_folder_name: str, no_copy: bool = False) -> str:
        """
        Return the folder where the workbook and copied files belong.

        Args:
            folder_path: Source folder path
            output_folder_name: Name of output subfolder
            no_copy: If True, return source folder directly

        Returns:
            Path where the workbook and copied files should be placed
        """
        if no_copy:
            return folder_path
        return os.path.join(folder_path, output_folder_name)

    @staticmethod
    def ensure_folder(folder_path: str) -> None:
        """Create a folder if a write operation needs it."""
        os.makedirs(folder_path, exist_ok=True)


class DescriptionStore:
    """
    The description rows for one folder, stored in an Excel workbook.

    The workbook is the file GID reads and writes, so reviewers can edit it in
    Excel on any platform without an encoding round trip. A legacy
    descriptions.tsv next to it is imported once when no workbook exists yet.
    """

    COLUMNS = ("OriginalFilename", "ShortDescription", "LongDescription", "Context", "Composite", "SHA1")
    COLUMN_WIDTHS = (40, 45, 100, 45, 10, 42)
    SHEET_TITLE = "descriptions"
    TRUE_VALUES = {"yes", "y", "true", "1"}

    def __init__(self, workbook_path: str):
        self.workbook_path = workbook_path
        self.legacy_tsv_path = str(Path(workbook_path).with_suffix(".tsv"))
        self.entries: List[DescriptionRow] = []
        self.entries_by_hash: Dict[str, DescriptionRow] = {}
        self.load()

    @staticmethod
    def _require_openpyxl() -> Any:
        try:
            import openpyxl
        except ImportError as e:
            raise ImportError(
                "The openpyxl package is required for the descriptions workbook. "
                "Install it with: pip install openpyxl"
            ) from e
        return openpyxl

    @staticmethod
    def _cell_text(value: Any) -> str:
        """Return a cell value as text; empty cells become empty strings."""
        return "" if value is None else str(value)

    @staticmethod
    def _one_paragraph(text: str) -> str:
        """Collapse whitespace so descriptions stay one paragraph even after Excel edits."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _unescape_newlines(text: str) -> str:
        """Unescape the literal \\n sequences legacy TSV files used inside cells."""
        return text.replace('\\n', '\n').replace('\\r', '\r')

    def load(self) -> None:
        """Load rows from the workbook, or import a legacy TSV when no workbook exists."""
        if os.path.exists(self.workbook_path):
            rows = self._read_workbook_rows()
        elif os.path.exists(self.legacy_tsv_path):
            logger.info(
                f"Importing legacy {self.legacy_tsv_path}; future runs use "
                f"{os.path.basename(self.workbook_path)}."
            )
            rows = self._read_tsv_rows()
        else:
            return
        for orig_filename, short_desc, long_desc, context, composite_raw, file_hash in rows:
            entry = DescriptionRow(
                original_filename=orig_filename.strip(),
                short_desc=self._one_paragraph(short_desc),
                long_desc=self._one_paragraph(long_desc),
                context=context.strip(),
                composite=composite_raw.strip().lower() in self.TRUE_VALUES,
                file_hash=file_hash.strip()
            )
            self.entries.append(entry)
            if entry.file_hash and entry.file_hash not in self.entries_by_hash:
                self.entries_by_hash[entry.file_hash] = entry

    def _read_workbook_rows(self) -> List[Tuple[str, ...]]:
        """Read raw cell text from the workbook, matching columns by header name."""
        openpyxl = self._require_openpyxl()
        workbook = openpyxl.load_workbook(self.workbook_path, read_only=True, data_only=True)
        try:
            if self.SHEET_TITLE in workbook.sheetnames:
                worksheet = workbook[self.SHEET_TITLE]
            else:
                worksheet = workbook.active
            row_iter = worksheet.iter_rows(values_only=True)
            header = [self._cell_text(value).strip() for value in next(row_iter, ())]
            if not any(header):
                return []
            col_index = {name: idx for idx, name in enumerate(header)}
            missing = [name for name in self.COLUMNS if name not in col_index]
            if missing:
                raise ValueError(
                    f"{self.workbook_path} is missing column(s): {', '.join(missing)}. "
                    f"Expected header: {', '.join(self.COLUMNS)}."
                )
            rows = []
            for values in row_iter:
                cells = [self._cell_text(value) for value in values]
                if not any(cell.strip() for cell in cells):
                    continue
                rows.append(tuple(
                    cells[col_index[name]] if col_index[name] < len(cells) else ""
                    for name in self.COLUMNS
                ))
            return rows
        finally:
            workbook.close()

    def _read_tsv_rows(self) -> List[Tuple[str, ...]]:
        """Read a legacy TSV, failing clearly if another program re-saved it in a non-UTF-8 encoding."""
        try:
            return self._parse_tsv()
        except UnicodeDecodeError as e:
            bad_byte = e.object[e.start] if e.start < len(e.object) else None
            byte_text = f" (byte 0x{bad_byte:02x})" if bad_byte is not None else ""
            raise ValueError(
                f"{self.legacy_tsv_path} is not valid UTF-8{byte_text}. It was probably re-saved by another "
                "program in a different encoding. Re-save it as UTF-8, or delete it to regenerate the "
                "descriptions."
            ) from e

    def _parse_tsv(self) -> List[Tuple[str, ...]]:
        rows: List[Tuple[str, ...]] = []
        with open(self.legacy_tsv_path, "r", encoding="utf-8-sig", newline="") as tsv_file:
            reader = csv.reader(tsv_file, delimiter="\t")
            try:
                first_row = next(reader)
            except StopIteration:
                return rows

            expected_columns = set(self.COLUMNS)
            if any(col in expected_columns for col in first_row):
                header_cols = first_row
                data_rows = reader
            else:
                header_cols = []
                data_rows = [first_row] + list(reader)

            col_index = {col: idx for idx, col in enumerate(header_cols)}
            for parts in data_rows:
                if not parts or not any(part.strip() for part in parts):
                    continue
                if not header_cols:
                    if len(parts) >= 6:
                        orig_filename, short_desc, long_desc, context, composite_raw, hash_value = parts[:6]
                    elif len(parts) >= 5:
                        orig_filename, short_desc, long_desc, context, hash_value = parts[:5]
                        composite_raw = ""
                    elif len(parts) >= 4:
                        orig_filename, short_desc, long_desc, hash_value = parts[:4]
                        context = ""
                        composite_raw = ""
                    else:
                        continue
                else:
                    def col(name: str, default: str = "") -> str:
                        idx = col_index.get(name)
                        if idx is None or idx >= len(parts):
                            return default
                        return parts[idx]

                    orig_filename = col("OriginalFilename", parts[0] if parts else "")
                    short_desc = col("ShortDescription", parts[1] if len(parts) > 1 else "")
                    long_desc = col("LongDescription", parts[2] if len(parts) > 2 else "")
                    context = col("Context", "")
                    composite_raw = col("Composite", "")
                    hash_value = col("SHA1", parts[-1] if parts else "")

                rows.append((
                    orig_filename,
                    self._unescape_newlines(short_desc),
                    self._unescape_newlines(long_desc),
                    self._unescape_newlines(context),
                    composite_raw,
                    hash_value
                ))
        return rows

    def ensure_writable(self) -> None:
        """Fail before any API work if the workbook is locked, typically because it is open in Excel."""
        if not os.path.exists(self.workbook_path):
            return
        try:
            with open(self.workbook_path, "r+b"):
                pass
        except PermissionError as e:
            raise ValueError(
                f"{self.workbook_path} is locked, probably because it is open in Excel. "
                "Close it and run again."
            ) from e

    def get_entry(self, file_hash: str) -> Optional[DescriptionRow]:
        """Get an entry by hash if it exists."""
        return self.entries_by_hash.get(file_hash)

    def get_composite_entries(self) -> List[DescriptionRow]:
        """Return all composite entries."""
        return [entry for entry in self.entries if entry.composite]

    def update_entry_hash(self, entry: DescriptionRow, new_hash: str) -> None:
        """Update the hash for an entry and maintain the lookup map."""
        old_hash = entry.file_hash
        if old_hash and self.entries_by_hash.get(old_hash) is entry:
            del self.entries_by_hash[old_hash]
        entry.file_hash = new_hash
        if new_hash and new_hash not in self.entries_by_hash:
            self.entries_by_hash[new_hash] = entry

    def upsert_entry(
        self,
        orig_filename: str,
        short_desc: str,
        long_desc: str,
        context: str,
        file_hash: str,
        composite: bool = False
    ) -> None:
        """Insert or update an entry keyed by file hash."""
        entry = self.entries_by_hash.get(file_hash)
        if entry is None:
            entry = DescriptionRow(
                original_filename=orig_filename,
                short_desc=short_desc,
                long_desc=long_desc,
                context=context,
                composite=composite,
                file_hash=file_hash
            )
            self.entries.append(entry)
            if file_hash:
                self.entries_by_hash[file_hash] = entry
            return

        if not entry.original_filename:
            entry.original_filename = orig_filename
        if short_desc:
            entry.short_desc = short_desc
        if long_desc:
            entry.long_desc = long_desc
        if context:
            entry.context = context
        entry.composite = entry.composite or composite
        if file_hash and file_hash not in self.entries_by_hash:
            self.entries_by_hash[file_hash] = entry

    def write_all(self) -> None:
        """Rewrite the workbook atomically with the current entries."""
        openpyxl = self._require_openpyxl()
        from openpyxl.styles import Alignment, Font
        from openpyxl.utils import get_column_letter

        folder = os.path.dirname(self.workbook_path) or "."
        FileHelper.ensure_folder(folder)

        workbook = openpyxl.Workbook()
        worksheet = workbook.active
        worksheet.title = self.SHEET_TITLE
        worksheet.append(list(self.COLUMNS))
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
        for entry in self.entries:
            worksheet.append([
                entry.original_filename,
                entry.short_desc.translate(SMART_PUNCTUATION_TRANSLATION),
                entry.long_desc.translate(SMART_PUNCTUATION_TRANSLATION),
                entry.context.translate(SMART_PUNCTUATION_TRANSLATION),
                "yes" if entry.composite else "no",
                entry.file_hash
            ])
        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                # Keep every value literal text so a description starting with "=" is never a formula.
                cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for idx, width in enumerate(self.COLUMN_WIDTHS, start=1):
            worksheet.column_dimensions[get_column_letter(idx)].width = width
        worksheet.freeze_panes = "A2"

        fd, temp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(self.workbook_path)}.",
            suffix=".tmp",
            dir=folder
        )
        os.close(fd)
        try:
            workbook.save(temp_path)
            os.replace(temp_path, self.workbook_path)
        except PermissionError as e:
            raise ValueError(
                f"Cannot write {self.workbook_path}: {e}. If it is open in Excel, close it and run again."
            ) from e
        except Exception:
            raise
        finally:
            if os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass


class ImageDescriber:
    """Class to interact with OpenAI API for image description."""

    DANGLING_SHORT_END_WORDS = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "beside",
        "between",
        "by",
        "featuring",
        "for",
        "from",
        "in",
        "inside",
        "into",
        "near",
        "of",
        "on",
        "or",
        "outside",
        "over",
        "showing",
        "the",
        "through",
        "titled",
        "to",
        "under",
        "wearing",
        "while",
        "with"
    }
    GENERIC_LONG_DESCRIPTION_OPENING_PATTERN = re.compile(
        r"^(?:the|this|an?)\s+"
        r"(?:image|photo|photograph|picture|screenshot|screen\s+capture|visual)\s+"
        r"(?:(?:shows|depicts|features|presents|displays|captures|contains|includes)"
        r"(?:\s+that)?|is|appears\s+to\s+be)\b"
        r"(?:\s+that)?\s*[:,-]?\s*(?P<body>\S.*)$",
        re.IGNORECASE | re.DOTALL
    )
    # Extra API calls allowed to fix a response instead of saving a broken one.
    MAX_FORMAT_RETRIES = 1
    MAX_SHORT_RETRIES = 2

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        max_tokens: int = 4000,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        system_prompt: Optional[str] = None,
        instructions_prompt: Optional[str] = None,
        single_image_prompt: Optional[str] = None,
        composite_image_prompt: Optional[str] = None,
        context_template: Optional[str] = None,
        format_retry_prompt: Optional[str] = None,
        short_retry_prompt: Optional[str] = None,
        short_description_max_words: Optional[int] = None,
        max_image_megapixels: float = DEFAULT_MAX_IMAGE_MEGAPIXELS,
        orientation_template: Optional[str] = None,
        chatgpt_profile: Optional[str] = None
    ):
        if OpenAI is None:
            raise ImportError(
                "The openai package is required for image description. "
                "Install it with: pip install openai"
            )
        if Image is None:
            raise ImportError(
                "The Pillow package is required to prepare images for upload. "
                "Install it with: pip install Pillow"
            )
        self.max_image_megapixels = Config.normalize_max_image_megapixels(max_image_megapixels)
        self.api_key = api_key
        self.model = Config.normalize_model_name(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = Config.normalize_reasoning_effort(reasoning_effort)
        self.chatgpt_profile = chatgpt_profile
        if chatgpt_profile:
            # ChatGPT credentials are scoped to OpenAI, irrespective of API-key environment settings.
            self.login = ChatGPTLogin()
            self.client = OpenAI(api_key="unused", base_url=self.login.RESOURCE, organization="",
                                 project="", max_retries=0)
            self.catalog_lock = Lock()
            self.plan_models = None
            self.plan_error = None
        else:
            self.client = OpenAI(api_key=api_key)
        if not system_prompt:
            raise ValueError("Missing prompt configuration value: system_prompt.")
        if not instructions_prompt:
            raise ValueError("Missing prompt configuration value: instructions_prompt.")
        if not single_image_prompt:
            raise ValueError("Missing prompt configuration value: single_image_prompt.")
        if not composite_image_prompt:
            raise ValueError("Missing prompt configuration value: composite_image_prompt.")
        if not context_template:
            raise ValueError("Missing prompt configuration value: context_template.")
        if not format_retry_prompt:
            raise ValueError("Missing prompt configuration value: format_retry_prompt.")
        if not short_retry_prompt:
            raise ValueError("Missing prompt configuration value: short_retry_prompt.")
        if not isinstance(short_description_max_words, int) or short_description_max_words < 1:
            raise ValueError("prompt.short_description_max_words must be an integer of at least 1.")
        for field_name, value in (("system_prompt", system_prompt), ("instructions_prompt", instructions_prompt)):
            if Config._is_prompt_reference(value):
                raise ValueError(
                    f"prompt.{field_name} is the unresolved prompt file reference {value.strip()!r}. "
                    "Prompt references must be resolved before the describer is created."
                )
        self.short_description_max_words = short_description_max_words
        combined_system_prompt = f"{instructions_prompt.strip()}\n\n{system_prompt.strip()}"
        self.system_prompt = render_prompt_template(
            combined_system_prompt,
            self.short_description_max_words
        )
        self.single_image_prompt = single_image_prompt
        self.composite_image_prompt = composite_image_prompt
        self.context_template = context_template
        self.orientation_template = orientation_template or ""
        self.format_retry_prompt = format_retry_prompt
        self.short_retry_prompt = short_retry_prompt

    @staticmethod
    def _label_pattern(label: str) -> str:
        """Return a tolerant response label pattern for SHORT/LONG labels."""
        return (
            rf"(?m)^[ \t*_#]*{label}(?:\s*description)?\b[*_]*\s*"
            rf"(?:[:\uFF1A][*_]*|[\-\u2013\u2014]\s+)\s*"
        )

    @staticmethod
    def _normalize_response_text(text: str) -> str:
        """Normalize model text before parsing or validating fields."""
        return (
            text
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\r", "\n")
        )

    @staticmethod
    def _collapse_inline_whitespace(text: str) -> str:
        """Collapse all whitespace to single spaces."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _plain_word(word: str) -> str:
        """Return a lowercased word stripped of edge punctuation."""
        return re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", word).lower()

    @staticmethod
    def _has_unbalanced_quotes(text: str) -> bool:
        """Return True when straight or curly double quotes do not pair up."""
        if text.count('"') % 2 == 1:
            return True
        return text.count("\u201C") != text.count("\u201D")

    @classmethod
    def _dangling_tail(cls, short_desc: str) -> Optional[str]:
        """Return the trailing word(s) when a short description ends mid-phrase."""
        words = short_desc.strip().rstrip(" .,:;").split()
        if not words:
            return None
        last_word = cls._plain_word(words[-1])
        if last_word in cls.DANGLING_SHORT_END_WORDS:
            return words[-1]
        if re.search(r"['\u2019]s$", words[-1].rstrip(" .,:;"), flags=re.IGNORECASE):
            return words[-1]
        if len(words) >= 2 and last_word.endswith("ing"):
            if cls._plain_word(words[-2]) in cls.DANGLING_SHORT_END_WORDS:
                return " ".join(words[-2:])
        return None

    @classmethod
    def _contains_label(cls, text: str) -> bool:
        """Return True when a SHORT or LONG label leaked into field text."""
        for label in ("short", "long"):
            if re.search(cls._label_pattern(label), text, flags=re.IGNORECASE):
                return True
        return False

    def _clean_short_description(self, short_desc: str) -> str:
        """Normalize a short description without truncating or rewording it."""
        short_desc = self._normalize_response_text(short_desc)
        short_desc = re.sub(self._label_pattern("short"), "", short_desc, flags=re.IGNORECASE)
        short_desc = self._collapse_inline_whitespace(short_desc)
        short_desc = short_desc.strip("*_ ").strip('"\u201C\u201D')
        return short_desc.strip().rstrip(" .,:;")

    def _clean_long_description(self, long_desc: str) -> str:
        """Clean labels and plain-text formatting from a long description."""
        long_desc = self._normalize_response_text(long_desc).strip()
        long_desc = re.sub(self._label_pattern("long"), "", long_desc, count=1, flags=re.IGNORECASE).strip()
        long_desc = self._strip_generic_long_opening(long_desc)
        return self._plain_text_long_description(long_desc)

    @classmethod
    def _strip_generic_long_opening(cls, long_desc: str) -> str:
        """Remove generic image-as-subject boilerplate from a fresh model response."""
        match = cls.GENERIC_LONG_DESCRIPTION_OPENING_PATTERN.search(long_desc)
        if not match:
            return long_desc
        body = match.group("body").strip()
        if not body:
            return long_desc
        return body[:1].upper() + body[1:]

    @classmethod
    def _plain_text_long_description(cls, long_desc: str) -> str:
        """Collapse a long description to one plain-text paragraph."""
        long_desc = cls._normalize_response_text(long_desc)
        long_desc = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", long_desc)
        long_desc = re.sub(r"(?<!\w)_{1,3}([^_]+?)_{1,3}(?!\w)", r"\1", long_desc)
        long_desc = re.sub(r"[*`#]+", "", long_desc)
        long_desc = re.sub(r"\s+", " ", long_desc)
        return long_desc.strip()

    @staticmethod
    def _is_unsupported_temperature_error(error: Exception) -> bool:
        """Return True when the API says this model cannot accept temperature."""
        message = str(error).lower()
        return (
            "temperature" in message
            and (
                "unsupported parameter" in message
                or "not supported with this model" in message
            )
        )

    @staticmethod
    def _is_unsupported_reasoning_error(error: Exception) -> bool:
        """Return True when the API says this model cannot accept the reasoning setting."""
        param = getattr(error, "param", None)
        if isinstance(param, str) and param.startswith("reasoning"):
            return True
        message = str(error).lower()
        return "reasoning.effort" in message and "unsupported" in message

    @classmethod
    def short_description_problems(
        cls,
        short_desc: str,
        short_description_max_words: int
    ) -> List[str]:
        """Return the reasons a short description is unusable, or an empty list."""
        short_desc = cls._normalize_response_text(short_desc or "").strip()
        if not short_desc:
            return ["is empty"]
        problems: List[str] = []
        if "\n" in short_desc:
            problems.append("spans more than one line")
        if cls._contains_label(short_desc):
            problems.append("contains a SHORT or LONG label")
        if "_" in short_desc:
            problems.append("contains an underscore")
        word_count = len(short_desc.split())
        if word_count > short_description_max_words:
            problems.append(
                f"is {word_count} words long, more than the limit of {short_description_max_words}"
            )
        if cls._has_unbalanced_quotes(short_desc):
            problems.append("has unbalanced quotation marks")
        tail = cls._dangling_tail(short_desc)
        if tail:
            problems.append(f"ends mid-phrase on '{tail}'")
        return problems

    @classmethod
    def long_description_problems(cls, long_desc: str) -> List[str]:
        """Return the reasons a long description is unusable, or an empty list."""
        long_desc = cls._normalize_response_text(long_desc or "").strip()
        if not long_desc:
            return ["is empty"]
        problems: List[str] = []
        if cls._contains_label(long_desc):
            problems.append("contains a SHORT or LONG label")
        if "\n" in long_desc:
            problems.append("contains line breaks")
        if re.search(r"[*`#]", long_desc) or re.search(r"(?<!\w)_{1,3}[^_]+?_{1,3}(?!\w)", long_desc):
            problems.append("contains Markdown formatting")
        if cls.GENERIC_LONG_DESCRIPTION_OPENING_PATTERN.search(long_desc):
            problems.append("opens with generic wording such as 'The image shows'")
        return problems

    @classmethod
    def description_fields_are_malformed(
        cls,
        short_desc: str,
        long_desc: str,
        short_description_max_words: int
    ) -> bool:
        """Return True when stored descriptions look like parser failures or truncation."""
        return bool(
            cls.short_description_problems(short_desc, short_description_max_words)
            or cls.long_description_problems(long_desc)
        )

    def _parse_description_response(self, text_response: str) -> Optional[Tuple[str, str]]:
        """
        Split the model response into cleaned (short, long) descriptions.

        Returns None when the response does not follow a usable layout. A SHORT
        value that wraps onto extra lines is joined into one line here and left
        for word-count validation, since that is really an over-long short.
        """
        text_response = self._normalize_response_text(text_response)
        short_match = re.search(self._label_pattern("short"), text_response, flags=re.IGNORECASE)
        long_match = re.search(self._label_pattern("long"), text_response, flags=re.IGNORECASE)
        if short_match and long_match and long_match.start() > short_match.end():
            short_part = self._clean_short_description(text_response[short_match.end():long_match.start()])
            long_part = self._clean_long_description(text_response[long_match.end():])
            if short_part and long_part:
                return short_part, long_part
            return None

        if short_match or long_match:
            return None

        # Legacy two-line format: first non-empty line is short, rest is long.
        # Only accept it if the first line plausibly fits the short-description field.
        lines = [line.strip() for line in text_response.splitlines() if line.strip()]
        if len(lines) >= 2:
            first_line_words = lines[0].split()
            if first_line_words and len(first_line_words) <= self.short_description_max_words + 5:
                short_part = self._clean_short_description(lines[0])
                long_part = self._clean_long_description("\n".join(lines[1:]))
                if short_part and long_part:
                    return short_part, long_part

        return None

    def _format_problems(self, parsed: Optional[Tuple[str, str]]) -> List[str]:
        """Return reasons a parsed response must be regenerated in full."""
        if parsed is None:
            return ["did not use the required layout of a SHORT line followed by a LONG line"]
        return [
            f"has a long description that {problem}"
            for problem in self.long_description_problems(parsed[1])
        ]

    def _build_instructions(self, context: str) -> str:
        """Return the system prompt, with user-supplied context appended when present."""
        instructions = self.system_prompt
        if not context.strip():
            return instructions
        context_value = context.strip()
        template = self.context_template or ""
        if "{context}" in template:
            context_text = render_prompt_template(
                template,
                self.short_description_max_words,
                context_value
            )
        else:
            rendered_template = render_prompt_template(
                template,
                self.short_description_max_words
            )
            context_text = f"{rendered_template} {context_value}".strip() if rendered_template else context_value
        return f"{instructions.strip()}\n\n{context_text}"

    def _orientation_note(self, orientations: List[str]) -> str:
        """
        Return the request line that states each frame's orientation, or "" when disabled.

        The orientation is measured from the pixels because the model cannot be
        trusted to judge it: it has called portrait frames landscape and upright
        photos sideways.
        """
        if not self.orientation_template.strip() or not orientations:
            return ""
        if len(orientations) == 1:
            value = orientations[0]
        else:
            value = ", ".join(
                f"image {index} {orientation}"
                for index, orientation in enumerate(orientations, start=1)
            )
        return render_prompt_template(
            self.orientation_template,
            self.short_description_max_words,
            extra={"orientation": value}
        )

    def _base_response_params(self) -> Dict[str, Any]:
        """Return the model, token, temperature, and reasoning parameters shared by every call."""
        params: Dict[str, Any] = {"model": self.model}
        if self.chatgpt_profile:
            params.update(store=False, stream=True)
        else:
            params["max_output_tokens"] = self.max_tokens
            if self.temperature is not None and self.temperature != 1.0:
                params["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            params["reasoning"] = {"effort": self.reasoning_effort}
        return params

    @staticmethod
    def _incomplete_reason(response: Any) -> Optional[str]:
        """Return why a response stopped early, or None when it completed."""
        status = getattr(response, "status", None)
        if status == "failed":
            error = getattr(response, "error", None)
            message = getattr(error, "message", None) if error is not None else None
            raise ValueError(f"API reported a failed response: {message or 'no details'}")
        if status != "incomplete":
            return None
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) if details is not None else None
        return reason or "unknown"

    def _select_plan_model(self, token, rejected=None):
        import httpx
        with self.catalog_lock:
            if self.plan_error:
                raise ChatGPTError(self.plan_error)
            previous = None
            if self.plan_models is None:
                response = httpx.get(self.login.RESOURCE + "/models", timeout=20,
                                     headers={"Authorization": f"Bearer {token}"})
                response.raise_for_status()
                models = []
                for entry in response.json()["models"]:
                    slug = entry.get("slug")
                    if not slug or entry.get("visibility") != "list":
                        continue
                    modalities = entry.get("input_modalities")
                    if modalities is None and slug in (self.model, DEFAULT_MODEL):
                        # Older catalogs omit modalities. Keep accepting the configured model and known Sol default.
                        modalities = ["image"]
                    if "image" not in (modalities or []):
                        continue
                    levels = entry.get("supported_reasoning_levels")
                    if slug != self.model and self.reasoning_effort and levels is not None:
                        if not any(level.get("effort") == self.reasoning_effort for level in levels):
                            continue
                    models.append(slug)
                preferred = [slug for slug in (self.model, DEFAULT_MODEL) if slug in models]
                self.plan_models = list(dict.fromkeys(preferred + models))
                previous = self.model
            elif self.plan_models and self.plan_models[0] == rejected:
                # Several folder workers can receive the same rejection. Advance only once.
                previous = self.plan_models.pop(0)
            if not self.plan_models:
                raise ChatGPTError("This ChatGPT account has no available image model for these settings. "
                                   "Check the selected account or workspace and its model access.")
            selected = self.plan_models[0]
            if previous and previous != selected:
                logger.info(f"{previous} is unavailable for this run. Using {selected} on your ChatGPT plan.")
            return selected

    def _stream_plan_model(self, token, params):
        """Return None only when OpenAI explicitly rejects this model before completing the request."""
        from openai import APIError
        try:
            with self.client.with_options(api_key=token).responses.create(**params) as stream:
                for event in stream:
                    if event.type == "response.completed":
                        if event.response is None:
                            raise ResponseIncompleteError("The completed ChatGPT event contained no response.")
                        return event.response
                    if event.type == "response.incomplete":
                        reason = self._incomplete_reason(event.response) or "unknown"
                        raise ResponseIncompleteError(f"ChatGPT returned an incomplete description ({reason}).")
                    if event.type in ("response.failed", "error"):
                        # Some SDK versions leave a response containing a new error code as a dict.
                        error = event
                        if event.type == "response.failed":
                            response = event.response
                            error = response.get("error") if isinstance(response, dict) else response.error
                        if not isinstance(error, dict):
                            error = error.model_dump() if error else {}
                        code = error.get("code") or "unknown_error"
                        if plan_model_unavailable(code, error.get("param")):
                            return None
                        raise ChatGPTError.request_failed(code, error.get("message") or "",
                                                          request_id=stream.response.headers.get("x-request-id"))
        except APIError as exc:
            if (getattr(exc, "status_code", None) in (None, 400, 403, 404)
                    and plan_model_unavailable(exc.code, exc.param)):
                return None
            raise
        raise ResponseIncompleteError("The ChatGPT stream ended before the description was complete.")

    def _send_with_plan(self, params):
        if self.plan_error:
            raise ChatGPTError(self.plan_error)
        token = None
        try:
            token = self.login.access_token(self.chatgpt_profile)
            rejected = None
            while True:
                model = self._select_plan_model(token, rejected)
                result = self._stream_plan_model(token, dict(params, model=model))
                if result is not None:
                    return result
                rejected = model
        except ResponseIncompleteError:
            raise
        except Exception as exc:
            error = exc
            if not isinstance(exc, ChatGPTError):
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None)
                error = ChatGPTError.request_failed(getattr(exc, "code", None), str(exc), status=status,
                                                    request_id=getattr(exc, "request_id", None))
            message = str(error)
            if token:
                message = message.replace(token, "[redacted]")
            self.plan_error = message
            raise ChatGPTError(message) from None

    def _send(self, response_params: Dict[str, Any]) -> Any:
        """Send one Responses API request, translating known parameter rejections."""
        try:
            if self.chatgpt_profile:
                return self._send_with_plan(response_params)
            return self.client.responses.create(**response_params)
        except Exception as e:
            if "temperature" in response_params and self._is_unsupported_temperature_error(e):
                raise UnsupportedModelParameterError(
                    f"Model '{self.model}' does not support temperature. "
                    "Remove --temperature / -t or set parameters.temperature to 1.0 in config, "
                    "or choose a model that supports temperature."
                ) from e
            if "reasoning" in response_params and self._is_unsupported_reasoning_error(e):
                effort = response_params["reasoning"].get("effort")
                body = getattr(e, "body", None)
                api_message = body.get("message") if isinstance(body, dict) else None
                raise UnsupportedModelParameterError(
                    f"Model '{self.model}' does not support reasoning effort '{effort}'. "
                    f"{api_message + ' ' if api_message else ''}"
                    "Choose another --reasoning-effort, or use --no-reasoning to omit it."
                ) from e
            raise

    def _create_response_text(self, response_params: Dict[str, Any], label: str) -> str:
        """
        Call the API and return its text.

        A response cut off at max_output_tokens is retried once with double the
        budget, because a truncated description would otherwise be saved as if
        it were complete.
        """
        response = self._send(response_params)
        reason = self._incomplete_reason(response)
        if reason == "max_output_tokens" and "max_output_tokens" in response_params:
            budget = response_params["max_output_tokens"]
            retry_params = dict(response_params)
            retry_params["max_output_tokens"] = budget * 2
            logger.warning(
                f"Response for {label} was cut off at max_output_tokens={budget}; "
                f"retrying once with {budget * 2}."
            )
            response = self._send(retry_params)
            reason = self._incomplete_reason(response)
            if reason == "max_output_tokens":
                raise ResponseIncompleteError(
                    f"Response was cut off at max_output_tokens={budget * 2}. "
                    "Increase --length / parameters.max_tokens."
                )
        if reason:
            raise ResponseIncompleteError(f"Response was incomplete ({reason}).")
        if isinstance(response, dict):
            # Older SDKs can expose the raw response inside a completed stream event.
            text = "".join(
                item["text"]
                for message in response.get("output", []) if message.get("type") == "message"
                for item in message.get("content", []) if item.get("type") == "output_text"
            )
        else:
            text = getattr(response, "output_text", None)
        if not text or not text.strip():
            raise ValueError("Empty response from API.")
        return text.strip()

    def _retry_for_format(
        self,
        response_params: Dict[str, Any],
        previous_text: str,
        problems: List[str],
        label: str
    ) -> str:
        """Resend the images with a note explaining why the previous response was rejected."""
        note = render_prompt_template(
            self.format_retry_prompt,
            self.short_description_max_words,
            extra={
                "problems": "; ".join(problems),
                "previous_response": previous_text
            }
        )
        original_content = response_params["input"][0]["content"]
        retry_params = dict(response_params)
        retry_params["input"] = [{
            "role": "user",
            "content": list(original_content) + [{"type": "input_text", "text": note}]
        }]
        return self._create_response_text(retry_params, label)

    def _retry_for_short(self, short_desc: str, long_desc: str, problems: List[str], label: str) -> str:
        """Ask the model, text-only, to rewrite an unusable short description."""
        prompt_text = render_prompt_template(
            self.short_retry_prompt,
            self.short_description_max_words,
            extra={
                "problems": "; ".join(problems),
                "short_description": short_desc,
                "long_description": long_desc
            }
        )
        params = self._base_response_params()
        params["input"] = [{"role": "user", "content": [{"type": "input_text", "text": prompt_text}]}]
        text = self._normalize_response_text(self._create_response_text(params, label))
        short_match = re.search(self._label_pattern("short"), text, flags=re.IGNORECASE)
        candidate = text[short_match.end():] if short_match else text
        long_match = re.search(self._label_pattern("long"), candidate, flags=re.IGNORECASE)
        if long_match:
            candidate = candidate[:long_match.start()]
        first_line = next((line for line in candidate.splitlines() if line.strip()), "")
        return self._clean_short_description(first_line)

    def describe_image(self, image_path: str, context: str = "") -> Tuple[str, str]:
        """Call the OpenAI API to describe a single image."""
        return self.describe_images([image_path], context)

    def describe_images(self, image_paths: List[str], context: str = "") -> Tuple[str, str]:
        """
        Call the OpenAI API to generate short and long descriptions of one or more images.

        Returns (short_desc, long_desc). The short description is never truncated:
        when the model overshoots the word limit or ends mid-phrase, it is asked to
        rewrite the short description, and the row is reported as an error if it
        still cannot produce a valid one. Returns ("Error", message) on failure.
        """
        label = ", ".join(os.path.basename(path) for path in image_paths)
        try:
            prompt_text = self.composite_image_prompt if len(image_paths) > 1 else self.single_image_prompt
            images: List[Dict[str, str]] = []
            orientations: List[str] = []
            for image_path in image_paths:
                prepared = FileHelper.prepare_image(image_path, self.max_image_megapixels)
                if prepared.changes:
                    upload_logger.info(
                        f"{os.path.basename(image_path)}: {', '.join(prepared.changes)} for upload."
                    )
                orientations.append(prepared.frame_orientation())
                images.append({
                    "type": "input_image",
                    "image_url": prepared.data_url()
                })
            request_text = render_prompt_template(prompt_text, self.short_description_max_words)
            orientation_note = self._orientation_note(orientations)
            if orientation_note:
                request_text = f"{request_text}\n\n{orientation_note}"
            content: List[Dict[str, str]] = [{"type": "input_text", "text": request_text}] + images

            response_params = self._base_response_params()
            response_params["input"] = [{"role": "user", "content": content}]
            response_params["instructions"] = self._build_instructions(context)

            text_response = self._create_response_text(response_params, label)
            parsed = self._parse_description_response(text_response)
            format_attempts = 0
            while True:
                problems = self._format_problems(parsed)
                if not problems:
                    break
                problem_text = "; ".join(problems)
                if format_attempts >= self.MAX_FORMAT_RETRIES:
                    logger.warning(f"Rejected response for {label}: it {problem_text}.")
                    return "Error", f"Unexpected response format from API: it {problem_text}."
                format_attempts += 1
                logger.info(
                    f"Response for {label} {problem_text}; asking the model to try again "
                    f"({format_attempts} of {self.MAX_FORMAT_RETRIES}). "
                    f"Rejected response begins: \"{self._collapse_inline_whitespace(text_response)[:200]}\""
                )
                text_response = self._retry_for_format(response_params, text_response, problems, label)
                parsed = self._parse_description_response(text_response)

            short_desc, long_desc = parsed
            short_attempts = 0
            while True:
                problems = self.short_description_problems(short_desc, self.short_description_max_words)
                if not problems:
                    break
                problem_text = "; ".join(problems)
                if short_attempts >= self.MAX_SHORT_RETRIES:
                    logger.warning(
                        f"Rejected short description for {label} after {short_attempts} rewrites: "
                        f"it {problem_text}."
                    )
                    return "Error", f"Short description {problem_text} after {short_attempts} rewrite attempts."
                short_attempts += 1
                logger.info(
                    f"Short description for {label} {problem_text}; asking the model to rewrite it "
                    f"({short_attempts} of {self.MAX_SHORT_RETRIES}). Rejected: \"{short_desc}\""
                )
                short_desc = self._retry_for_short(short_desc, long_desc, problems, label)

            return short_desc, long_desc
        except (UnsupportedModelParameterError, ChatGPTError):
            raise
        except Exception as e:
            logger.error(f"Error describing {label}: {str(e)}")
            return "Error", f"Error: {str(e)}"


class ImageProcessor:
    """Main class to orchestrate image processing."""
    
    def __init__(self, folder_path: str, config: Dict[str, Any], init_only: bool = False):
        self.folder_path = folder_path
        self.api_key = config["api"]["api_key"]
        self.model = Config.normalize_model_name(config["api"]["model"])
        self.temperature = config["parameters"]["temperature"]
        self.max_tokens = config["parameters"]["max_tokens"]
        self.reasoning_effort = Config.normalize_reasoning_effort(
            config["parameters"].get("reasoning_effort")
        )
        self.no_copy = config["processing"]["no_copy"]
        self.no_composites = config["processing"].get("no_composites", True)
        self.max_workers = Config.normalize_max_workers(config["processing"]["max_workers"])
        self.max_image_megapixels = Config.normalize_max_image_megapixels(
            config["processing"].get("max_image_megapixels", DEFAULT_MAX_IMAGE_MEGAPIXELS)
        )
        self.verbose = config["processing"]["verbose"]
        self.output_folder_name = config["output"]["output_folder_name"]
        self.workbook_filename = config["output"]["workbook_filename"]
        if not init_only:
            # Resolve prompt file references (for example "default" -> prompts/default.md)
            # before reading the prompt fields, otherwise the bare names get sent to the model.
            Config.validate_prompt_config(config)
        prompt_config = config.get("prompt", {})
        self.system_prompt = prompt_config.get("system_prompt")
        self.instructions_prompt = prompt_config.get("instructions_prompt")
        self.single_image_prompt = prompt_config.get("single_image_prompt")
        self.composite_image_prompt = prompt_config.get("composite_image_prompt")
        self.context_template = prompt_config.get("context_template")
        self.orientation_template = prompt_config.get("orientation_template")
        self.format_retry_prompt = prompt_config.get("format_retry_prompt")
        self.short_retry_prompt = prompt_config.get("short_retry_prompt")
        self.short_description_max_words = prompt_config.get("short_description_max_words")
        
        self.described_folder_path = FileHelper.described_folder_path(folder_path, self.output_folder_name, self.no_copy)
        self.workbook_path = os.path.join(self.described_folder_path, self.workbook_filename)
        self.store = DescriptionStore(self.workbook_path)
        self.describer = None
        if not init_only:
            self.store.ensure_writable()
            self.describer = ImageDescriber(
                api_key=self.api_key,
                chatgpt_profile=config.get("_gid", {}).get("chatgpt_profile"),
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                system_prompt=self.system_prompt,
                instructions_prompt=self.instructions_prompt,
                single_image_prompt=self.single_image_prompt,
                composite_image_prompt=self.composite_image_prompt,
                context_template=self.context_template,
                format_retry_prompt=self.format_retry_prompt,
                short_retry_prompt=self.short_retry_prompt,
                short_description_max_words=self.short_description_max_words,
                max_image_megapixels=self.max_image_megapixels,
                orientation_template=self.orientation_template
            )
        self.progress_lock = Lock()

        # Set up logging based on verbosity
        if self.verbose:
            # Enable HTTP request logging and per-image upload notes in verbose mode
            for http_logger in HTTP_LOGGERS:
                logging.getLogger(http_logger).setLevel(logging.INFO)
            upload_logger.setLevel(logging.INFO)

    def entry_needs_description(self, entry: DescriptionRow) -> bool:
        """Return True when a stored row is missing or has unusable descriptions, logging why."""
        if not entry.short_desc or not entry.long_desc:
            return True
        problems = [
            f"short description {problem}"
            for problem in ImageDescriber.short_description_problems(
                entry.short_desc,
                self.short_description_max_words
            )
        ] + [
            f"long description {problem}"
            for problem in ImageDescriber.long_description_problems(entry.long_desc)
        ]
        if problems:
            logger.info(f"Regenerating {entry.original_filename}: {'; '.join(problems)}.")
        return bool(problems)

    def collect_image_files(
        self,
        include_existing: bool = False,
        skip_filenames: Optional[Set[str]] = None
    ) -> List[Tuple[str, str, str, str]]:
        """
        Collect image files that need processing.
        Returns a list of tuples: (filename, image_path, file_hash, context)
        """
        # Sort by name ignoring case, to mimic typical Explorer/Finder order
        all_files = sorted(os.listdir(self.folder_path), key=str.lower)
        
        tasks = []
        pending_hashes = set()
        
        # Identify which files need describing, preserving sorted order
        for filename in all_files:
            if filename.lower().endswith(VALID_EXTENSIONS):
                if skip_filenames and filename.lower() in skip_filenames:
                    continue
                image_path = os.path.join(self.folder_path, filename)
                file_hash = FileHelper.hash_file(image_path)
                entry = self.store.get_entry(file_hash)
                if entry and not include_existing and not self.entry_needs_description(entry):
                    continue
                # Skip if queued
                if file_hash in pending_hashes:
                    continue
                pending_hashes.add(file_hash)
                context = entry.context if entry else ""
                tasks.append((filename, image_path, file_hash, context))
        
        return tasks
    
    def process_image(self, task: Tuple[str, str, str, str]) -> Optional[ImageResult]:
        """Process a single image and return the result."""
        filename, image_path, file_hash, context = task
        if not self.describer:
            logger.error("Image describer is not initialized.")
            return None
        short_desc, long_desc = self.describer.describe_image(image_path, context)
        
        if short_desc == "Error":
            return None
        
        return ImageResult(
            original_filename=filename,
            image_path=image_path,
            file_hash=file_hash,
            short_desc=short_desc,
            long_desc=long_desc,
            context=context
        )

    @staticmethod
    def _strip_image_extension(name: str) -> str:
        """Remove a known image extension from the end of the name, if present."""
        lower = name.lower()
        for ext in VALID_EXTENSIONS:
            if lower.endswith(ext):
                return name[:-len(ext)]
        return name

    @classmethod
    def _normalize_base_name(cls, name: str) -> str:
        """Normalize a composite base name for matching."""
        return cls._strip_image_extension(name).lower()

    @staticmethod
    def _looks_like_composite_sequence(indexes: List[int], has_base_image: bool = False) -> bool:
        """
        Require composite parts to look like an intentional numbered sequence.

        This avoids treating camera filenames such as IMG_3392.jpeg as composite
        parts just because they end with an underscore and digits.
        """
        if not indexes:
            return False

        unique_indexes = sorted(set(indexes))
        if len(unique_indexes) != len(indexes):
            return False

        if unique_indexes[0] == 1:
            if len(unique_indexes) >= 2 and unique_indexes == list(range(1, len(unique_indexes) + 1)):
                return True
            return has_base_image and unique_indexes == [1]

        if unique_indexes[0] == 0:
            if len(unique_indexes) >= 2 and unique_indexes == list(range(len(unique_indexes))):
                return True
            return has_base_image and unique_indexes == [0]

        return False

    def _discover_composite_sets(self) -> List[Tuple[str, List[Tuple[int, str, str, str]]]]:
        """Discover composite sets from sequential underscore-numbered filenames."""
        pattern = re.compile(
            r"^(?P<base>.+)_(?P<index>\d+)\.([A-Za-z0-9]+)$",
            re.IGNORECASE
        )
        grouped: Dict[str, Dict[str, Any]] = {}
        all_filenames = [
            filename
            for filename in os.listdir(self.folder_path)
            if filename.lower().endswith(VALID_EXTENSIONS)
        ]
        filename_lookup: Dict[str, str] = {}
        for filename in all_filenames:
            lower = filename.lower()
            if lower not in filename_lookup:
                filename_lookup[lower] = filename
            match = pattern.match(filename)
            if not match:
                continue
            base = match.group("base")
            index = int(match.group("index"))
            image_path = os.path.join(self.folder_path, filename)
            file_hash = FileHelper.hash_file(image_path)
            base_key = base.lower()
            group = grouped.get(base_key)
            if group is None:
                group = {"base": base, "files": []}
                grouped[base_key] = group
            group["files"].append((index, filename, image_path, file_hash))

        composite_sets: List[Tuple[str, List[Tuple[int, str, str, str]]]] = []
        for group in grouped.values():
            indexed_files = list(group["files"])
            if not indexed_files:
                continue
            base = group["base"]
            base_lower = base.lower()
            base_file: Optional[Tuple[int, str, str, str]] = None
            for ext in VALID_EXTENSIONS:
                candidate_lower = f"{base_lower}{ext}"
                actual = filename_lookup.get(candidate_lower)
                if not actual:
                    continue
                image_path = os.path.join(self.folder_path, actual)
                file_hash = FileHelper.hash_file(image_path)
                base_file = (-1, actual, image_path, file_hash)
                break

            indexes = [index for index, _filename, _path, _file_hash in indexed_files]
            if not self._looks_like_composite_sequence(indexes, has_base_image=base_file is not None):
                continue

            files = list(indexed_files)
            if base_file is not None:
                files.append(base_file)
            files.sort(key=lambda item: (item[0], item[1].lower()))
            composite_sets.append((group["base"], files))

        composite_sets.sort(key=lambda item: item[0].lower())
        return composite_sets

    @staticmethod
    def _preferred_composite_name(
        base_name: str,
        files: List[Tuple[int, str, str, str]]
    ) -> str:
        """Choose the composite row's OriginalFilename, including an extension."""
        for index, filename, _path, _hash in files:
            if index == -1:
                return filename
        first_name = files[0][1]
        _, ext = os.path.splitext(first_name)
        return f"{base_name}{ext}" if ext else base_name

    @staticmethod
    def _compute_composite_hash(files: List[Tuple[int, str, str, str]]) -> str:
        """Compute a hash from the ordered list of composite file hashes."""
        sha1 = hashlib.sha1()
        for _index, filename, _path, file_hash in files:
            sha1.update(f"{filename}\t{file_hash}\n".encode("utf-8"))
        return sha1.hexdigest()

    def collect_composite_tasks(
        self
    ) -> Tuple[List[Tuple[DescriptionRow, List[Tuple[int, str, str, str]], str]], Set[str]]:
        """Collect composite tasks and the filenames they cover."""
        if self.no_composites:
            return [], set()

        tasks = []
        skip_filenames: Set[str] = set()
        composite_sets = self._discover_composite_sets()
        composite_entries = self.store.get_composite_entries()
        entry_by_base = {}
        for entry in composite_entries:
            key = self._normalize_base_name(entry.original_filename)
            if key not in entry_by_base:
                entry_by_base[key] = entry
        discovered_bases: Set[str] = set()

        for base_name, files in composite_sets:
            base_key = self._normalize_base_name(base_name)
            discovered_bases.add(base_key)
            entry = entry_by_base.get(base_key)
            preferred_name = self._preferred_composite_name(base_name, files)
            if entry is None:
                entry = DescriptionRow(
                    original_filename=preferred_name,
                    short_desc="",
                    long_desc="",
                    context="",
                    composite=True,
                    file_hash=""
                )
                self.store.entries.append(entry)
            else:
                entry.composite = True
                if self._strip_image_extension(entry.original_filename) == entry.original_filename:
                    entry.original_filename = preferred_name

            for _index, filename, _path, _file_hash in files:
                skip_filenames.add(filename.lower())

            composite_hash = self._compute_composite_hash(files)
            previous_hash = entry.file_hash
            if not self.entry_needs_description(entry) and previous_hash == composite_hash:
                continue
            tasks.append((entry, files, composite_hash))

        for entry in composite_entries:
            base_key = self._normalize_base_name(entry.original_filename)
            if base_key not in discovered_bases:
                logger.warning(f"No composite files found for base name '{entry.original_filename}'.")

        return tasks, skip_filenames

    def process_composite_task(
        self,
        task: Tuple[DescriptionRow, List[Tuple[int, str, str, str]], str]
    ) -> Optional[CompositeResult]:
        """Process a composite image set and return the result."""
        entry, files, composite_hash = task
        if not self.describer:
            logger.error("Image describer is not initialized.")
            return None
        image_paths = [path for _index, _filename, path, _hash in files]
        short_desc, long_desc = self.describer.describe_images(image_paths, entry.context)
        if short_desc == "Error":
            return None
        return CompositeResult(
            entry=entry,
            composite_hash=composite_hash,
            short_desc=short_desc,
            long_desc=long_desc
        )

    @staticmethod
    def _job_label(kind: str) -> str:
        """Return a user-facing label for a queued processing job."""
        return "composite row" if kind == "composite" else "image"

    def _process_job(self, kind: str, task: Any) -> Optional[Any]:
        """Process a queued image or composite task."""
        if kind == "image":
            return self.process_image(task)
        return self.process_composite_task(task)

    def _handle_job_result(self, kind: str, result: Any) -> None:
        """Apply a completed image or composite result."""
        if kind == "image":
            self.handle_image_result(result)
        else:
            self.handle_composite_result(result)

    def _reserve_image_rows(self, tasks: List[Tuple[str, str, str, str]]) -> None:
        """Reserve workbook rows for image tasks in task order."""
        for filename, _image_path, file_hash, context in tasks:
            self.store.upsert_entry(
                orig_filename=filename,
                short_desc="",
                long_desc="",
                context=context,
                file_hash=file_hash
            )

    def discover_composites(self) -> List[Tuple[str, List[str]]]:
        """Discover composite sets from sequential underscore-numbered filenames."""
        composites: List[Tuple[str, List[str]]] = []
        if self.no_composites:
            return composites
        for base_name, files in self._discover_composite_sets():
            composites.append((base_name, [filename for _index, filename, _path, _hash in files]))
        return composites

    def show_composites(self) -> None:
        """Print composite base names and their matching files."""
        if self.no_composites:
            logger.info("Composite detection is disabled.")
            return
        composites = self.discover_composites()
        if not composites:
            logger.info("No composites found.")
            return
        for base_name, files in composites:
            logger.info(f"{base_name}:")
            for filename in files:
                logger.info(f"  - {filename}")

    def handle_composite_result(self, result: CompositeResult) -> None:
        """Update the workbook row for a composite result (no file copying)."""
        short_desc = FileHelper.sanitize_filename(result.short_desc)
        result.entry.short_desc = short_desc
        result.entry.long_desc = result.long_desc
        self.store.update_entry_hash(result.entry, result.composite_hash)

    def handle_image_result(self, result: ImageResult) -> None:
        """
        Handle the image processing result - copy file and add to the workbook.
        """
        # Sanitize short_desc for file naming
        short_desc = FileHelper.sanitize_filename(result.short_desc)

        if self.no_copy:
            self.store.upsert_entry(
                result.original_filename,
                short_desc,
                result.long_desc,
                result.context,
                result.file_hash
            )
            return

        FileHelper.ensure_folder(self.described_folder_path)

        # Build new filename
        ext = FileHelper.copy_extension(result.image_path)
        base_name = short_desc
        new_image_name = f"{base_name}{ext}"
        new_image_path = os.path.join(self.described_folder_path, new_image_name)
        
        # Handle collisions - limit to 100 attempts to avoid infinite loop
        counter = 2
        max_attempts = 100
        while os.path.exists(new_image_path) and counter <= max_attempts:
            alt_name = f"{base_name} {counter}{ext}"
            alt_path = os.path.join(self.described_folder_path, alt_name)
            if not os.path.exists(alt_path):
                new_image_name = alt_name
                new_image_path = alt_path
                break
            counter += 1
        
        # If we couldn't find a non-colliding name, skip this file
        if counter > max_attempts:
            logger.warning(f"Could not find unique name for {result.image_path} after {max_attempts} attempts. Skipping.")
            return
        
        try:
            FileHelper.write_described_copy(
                result.image_path,
                new_image_path,
                result.long_desc.translate(SMART_PUNCTUATION_TRANSLATION)
            )
        except Exception as e:
            logger.error(f"Error copying {result.image_path} to {new_image_path}: {str(e)}")
            return
        
        # Final short name is the new image's base
        final_short_name = os.path.splitext(new_image_name)[0]
        
        # Add to the workbook
        self.store.upsert_entry(
            result.original_filename,
            final_short_name,
            result.long_desc,
            result.context,
            result.file_hash
        )
    
    def process_all(self) -> None:
        """Process all images in the folder."""
        composite_tasks, skip_filenames = self.collect_composite_tasks()
        tasks = self.collect_image_files(skip_filenames=skip_filenames)
        jobs: List[Tuple[str, Any]] = (
            [("image", task) for task in tasks]
            + [("composite", task) for task in composite_tasks]
        )
        total_count = len(tasks) + len(composite_tasks)
        composite_count = len(composite_tasks)
        single_image_count = len(tasks)
        composite_image_count = sum(len(files) for _entry, files, _hash in composite_tasks)
        total_images = single_image_count + composite_image_count
        def _label(count: int, singular: str) -> str:
            return singular if count == 1 else f"{singular}s"

        row_label = _label(total_count, "row") if composite_count else _label(total_count, "image")
        
        if total_count == 0:
            self.store.write_all()
            logger.info("No new images to process.")
            return

        if composite_count:
            logger.info(
                "Processing "
                f"{total_count} {row_label} "
                f"({single_image_count} {_label(single_image_count, 'single image')}, "
                f"{composite_count} {_label(composite_count, 'composite row')}, "
                f"{total_images} {_label(total_images, 'image')} total)..."
            )
        else:
            logger.info(f"Processing {total_count} {row_label}...")

        # We'll use this to track progress
        done_count = 0
        if self.temperature is not None and self.temperature != 1.0 and jobs:
            preflight_kind, preflight_task = jobs.pop(0)
            if preflight_kind == "image":
                self._reserve_image_rows([preflight_task])
            logger.info(f"Checking temperature support with first {self._job_label(preflight_kind)}...")
            result = self._process_job(preflight_kind, preflight_task)
            done_count += 1
            logger.info(f"{done_count} of {total_count} {row_label}")
            if result:
                self._handle_job_result(preflight_kind, result)

        self._reserve_image_rows([task for kind, task in jobs if kind == "image"])

        try:
            # Parallel describing
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_kind = {}
                for kind, task in jobs:
                    future_to_kind[executor.submit(self._process_job, kind, task)] = kind
                
                fatal_error = None
                for future in as_completed(future_to_kind):
                    if future.cancelled():
                        continue
                    result = None
                    try:
                        result = future.result()
                    except (UnsupportedModelParameterError, ChatGPTError) as exc:
                        if fatal_error is None:
                            fatal_error = exc
                            for pending_future in future_to_kind:
                                pending_future.cancel()
                        continue
                    except Exception as e:
                        logger.error(f"Error processing image task: {str(e)}")

                    with self.progress_lock:
                        done_count += 1
                        logger.info(f"{done_count} of {total_count} {row_label}")

                    if result:
                        kind = future_to_kind[future]
                        self._handle_job_result(kind, result)
                if fatal_error:
                    raise fatal_error
        finally:
            # Rewrite the workbook with updated entries, including successful results before any failure.
            self.store.write_all()
        logger.info(f"Processed {done_count} {row_label}.")

    def init_workbook(self, force: bool = False) -> None:
        """Create or refresh the workbook with hashes and empty descriptions/context."""
        all_files = sorted(os.listdir(self.folder_path), key=str.lower)
        pending_hashes = set()
        existing_entries = [] if force else list(self.store.entries)
        existing_by_hash: Dict[str, DescriptionRow] = {}
        existing_singles_by_filename: Dict[str, DescriptionRow] = {}
        existing_composites_by_base: Dict[str, DescriptionRow] = {}
        matched_existing_ids: Set[int] = set()

        for entry in existing_entries:
            if entry.file_hash and entry.file_hash not in existing_by_hash:
                existing_by_hash[entry.file_hash] = entry
            if entry.composite:
                base_key = self._normalize_base_name(entry.original_filename)
                if base_key and base_key not in existing_composites_by_base:
                    existing_composites_by_base[base_key] = entry
            else:
                filename_key = entry.original_filename.lower()
                if filename_key and filename_key not in existing_singles_by_filename:
                    existing_singles_by_filename[filename_key] = entry

        new_entries: List[DescriptionRow] = []
        new_entries_by_hash: Dict[str, DescriptionRow] = {}

        def add_entry(entry: DescriptionRow) -> None:
            new_entries.append(entry)
            if entry.file_hash and entry.file_hash not in new_entries_by_hash:
                new_entries_by_hash[entry.file_hash] = entry

        def refreshed_entry(
            existing: Optional[DescriptionRow],
            orig_filename: str,
            file_hash: str,
            composite: bool,
            preserve_descriptions: bool
        ) -> DescriptionRow:
            if existing is not None:
                matched_existing_ids.add(id(existing))
            return DescriptionRow(
                original_filename=orig_filename,
                short_desc=existing.short_desc if existing and preserve_descriptions else "",
                long_desc=existing.long_desc if existing and preserve_descriptions else "",
                context=existing.context if existing else "",
                composite=composite,
                file_hash=file_hash
            )

        total_count = 0
        skip_filenames: Set[str] = set()
        if not self.no_composites:
            for base_name, files in self._discover_composite_sets():
                for _index, filename, _path, _file_hash in files:
                    skip_filenames.add(filename.lower())
                composite_hash = self._compute_composite_hash(files)
                preferred_name = self._preferred_composite_name(base_name, files)
                existing = existing_by_hash.get(composite_hash)
                preserve_descriptions = existing is not None
                if existing is None:
                    existing = existing_composites_by_base.get(self._normalize_base_name(base_name))
                    if existing is None:
                        existing = existing_composites_by_base.get(self._normalize_base_name(preferred_name))
                total_count += 1
                add_entry(
                    refreshed_entry(
                        existing=existing,
                        orig_filename=preferred_name,
                        file_hash=composite_hash,
                        composite=True,
                        preserve_descriptions=preserve_descriptions
                    )
                )

        for filename in all_files:
            if not filename.lower().endswith(VALID_EXTENSIONS):
                continue
            if filename.lower() in skip_filenames:
                continue
            image_path = os.path.join(self.folder_path, filename)
            file_hash = FileHelper.hash_file(image_path)
            if file_hash in pending_hashes:
                continue
            pending_hashes.add(file_hash)
            existing = existing_by_hash.get(file_hash)
            preserve_descriptions = existing is not None
            if existing is None:
                existing = existing_singles_by_filename.get(filename.lower())
            total_count += 1
            add_entry(
                refreshed_entry(
                    existing=existing,
                    orig_filename=filename,
                    file_hash=file_hash,
                    composite=False,
                    preserve_descriptions=preserve_descriptions
                )
            )

        if total_count == 0:
            logger.info("No images found to initialize.")
            return

        preserved_count = 0
        if not force:
            for entry in existing_entries:
                if id(entry) in matched_existing_ids:
                    continue
                preserved_count += 1
                add_entry(entry)

        self.store.entries = new_entries
        self.store.entries_by_hash = new_entries_by_hash
        self.store.write_all()
        logger.info(f"Initialized workbook for {total_count} rows.")
        if preserved_count:
            logger.info(f"Preserved {preserved_count} existing unmatched rows.")


class Updater:
    """Brings a GID folder installed from the GitHub ZIP up to date, as Update GID.bat does.

    The ZIP of the main branch is small, so it is downloaded and compared file by file
    with this folder: no version numbers to keep in step. Files in the ZIP replace the
    folder's copies; anything else in the folder (config.json, extra prompts) is kept.
    Sign-in and the Python environment live outside the folder and are not touched.
    """

    ZIP_URL = "https://github.com/Prime-Access-Consulting/gid/archive/refs/heads/main.zip"

    def __init__(self, install_dir: Optional[str] = None):
        self.install_dir = os.path.abspath(install_dir or os.path.dirname(os.path.abspath(__file__)))

    def can_update(self) -> bool:
        """A git checkout is kept up to date with git, not by replacing its files."""
        return not os.path.exists(os.path.join(self.install_dir, ".git"))

    def download(self) -> Dict[str, bytes]:
        import httpx
        try:
            response = httpx.get(self.ZIP_URL, follow_redirects=True, timeout=60)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ValueError("GID could not download the latest version. Check your internet connection "
                             "and try again.") from exc
        return self.files_in(response.content)

    @staticmethod
    def files_in(archive: bytes) -> Dict[str, bytes]:
        """Map each file's path inside the GID folder (forward slashes) to its contents."""
        files: Dict[str, bytes] = {}
        try:
            with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
                for info in bundle.infolist():
                    if info.is_dir():
                        continue
                    # GitHub puts everything in one top folder, such as gid-main/.
                    parts = info.filename.split("/")[1:]
                    if (not parts or "\\" in info.filename or ":" in info.filename
                            or any(part in ("", ".", "..") for part in parts)):
                        raise ValueError(f"unexpected path {info.filename!r}")
                    files["/".join(parts)] = bundle.read(info)
        except (zipfile.BadZipFile, ValueError) as exc:
            raise ValueError("The download was not a GID ZIP. Try again later.") from exc
        if "gid.py" not in files:
            raise ValueError("The download was not a GID ZIP. Try again later.")
        return files

    def _path(self, relative: str) -> str:
        return os.path.join(self.install_dir, *relative.split("/"))

    def changed_files(self, files: Dict[str, bytes]) -> List[str]:
        """Return the files that are new or differ from this folder's copies."""
        changed = []
        for relative, data in files.items():
            try:
                with open(self._path(relative), "rb") as current:
                    if current.read() == data:
                        continue
            except OSError:
                pass
            changed.append(relative)
        return sorted(changed)

    def apply(self, files: Dict[str, bytes], changed: List[str]) -> None:
        """Write every changed file beside its target first, then swap them all in."""
        if not self.can_update():
            raise ValueError("This copy of GID is a git checkout. Update it with git pull instead.")
        staged = []
        try:
            for relative in changed:
                target = self._path(relative)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target + ".gid-update", "wb") as handle:
                    handle.write(files[relative])
                staged.append(target)
        except OSError:
            for target in staged:
                with suppress(OSError):
                    os.remove(target + ".gid-update")
            raise
        for target in staged:
            os.replace(target + ".gid-update", target)


class CLI:
    """Command-line interface handler."""
    
    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Return the argument parser, also used by gid_gui.py to get default options."""
        parser = argparse.ArgumentParser(
            description="Describe images with OpenAI. For folders, writes a descriptions.xlsx workbook with columns:\n"
                        "OriginalFilename, ShortDescription, LongDescription, Context, Composite, SHA1.\n"
                        "For single image files, outputs descriptions directly."
        )
        accounts = parser.add_mutually_exclusive_group()
        accounts.add_argument("--login", nargs="?", const="", metavar="PROFILE",
                              help="Sign in with ChatGPT in your browser. Optionally name a separate account profile.")
        accounts.add_argument("--logout", action="store_true", help="Sign out of the active GID ChatGPT profile.")
        accounts.add_argument("--auth-status", action="store_true", help="Show the selected billing method and saved ChatGPT profiles.")
        accounts.add_argument("-i", "--interactive", "--guided", action="store_true",
                              help="Choose an image or folder interactively. Uses ChatGPT sign-in unless API-key billing is selected.")
        parser.add_argument("--auth", choices=("chatgpt", "api-key"), help="Select the billing method for this run.")
        parser.add_argument(
            "path",
            nargs="?",
            help=(
                "Path to folder or single image file. With --recurse, this must be "
                "a bare folder name to find."
            )
        )
        parser.add_argument(
            "--recurse",
            action="store_true",
            help=(
                "Recursively process image-containing folders from the current directory. "
                "An optional positional value filters by folder name."
            )
        )
        parser.add_argument(
            "-t", "--temperature",
            type=float,
            help="Sampling temperature for OpenAI (default=1.0)."
        )
        parser.add_argument(
            "-l", "--length",
            type=int,
            help="Max tokens (default=4000)."
        )
        parser.add_argument(
            "-n", "--no-copy",
            action="store_true",
            help="If provided, do NOT copy files to the output folder (folder mode only)."
        )
        parser.add_argument(
            "-k", "--api-key",
            type=str,
            help="OpenAI API key (overrides config file and environment variable)."
        )
        parser.add_argument(
            "-w", "--workers",
            type=int,
            help="Maximum number of concurrent workers in folder mode (0=auto, default=0)."
        )
        parser.add_argument(
            "-v", "--verbose",
            action="store_true",
            help="Enable verbose output including HTTP requests."
        )
        parser.add_argument(
            "-c", "--config",
            type=str,
            help="Path to the configuration file (default: config.json in the folder being described, then next to gid.py, then ~/.config/gid/config.json)"
        )
        parser.add_argument(
            "--init", "--init-tsv",
            dest="init",
            action="store_true",
            help="Create the workbook with hashes and empty descriptions/context, without calling the API (folder mode only; use --composites to include composite rows)."
        )
        parser.add_argument(
            "--force-init", "--force-init-tsv",
            dest="force_init",
            action="store_true",
            help="Reset the workbook when using --init instead of preserving existing rows/context."
        )
        composite_group = parser.add_mutually_exclusive_group()
        composite_group.add_argument(
            "--composites",
            action="store_true",
            help="Enable automatic composite detection (folder mode only)."
        )
        composite_group.add_argument(
            "--no-composites",
            action="store_true",
            help="Disable automatic composite detection (default; useful to override config)."
        )
        parser.add_argument(
            "--show-composites",
            action="store_true",
            help="List discovered composite sets and their matching files (folder mode only; no API calls or output writes)."
        )
        parser.add_argument(
            "--write-sample-config",
            nargs="?",
            const="config.json.sample",
            metavar="PATH",
            help="Write built-in defaults to a sample config file and exit (default: config.json.sample)."
        )
        parser.add_argument(
            "-m", "--model",
            type=str,
            help=f"OpenAI model ID to send to the API (default: {DEFAULT_MODEL})."
        )
        parser.add_argument(
            "-p", "--prompt",
            type=str,
            metavar="NAME",
            help="System prompt file name from a prompts/ directory (for example: web for prompts/web.md)."
        )
        reasoning_group = parser.add_mutually_exclusive_group()
        reasoning_group.add_argument(
            "--reasoning-effort",
            choices=REASONING_EFFORT_VALUES,
            help=(
                f"Reasoning effort for supported models (default: {DEFAULT_REASONING_EFFORT}). "
                f"Choices: {', '.join(REASONING_EFFORT_VALUES)}."
            )
        )
        reasoning_group.add_argument(
            "--no-reasoning",
            action="store_true",
            help="Do not send a reasoning parameter; use this for models that do not support reasoning."
        )
        return parser

    @staticmethod
    def parse_args() -> argparse.Namespace:
        """Parse command-line arguments."""
        parser = CLI.build_parser()

        # If user didn't supply any arguments, show help and exit
        if len(sys.argv) == 1:
            parser.print_help(sys.stderr)
            sys.exit(1)
        
        args = parser.parse_args()
        if args.interactive and (args.recurse or args.write_sample_config):
            parser.error("--interactive accepts one image or folder. Run --recurse and --write-sample-config separately.")
        if args.login is not None or args.logout or args.auth_status:
            if any(value != parser.get_default(key) for key, value in vars(args).items()
                   if key not in ("login", "logout", "auth_status")):
                parser.error("Run account commands separately from image-processing options.")
            if args.login and not re.fullmatch(r"[\w.-]{1,64}", args.login):
                parser.error("Profile names accept up to 64 letters, digits, periods, underscores, or hyphens.")
        if args.auth == "chatgpt" and args.api_key:
            parser.error("--auth chatgpt cannot be combined with --api-key")
        if args.force_init and not args.init:
            parser.error("--force-init requires --init")
        if args.write_sample_config and (args.init or args.show_composites):
            parser.error("--write-sample-config cannot be combined with folder no-API actions")
        if args.length is not None and args.length < 1:
            parser.error("--length must be at least 1")
        if args.show_composites and args.no_composites:
            parser.error("--show-composites cannot be combined with --no-composites")
        if args.workers is not None and args.workers < 0:
            parser.error("--workers must be 0 for auto or at least 1")
        if args.temperature is not None and args.temperature < 0:
            parser.error("--temperature must be non-negative")
        return args
    
    @staticmethod
    def get_config(args: argparse.Namespace, target_path: Optional[str] = None) -> Dict[str, Any]:
        """Load config from file and override with command line args."""
        target_dir = Config.target_dir_for(target_path if target_path is not None else args.path)
        config_path = args.config or Config.find_config_file(target_dir)
        try:
            config = Config.load_config(config_path, require_exists=bool(args.config))
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {str(e)}", file=sys.stderr)
            sys.exit(1)

        config.setdefault("api", {})
        config.setdefault("parameters", {})
        config.setdefault("processing", {})
        config.setdefault("output", {})
        config.setdefault("prompt", {})
        config["_gid"] = {
            "prompt_dirs": Config.prompt_dirs(target_dir, config_path),
            "required_prompt_reference_fields": []
        }

        # Override with command line args
        if args.api_key:
            config["api"]["api_key"] = args.api_key
        if args.model:
            config["api"]["model"] = args.model
        if args.prompt:
            config["prompt"]["system_prompt"] = args.prompt
            config["_gid"]["required_prompt_reference_fields"].append("system_prompt")
        if args.reasoning_effort:
            config["parameters"]["reasoning_effort"] = args.reasoning_effort
        if args.no_reasoning:
            config["parameters"]["reasoning_effort"] = None
        if args.temperature is not None:
            config["parameters"]["temperature"] = args.temperature
        if args.length is not None:
            config["parameters"]["max_tokens"] = args.length
        if args.no_copy:
            config["processing"]["no_copy"] = True
        if args.composites or args.show_composites:
            config["processing"]["no_composites"] = False
        if args.no_composites:
            config["processing"]["no_composites"] = True
        if args.workers is not None:
            config["processing"]["max_workers"] = args.workers
        if args.verbose:
            config["processing"]["verbose"] = True

        # Check for API key in environment if not in config or args
        if config["api"].get("api_key") == "...":
            config["api"]["api_key"] = ""
        if not config["api"].get("api_key"):
            config["api"]["api_key"] = os.environ.get("OPENAI_API_KEY", "")

        try:
            config["api"]["model"] = Config.normalize_model_name(config["api"].get("model"))
            config["parameters"]["reasoning_effort"] = Config.normalize_reasoning_effort(
                config["parameters"].get("reasoning_effort")
            )
            Config.normalize_max_workers(config["processing"].get("max_workers"))
            config["processing"]["max_image_megapixels"] = Config.normalize_max_image_megapixels(
                config["processing"].get("max_image_megapixels", DEFAULT_MAX_IMAGE_MEGAPIXELS)
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {str(e)}", file=sys.stderr)
            sys.exit(1)

        return config
    
    @staticmethod
    def process_single_image(image_path: str, config: Dict[str, Any]) -> None:
        """Process a single image file and output descriptions directly."""
        short_desc, long_desc = CLI.describe_single_image(image_path, config)

        if short_desc == "Error":
            print(f"Error: {long_desc}")
            sys.exit(1)

        print(short_desc)
        print(long_desc)

    @staticmethod
    def describe_single_image(image_path: str, config: Dict[str, Any]) -> Tuple[str, str]:
        """Return (short, long) for one image, or ("Error", message) on failure. Writes no files."""
        Config.validate_prompt_config(config)
        if config["processing"]["verbose"]:
            # Enable HTTP request logging and per-image upload notes in verbose mode
            for http_logger in HTTP_LOGGERS:
                logging.getLogger(http_logger).setLevel(logging.INFO)
            upload_logger.setLevel(logging.INFO)

        describer = ImageDescriber(
            api_key=config["api"]["api_key"],
            chatgpt_profile=config.get("_gid", {}).get("chatgpt_profile"),
            model=config["api"]["model"],
            temperature=config["parameters"]["temperature"],
            max_tokens=config["parameters"]["max_tokens"],
            reasoning_effort=config["parameters"].get("reasoning_effort"),
            system_prompt=config["prompt"]["system_prompt"],
            instructions_prompt=config["prompt"]["instructions_prompt"],
            single_image_prompt=config["prompt"]["single_image_prompt"],
            composite_image_prompt=config["prompt"]["composite_image_prompt"],
            context_template=config["prompt"]["context_template"],
            format_retry_prompt=config["prompt"]["format_retry_prompt"],
            short_retry_prompt=config["prompt"]["short_retry_prompt"],
            short_description_max_words=config["prompt"]["short_description_max_words"],
            max_image_megapixels=config["processing"].get("max_image_megapixels", DEFAULT_MAX_IMAGE_MEGAPIXELS),
            orientation_template=config["prompt"].get("orientation_template")
        )

        return describer.describe_image(image_path)

    @staticmethod
    def is_no_api_mode(args: argparse.Namespace) -> bool:
        """Return True for modes that do not call the OpenAI API."""
        return args.init or args.show_composites

    @staticmethod
    def select_auth(args: argparse.Namespace, config: Dict[str, Any]) -> None:
        """Resolve billing once per target, before any image is sent."""
        if CLI.is_no_api_mode(args):
            return
        if not args.api_key and args.auth != "api-key":
            state = ChatGPTLogin().read()
            name = state["active"]
            if name or args.auth == "chatgpt":
                profile = state["profiles"].get(name, {})
                tokens = profile.get("tokens", {})
                if ChatGPTLogin.PLAN_SCOPE not in tokens.get("scopes", []):
                    raise ChatGPTError("Run python gid.py --login and enable ChatGPT plan usage, "
                                       "or select --auth api-key for API billing.")
                defaults = Config.DEFAULT_CONFIG["parameters"]
                if (args.length is not None or args.temperature is not None
                        or any(config["parameters"][p] != defaults[p] for p in ("max_tokens", "temperature"))):
                    raise ChatGPTError("ChatGPT plan usage does not support --length or --temperature. "
                                       "Use the default config values and omit these flags, or choose --auth api-key.")
                config["_gid"]["chatgpt_profile"] = name
                logger.info(f"Using ChatGPT plan: {name} ({profile.get('email') or 'verified account'}).")
                return
        if not config["api"].get("api_key"):
            raise ValueError("OpenAI API key not provided. Use --login for ChatGPT plan usage, "
                             "or supply an API key with OPENAI_API_KEY, --api-key, or config.json.")

    @staticmethod
    def process_folder(folder_path: str, args: argparse.Namespace, config: Dict[str, Any]) -> None:
        """Run the requested folder-mode action for one folder."""
        if args.show_composites or args.init:
            processor = ImageProcessor(
                folder_path=folder_path,
                config=config,
                init_only=True
            )
            if args.show_composites:
                processor.show_composites()
            if args.init:
                processor.init_workbook(force=args.force_init)
                if args.interactive:
                    print(f"Descriptions workbook: {os.path.abspath(processor.workbook_path)}")
            return

        processor = ImageProcessor(
            folder_path=folder_path,
            config=config
        )
        processor.process_all()
        if args.interactive:
            print(f"Descriptions workbook: {os.path.abspath(processor.workbook_path)}")

    @staticmethod
    def _path_has_separator(path: str) -> bool:
        """Return True if a path string contains a platform or common separator."""
        return "/" in path or "\\" in path

    @staticmethod
    def _recurse_root_and_match(path: Optional[str]) -> Tuple[str, Optional[str]]:
        """Resolve --recurse semantics into cwd plus an optional folder-name filter."""
        if not path:
            return os.getcwd(), None

        if path in (".", "..") or os.path.isabs(path) or CLI._path_has_separator(path):
            raise ValueError(
                "--recurse only accepts a bare folder name filter, such as 'final'. "
                "To recurse from another location, cd there first and run gid.py --recurse."
            )

        return os.getcwd(), path

    @staticmethod
    def _has_direct_images(folder_path: str) -> bool:
        """Return True if a folder directly contains image files."""
        try:
            return any(
                filename.lower().endswith(VALID_EXTENSIONS)
                for filename in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, filename))
            )
        except OSError:
            return False

    @staticmethod
    def discover_recurse_folders(args: argparse.Namespace) -> List[str]:
        """Discover recursive target folders in deterministic order."""
        root, match_name = CLI._recurse_root_and_match(args.path)
        match_name_lower = match_name.lower() if match_name else None
        folders = []

        for current, dirnames, _filenames in os.walk(root):
            dirnames[:] = sorted(
                [
                    dirname for dirname in dirnames
                    if dirname.lower() not in RECURSE_SKIP_DIR_NAMES
                    and not dirname.startswith(".")
                ],
                key=str.lower
            )
            current_name = os.path.basename(current)
            if match_name_lower and current_name.lower() != match_name_lower:
                continue
            if CLI._has_direct_images(current):
                folders.append(current)

        return folders

    @staticmethod
    def process_recurse(args: argparse.Namespace) -> None:
        """Run folder-mode processing recursively."""
        folders = CLI.discover_recurse_folders(args)
        if not folders:
            logger.info("No matching folders with direct image files found.")
            return

        logger.info(f"Recursive mode found {len(folders)} folder{'s' if len(folders) != 1 else ''}.")
        for index, folder_path in enumerate(folders, start=1):
            logger.info(f"[{index} of {len(folders)}] {folder_path}")
            config = CLI.get_config(args, target_path=folder_path)
            CLI.select_auth(args, config)
            CLI.process_folder(folder_path, args, config)

    @staticmethod
    def interactive_path(login: Optional[ChatGPTLogin]) -> Optional[str]:
        print("Choose what to describe.")
        sign_in_option = "S. Sign in again\n" if login else ""
        while True:
            try:
                choice = input("1. Browse for an image\n2. Browse for a folder\n"
                               f"{sign_in_option}You can also paste a path. Press Enter to finish.\n> ").strip()
            except EOFError:
                return None
            if not choice:
                return None
            if login and choice.lower() == "s":
                login.login("")
                continue
            if choice in ("1", "2"):
                try:
                    import tkinter as tk
                    from tkinter import filedialog
                except ImportError:
                    print("The file picker is unavailable. Paste the path from File Explorer.")
                    continue
                try:
                    root = tk.Tk()
                    try:
                        root.withdraw()
                        if choice == "1":
                            patterns = " ".join("*" + ext for ext in VALID_EXTENSIONS)
                            choice = filedialog.askopenfilename(parent=root, title="Choose an image to describe",
                                                                filetypes=[("Images", patterns)])
                        else:
                            choice = filedialog.askdirectory(parent=root, title="Choose a folder of images", mustexist=True)
                    finally:
                        root.destroy()
                except tk.TclError:
                    print("The file picker is unavailable. Paste the path from File Explorer.")
                    continue
                if not choice:
                    continue
            path = os.path.expanduser(choice.strip('"'))
            if os.path.isdir(path) or (os.path.isfile(path) and path.lower().endswith(VALID_EXTENSIONS)):
                return path
            print("GID could not find an image or folder at that path. Choose or paste another.")

    @staticmethod
    def run() -> None:
        """Run the command-line interface."""
        args = CLI.parse_args()

        if args.interactive:
            login = None
            if not CLI.is_no_api_mode(args) and args.auth != "api-key" and not args.api_key:
                login = ChatGPTLogin()
                profile = login.read()["active"]
                try:
                    login.access_token(profile)
                except ChatGPTSignInRequired:
                    print("Sign in to ChatGPT in your browser, then return here.")
                    login.login(profile)
                args.auth = "chatgpt"
            args.path = args.path or CLI.interactive_path(login)
            if not args.path:
                return

        if args.login is not None or args.logout or args.auth_status:
            login = ChatGPTLogin()
            if args.login is not None:
                login.login(args.login)
            elif args.logout:
                login.logout()
            else:
                state = login.read()
                active = state["active"]
                if active:
                    print(f"Default billing method: ChatGPT plan (profile {active}).")
                else:
                    print("Default billing method: API key when configured.")
                for name, profile in state["profiles"].items():
                    tokens = profile.get("tokens")
                    status = "signed out"
                    if tokens:
                        status = "plan usage enabled" if login.PLAN_SCOPE in tokens["scopes"] else "plan usage disabled"
                    print(f"{name} ({profile.get('email') or 'account unverified'}): {status}")
                if active:
                    print(f"Manage plan usage at {login.USAGE}.")
            return

        if args.write_sample_config:
            Config.write_sample_config(args.write_sample_config)
            logger.info(f"Wrote sample config to {args.write_sample_config}")
            return

        if args.recurse:
            try:
                CLI.process_recurse(args)
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {str(e)}", file=sys.stderr)
                sys.exit(1)
            return

        # If user didn't supply the path argument, show usage and exit
        if not args.path:
            print("Error: Path to folder or image file is required.", file=sys.stderr)
            sys.exit(1)

        # Get configuration
        config = CLI.get_config(args)

        try:
            CLI.select_auth(args, config)
            # Check if path is a directory or a file
            if os.path.isdir(args.path):
                CLI.process_folder(args.path, args, config)
            elif os.path.isfile(args.path) and args.path.lower().endswith(VALID_EXTENSIONS):
                if args.init:
                    print("Error: --init is only supported for folder mode.", file=sys.stderr)
                    sys.exit(1)
                if args.show_composites:
                    print("Error: --show-composites is only supported for folder mode.", file=sys.stderr)
                    sys.exit(1)
                # Process single image
                CLI.process_single_image(
                    image_path=args.path,
                    config=config
                )
            else:
                print(f"Error: '{args.path}' is not a valid directory or image file.", file=sys.stderr)
                sys.exit(1)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {str(e)}", file=sys.stderr)
            sys.exit(1)


def main():
    """Main entry point."""
    try:
        CLI.run()
    except (ChatGPTError, OSError, ImportError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        sys.exit("Cancelled.")


if __name__ == "__main__":
    main()
