import base64
import hashlib
import http.client
import io
import json
import logging
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from openai import OpenAI
from openpyxl import load_workbook
from PIL import Image

import gid


class PlanTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": ""})
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.replace(gid.Config, "user_config_dir", return_value=str(self.root / "settings"))
        self.login = gid.ChatGPTLogin()
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
        self.replace(jwt.PyJWKClient, "fetch_data", return_value={"keys": [dict(jwk, kid="test")]})

    def replace(self, obj, attr, **kwargs):
        p = patch.object(obj, attr, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def token(self, nonce, **claims):
        payload = dict(iss=self.login.ISSUER, sub="test-user", aud="issued", iat=int(time.time()),
                       exp=int(time.time()) + 3600, nonce=nonce, email="tester@example.invalid")
        return jwt.encode(dict(payload, **claims), self.key, algorithm="RS256", headers={"kid": "test"})

    def call_cli(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["gid.py", *map(str, args)]), redirect_stdout(output), redirect_stderr(io.StringIO()):
            gid.CLI.run()
        return output.getvalue()

    def connect(self, granted=True):
        """Drive the real loopback callback, PKCE and ID-token validation without a real account."""
        observed = {}
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)

        def browser(url):
            launch = urlsplit(url)
            conn = http.client.HTTPConnection(launch.hostname, launch.port, timeout=5)
            conn.request("GET", launch.path)
            redirect = conn.getresponse()
            self.assertEqual(redirect.status, 302)
            authorize = urlsplit(redirect.headers["Location"])
            conn.close()
            self.assertEqual(authorize.hostname, "auth.openai.com")
            params = {k: v[0] for k, v in parse_qs(authorize.query).items()}
            observed.update(params)
            for state, status in (("wrong-state", 400), (params["state"], 200)):
                conn = http.client.HTTPConnection(launch.hostname, launch.port, timeout=5)
                query = urlencode({"state": state, "code": "one-time", "client_id": "issued"})
                conn.request("GET", "/auth/callback?" + query)
                self.assertEqual(conn.getresponse().status, status)
                conn.close()

        def post(url, *, data, timeout):
            self.assertEqual(data["client_id"], "issued")
            self.assertEqual(data["code"], "one-time")
            self.assertEqual(data["redirect_uri"], observed["redirect_uri"])
            digest = hashlib.sha256(data["code_verifier"].encode()).digest()
            self.assertEqual(observed["code_challenge"], base64.urlsafe_b64encode(digest).decode().rstrip("="))
            return httpx.Response(200, json=dict(token_type="Bearer", access_token="plan-access",
                                  refresh_token="refresh-first", expires_in=3600,
                                  scope=observed["scope"] if granted else "openid",
                                  id_token=self.token(observed["nonce"])))

        threads = []
        with patch.object(gid.webbrowser, "open", side_effect=lambda url: threads.append(pool.submit(browser, url))), \
                patch.object(httpx, "post", side_effect=post):
            if granted:
                self.call_cli("--login")
            else:
                with self.assertRaisesRegex(gid.ChatGPTError, "disabled"):
                    self.call_cli("--login")
        threads[0].result()
        return observed

    def plan_api(self, models, serve):
        catalog = httpx.Response(200, request=httpx.Request("GET", self.login.RESOURCE + "/models"),
                                 json={"models": models})
        self.replace(httpx, "get", return_value=catalog)

        def client(**kwargs):
            return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(serve)), **kwargs)

        self.replace(gid, "OpenAI", side_effect=client)

    @staticmethod
    def completed(text):
        event = {"type": "response.completed", "response": {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]}}
        return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n",
                              headers={"Content-Type": "text/event-stream"})

    def test_missing_astra_uses_sol_for_image_and_text_rewrite(self):
        self.connect()
        photo = self.root / "one.png"
        Image.new("RGB", (15, 10)).save(photo)
        sent = []

        def serve(req):
            body = json.loads(req.content)
            sent.append(body["model"])
            if len(sent) == 1:
                return self.completed("SHORT: One two three four five six seven eight nine ten eleven\n"
                                      "LONG: A blue square fills the frame.")
            return self.completed("SHORT: Blue square")

        self.plan_api([{"slug": "other-image", "visibility": "list", "input_modalities": ["image"]},
                       {"slug": gid.DEFAULT_MODEL, "visibility": "list", "input_modalities": ["image"]}], serve)
        with self.assertLogs("gid", level="INFO") as log:
            result = self.call_cli(photo, "--model", "gpt-6.2-astra")
        self.assertEqual(result.splitlines()[0], "Blue square")
        self.assertEqual(sent, [gid.DEFAULT_MODEL, gid.DEFAULT_MODEL])
        self.assertEqual(sum("Using gpt-6.2-sol" in msg for msg in log.output), 1)

    def test_concurrent_model_rejections_advance_once_in_catalog_order(self):
        self.connect()
        folder = self.root / "images"
        folder.mkdir()
        for color in ("blue", "red"):
            Image.new("RGB", (15, 10), color).save(folder / (color + ".png"))
        sent = []
        both_workers = Barrier(2)

        def serve(req):
            model = json.loads(req.content)["model"]
            sent.append(model)
            if model == "gpt-6.2-astra":
                both_workers.wait(timeout=5)
                return httpx.Response(404, json={"error": {"code": "model_not_found", "message": "Unavailable"}})
            if model == gid.DEFAULT_MODEL:
                error = {"code": "model_access_denied", "message": "Model unavailable"}
                event = {"type": "response.failed", "response": {"status": "failed", "error": error}}
                return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n",
                                      headers={"Content-Type": "text/event-stream"})
            return self.completed("SHORT: Colored rectangle\nLONG: A solid color fills a rectangular frame.")

        self.plan_api([
            {"slug": "hidden", "visibility": "hide", "input_modalities": ["image"]},
            {"slug": "text-only", "visibility": "list", "input_modalities": ["text"]},
            {"slug": "unknown-modalities", "visibility": "list"},
            {"slug": "unsupported-effort", "visibility": "list", "input_modalities": ["image"],
             "supported_reasoning_levels": [{"effort": "low"}]},
            {"slug": "other-image", "visibility": "list", "input_modalities": ["image"]},
            {"slug": "last-image", "visibility": "list", "input_modalities": ["image"]},
            {"slug": gid.DEFAULT_MODEL, "visibility": "list", "input_modalities": ["image"]},
            {"slug": "gpt-6.2-astra", "visibility": "list", "input_modalities": ["image"]}
        ], serve)
        with self.assertLogs("gid", level="INFO") as log:
            self.call_cli(folder, "--model", "gpt-6.2-astra", "--workers", "2", "--no-copy")
        self.assertEqual(sent.count("gpt-6.2-astra"), 2)
        self.assertEqual(sent.count("other-image"), 2)
        self.assertEqual(set(sent), {"gpt-6.2-astra", gid.DEFAULT_MODEL, "other-image"})
        self.assertEqual(sum("Using other-image" in msg for msg in log.output), 1)

    def test_no_eligible_image_model_never_sends_an_image(self):
        self.connect()
        photo = self.root / "one.png"
        Image.new("RGB", (15, 10)).save(photo)
        sent = []
        self.plan_api([{"slug": gid.DEFAULT_MODEL, "visibility": "list", "input_modalities": ["text"]}],
                      lambda req: sent.append(req))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "paid-key"}), self.assertRaises(SystemExit):
            self.call_cli(photo)
        self.assertEqual(sent, [])

    def test_interactive_setup_new_and_returning_user(self):
        with patch.object(gid.ChatGPTLogin, "login") as sign_in, patch("builtins.input", return_value=""):
            self.call_cli("-i")
            sign_in.assert_called_once_with(None)
        self.connect()
        folder = self.root / "folder with spaces"
        folder.mkdir()
        with patch.object(gid.ChatGPTLogin, "login") as sign_in, \
                patch("builtins.input", side_effect=["missing file", f'"{folder}"']), \
                patch.dict(os.environ, {"OPENAI_API_KEY": "paid-key"}):
            output = self.call_cli("--interactive")
            sign_in.assert_not_called()
        self.assertIn("could not find", output)
        workbook = folder / "Described" / "descriptions.xlsx"
        self.assertIn(str(workbook), output)
        self.assertTrue(workbook.is_file())
        with patch("builtins.input", side_effect=AssertionError("Dropped path should skip the chooser")):
            self.assertIn(str(workbook), self.call_cli("--guided", "--", folder))

    def test_interactive_native_choosers_and_cancellation(self):
        try:
            import tkinter
            from tkinter import filedialog
        except ImportError:
            self.skipTest("Tk is optional for users who paste paths.")
        photo = self.root / "chosen.png"
        Image.new("RGB", (10, 10)).save(photo)
        with patch.object(tkinter, "Tk") as window, \
                patch.object(filedialog, "askopenfilename", side_effect=["", str(photo)]) as pick_image, \
                patch.object(filedialog, "askdirectory", return_value=str(self.root)), \
                patch("builtins.input", side_effect=["1", "2", "1"]), redirect_stdout(io.StringIO()):
            self.assertEqual(gid.CLI.interactive_path(self.login), str(self.root))
            self.assertEqual(gid.CLI.interactive_path(self.login), str(photo))
            self.assertEqual(pick_image.call_count, 2)
            self.assertEqual(window.return_value.destroy.call_count, 3)

    def test_plain_cli_help_and_missing_credentials_do_not_prompt(self):
        photo = self.root / "single.png"
        Image.new("RGB", (10, 10)).save(photo)
        for args in ([], [str(photo)]):
            with self.subTest(args=args), patch.object(gid.CLI, "interactive_path") as chooser, \
                    patch.object(gid.ChatGPTLogin, "login") as login, \
                    patch.object(sys, "argv", ["gid.py", *args]), redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as stopped:
                    gid.CLI.run()
                self.assertEqual(stopped.exception.code, 1)
                self.assertIn("OpenAI API key not provided" if args else "usage:", err.getvalue())
                chooser.assert_not_called()
                login.assert_not_called()
        self.assertFalse(self.login.path.exists())

    def test_interactive_uses_standard_folder_options_and_skips_login_for_init(self):
        Image.new("RGB", (10, 10)).save(self.root / "single.png")
        with patch.object(gid.ChatGPTLogin, "login") as login, \
                patch("builtins.input", return_value=str(self.root)):
            output = self.call_cli("--interactive", "--init", "--no-copy")
        workbook = self.root / "descriptions.xlsx"
        self.assertTrue(workbook.is_file())
        self.assertIn(str(workbook), output)
        login.assert_not_called()

    def test_login_reuses_registration_and_protects_credentials(self):
        first = self.connect()
        self.assertEqual(first["client_id"], "dynamic_agent_client")
        second = self.connect()
        self.assertEqual(second["client_id"], "issued")
        self.assertIn("id_token_hint", second)
        self.assertNotIn("agent_name_hint", second)
        self.assertEqual(first["ext_agent_host_id"], second["ext_agent_host_id"])
        self.assertNotEqual(first["nonce"], second["nonce"])
        if os.name == "nt":
            self.assertNotIn(b"refresh-first", self.login.path.read_bytes())
        else:
            self.assertEqual(self.login.path.stat().st_mode & 0o777, 0o600)
        self.assertIn("plan usage enabled", self.call_cli("--auth-status"))
        self.assertEqual(self.login.access_token("default"), "plan-access")

    def test_identity_validation(self):
        for token in (self.token("other"), self.token("expected", aud="another-client"),
                      self.token("expected", iss="another-issuer"), self.token("expected", exp=1)):
            with self.subTest(), self.assertRaises(gid.ChatGPTError):
                self.login.verify_identity(token, "issued", "expected")

    def test_scope_loss_and_offline_modes(self):
        self.connect(granted=False)
        with self.assertRaisesRegex(gid.ChatGPTError, "disabled"):
            self.login.access_token("default")
        folder = self.root / "photos"
        folder.mkdir()
        Image.new("RGB", (15, 10)).save(folder / "photo.png")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "paid-key"}), patch.object(gid, "OpenAI") as sdk:
            with self.assertRaises(SystemExit):
                self.call_cli(folder)
            self.call_cli(folder, "--init", "--no-copy")
            self.call_cli(folder, "--show-composites")
            sdk.assert_not_called()

    def test_refresh_serializes_and_logout_revokes_rotated_token(self):
        self.connect()
        state = self.login.read()
        state["profiles"]["default"]["tokens"]["expires_at"] = 1
        self.login.save(state)
        refresh = httpx.Response(200, json=dict(token_type="Bearer", access_token="renewed",
                                                refresh_token="replacement", expires_in=3600))
        with patch.object(httpx, "post", return_value=refresh) as post, ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: gid.ChatGPTLogin().access_token("default"), range(4)))
            self.assertEqual(results, ["renewed"] * 4)
            post.assert_called_once()
            self.assertEqual(post.call_args.kwargs["data"]["refresh_token"], "refresh-first")
        endpoint = self.login.ISSUER + "/revoke"
        discovery = httpx.Response(200, request=httpx.Request("GET", self.login.ISSUER),
                                   json={"revocation_endpoint": endpoint})
        with patch.object(httpx, "get", return_value=discovery), \
                patch.object(httpx, "post", return_value=httpx.Response(200)) as revoke:
            self.call_cli("--logout")
        self.assertEqual(revoke.call_args.kwargs["data"]["token"], "replacement")
        self.assertNotIn("tokens", self.login.read()["profiles"]["default"])
        self.assertIn("signed out", self.call_cli("--auth-status"))

    def test_image_folder_stream_and_api_key_override(self):
        self.connect()
        folder = self.root / "photos"
        folder.mkdir()
        photo = folder / "photo.png"
        Image.new("RGB", (15, 10)).save(photo)
        params = []
        description = "SHORT: Red square\nLONG: A red square fills the frame."
        response = {"id": "resp-test", "object": "response", "status": "completed", "model": gid.DEFAULT_MODEL,
                    "output": [{"id": "msg", "type": "message", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": description, "annotations": []}]}]}

        def serve(req):
            body = json.loads(req.content)
            params.append(body)
            if not body.get("stream"):
                self.assertEqual(req.headers["Authorization"], "Bearer paid-key")
                return httpx.Response(200, json=response)
            self.assertEqual(req.url.host, "api.openai.com")
            self.assertEqual(req.headers["Authorization"], "Bearer plan-access")
            self.assertIs(body["store"], False)
            self.assertNotIn("temperature", body)
            self.assertNotIn("max_output_tokens", body)
            self.assertEqual(body["input"][0]["content"][1]["type"], "input_image")
            event = json.dumps({"type": "response.completed", "response": response})
            return httpx.Response(200, text="data: " + event + "\n\n", headers={"Content-Type": "text/event-stream"})

        def client(**kwargs):
            return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(serve)), **kwargs)

        catalog = httpx.Response(200, request=httpx.Request("GET", self.login.RESOURCE + "/models"),
                                 json={"models": [{"visibility": "list", "slug": gid.DEFAULT_MODEL}]})
        with patch.object(httpx, "get", return_value=catalog), patch.object(gid, "OpenAI", side_effect=client), \
                patch.dict(os.environ, {"OPENAI_API_KEY": "paid-key", "OPENAI_BASE_URL": "https://example.invalid/v1"}):
            self.assertEqual(self.call_cli(photo).splitlines()[0], "Red square")
            self.call_cli(folder, "--no-copy")
            with (folder / "descriptions.xlsx").open("rb") as f:
                workbook = load_workbook(f, read_only=True)
                self.assertEqual(workbook.active["B2"].value, "Red square")
                workbook.close()
            self.call_cli(folder, "--no-copy")
            with self.assertRaises(SystemExit):
                self.call_cli(photo, "--length", "100")
            self.call_cli(photo, "--auth", "api-key", "--length", "100")
        self.assertEqual(len(params), 3)
        self.assertEqual(params[-1]["max_output_tokens"], 100)

    def test_plan_limit_preserves_finished_rows_and_rejects_partial_stream(self):
        self.connect()
        folder = self.root / "photos"
        folder.mkdir()
        for color in ("blue", "green", "red"):
            Image.new("RGB", (15, 10), color).save(folder / (color + ".png"))
        events = [
            {"type": "response.completed", "response": {"status": "completed", "output": [
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "SHORT: Blue rectangle\nLONG: A blue rectangle fills the frame."}]}]}},
            {"type": "response.failed", "response": {"status": "failed", "error": {
                "code": "subscription_sharing_usage_limit_exceeded", "message": "Weekly app limit reached."}}},
            {"type": "response.output_text.delta", "delta": "SHORT: Incomplete response"}
        ]
        sent = []

        def serve(req):
            self.assertEqual(req.headers["Authorization"], "Bearer plan-access")
            sent.append(req.url.path)
            return httpx.Response(200, text="data: " + json.dumps(events.pop(0)) + "\n\n",
                                  headers={"Content-Type": "text/event-stream", "x-request-id": "example"})

        def client(**kwargs):
            return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(serve)), **kwargs)

        catalog = httpx.Response(200, request=httpx.Request("GET", self.login.RESOURCE + "/models"),
                                 json={"models": [{"visibility": "list", "slug": gid.DEFAULT_MODEL},
                                                  {"visibility": "list", "slug": "another", "input_modalities": ["image"]}]})
        self.replace(httpx, "get", return_value=catalog)
        self.replace(gid, "OpenAI", side_effect=client)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "paid-key"}), self.assertRaises(SystemExit) as stopped:
            self.call_cli(folder, "--workers", "1", "--no-copy")
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual(len(sent), 2)
        workbook = load_workbook(folder / "descriptions.xlsx", read_only=True)
        rows = list(workbook.active.values)[1:]
        workbook.close()
        self.assertEqual([row[1] for row in rows], ["Blue rectangle", None, None])
        with self.assertRaises(SystemExit):
            self.call_cli(folder / "red.png")
        self.assertEqual(len(sent), 3)

    def test_terminal_refresh_failure_requires_sign_in_without_changing_billing(self):
        self.connect()
        state = self.login.read()
        state["profiles"]["default"]["tokens"]["expires_at"] = 1
        self.login.save(state)
        with patch.object(httpx, "post", return_value=httpx.Response(400, json={"error": "invalid_grant"})):
            with self.assertRaisesRegex(gid.ChatGPTError, "expired"):
                self.login.access_token("default")
        saved = self.login.read()
        self.assertEqual(saved["active"], "default")
        self.assertEqual(saved["profiles"]["default"]["client_id"], "issued")
        self.assertNotIn("tokens", saved["profiles"]["default"])


class HttpLoggingTests(unittest.TestCase):
    def test_sdk_http_client_logs_are_quiet_by_default(self):
        # Request lines are shown only with --verbose. Newer SDKs moved from httpx to httpx2,
        # whose logger was missed; this catches the next rename.
        client_package = type(OpenAI(api_key="sk-test")._client).__module__.split(".")[0]
        self.assertIn(client_package, gid.HTTP_LOGGERS)
        self.assertGreaterEqual(logging.getLogger(client_package).getEffectiveLevel(), logging.WARNING)


if __name__ == "__main__":
    unittest.main()
