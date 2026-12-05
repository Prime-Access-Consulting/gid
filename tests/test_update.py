import io
import os
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import httpx

import gid


def github_zip(files, top="gid-main"):
    """Build a ZIP laid out like GitHub's branch archives: one top folder, then the files."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(f"{top}/", "")
        for name, data in files.items():
            bundle.writestr(f"{top}/{name}", data)
    return buffer.getvalue()


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = self.temp.name
        self.updater = gid.Updater(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, data):
        path = os.path.join(self.folder, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)

    def read(self, name):
        with open(os.path.join(self.folder, *name.split("/")), "rb") as handle:
            return handle.read()

    def test_files_in_drops_the_top_folder(self):
        files = gid.Updater.files_in(github_zip({"gid.py": b"new", "prompts/default.md": b"prompt"}))
        self.assertEqual(files, {"gid.py": b"new", "prompts/default.md": b"prompt"})

    def test_files_in_rejects_paths_that_leave_the_folder(self):
        for bad in ("../evil.py", "prompts/../../evil.py", "C:/evil.py"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gid.Updater.files_in(github_zip({"gid.py": b"x", bad: b"evil"}))

    def test_files_in_rejects_archives_that_are_not_gid(self):
        with self.assertRaisesRegex(ValueError, "not a GID ZIP"):
            gid.Updater.files_in(github_zip({"README.md": b"something else"}))
        with self.assertRaisesRegex(ValueError, "not a GID ZIP"):
            gid.Updater.files_in(b"<html>rate limited</html>")

    def test_changed_files_lists_new_and_different_files_only(self):
        self.write("gid.py", b"same")
        self.write("README.md", b"old")
        files = {"gid.py": b"same", "README.md": b"new", "prompts/web.md": b"added"}
        self.assertEqual(self.updater.changed_files(files), ["README.md", "prompts/web.md"])

    def test_apply_replaces_changed_files_and_keeps_local_ones(self):
        self.write("gid.py", b"old")
        self.write("config.json", b'{"local": true}')
        files = {"gid.py": b"new", "prompts/web.md": b"added"}
        self.updater.apply(files, self.updater.changed_files(files))
        self.assertEqual(self.read("gid.py"), b"new")
        self.assertEqual(self.read("prompts/web.md"), b"added")
        self.assertEqual(self.read("config.json"), b'{"local": true}')
        self.assertEqual(self.updater.changed_files(files), [])
        leftovers = [name for _, _, names in os.walk(self.folder) for name in names if name.endswith(".gid-update")]
        self.assertEqual(leftovers, [])

    def test_git_checkouts_are_left_to_git(self):
        os.makedirs(os.path.join(self.folder, ".git"))
        self.write("gid.py", b"old")
        self.assertFalse(self.updater.can_update())
        with self.assertRaisesRegex(ValueError, "git pull"):
            self.updater.apply({"gid.py": b"new"}, ["gid.py"])
        self.assertEqual(self.read("gid.py"), b"old")

    def test_download_failure_is_a_plain_message(self):
        with patch("httpx.get", side_effect=httpx.ConnectError("no route")):
            with self.assertRaisesRegex(ValueError, "internet connection"):
                self.updater.download()


if __name__ == "__main__":
    unittest.main()
