"""
GID desktop window. Start GID.bat opens it; gid.py remains the command line.

Describes one image or a folder of images with gid.py's own code: ChatGPT
sign-in, folder runs that write descriptions.xlsx and Described copies, and
single images shown without writing any files.

The window is built only from the platform's own controls through wxPython
(Win32 on Windows, Cocoa on macOS). Screen readers, keyboard navigation, high
contrast, dark mode and text scaling therefore behave as in other native apps.
Accessibility rules followed here:

- Every input has a visible label created just before it, which is how
  screen readers name native controls, and every label has a mnemonic.
- Tab order is creation order, top to bottom.
- Inputs are disabled only while a run is in progress, and focus is moved
  to the status line before they are, so it is never lost. Result buttons
  are unavailable until there is a result to act on.
- Status, results and the activity log are read-only text fields or lists
  that can be focused and read line by line.
- Every action is also in the menu bar, with shortcuts.
- Updates are offered in a dialog at startup, never applied without asking.
- The window shows only plain-language messages. Python tracebacks, warnings
  and other technical output go to the technical log (Help menu) instead.
"""

import contextlib
import io
import logging
import os
import re
import subprocess
import sys
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

# pythonw.exe has no console, so Python sets the standard streams to None. Logging handlers
# and print() would then fail on every message, so send console output nowhere; the window
# shows the log itself. This must run before gid is imported, since gid sets up logging then.
for _stream_name in ("stdout", "stderr"):
    if getattr(sys, _stream_name) is None:
        setattr(sys, _stream_name, open(os.devnull, "w", encoding="utf-8"))

import wx  # noqa: E402
import wx.adv  # noqa: E402

import gid  # noqa: E402

TITLE = "GID - Generate Image Descriptions"
REPO_URL = "https://github.com/Prime-Access-Consulting/gid"
PROGRESS_LINE = re.compile(r"^(\d+) of (\d+) ")
TECHNICAL_LOG = os.path.join(gid.Config.user_config_dir(), "window-technical.log")
UNEXPECTED_PROBLEM = ("GID stopped because of an unexpected problem. The details were saved in the "
                      "technical log: choose Help, then Open Technical Log, to see or share them.")


def open_path(path: str) -> None:
    """Open a file or folder with the system's default app."""
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=False)
    else:
        subprocess.run(["xdg-open", path], check=False)


@dataclass
class RunResult:
    """What a finished run shows: (original filename, short, long) for each image."""
    rows: List[Tuple[str, str, str]] = field(default_factory=list)
    workbook_path: Optional[str] = None
    described_folder: Optional[str] = None
    errors: int = 0


def as_saved(text: str) -> str:
    """The workbook normalizes smart punctuation when it is written; show the same text."""
    return text.translate(gid.SMART_PUNCTUATION_TRANSLATION)


def rows_of(processor: "gid.ImageProcessor") -> List[Tuple[str, str, str]]:
    """(original filename, short, long) for each workbook row.

    A copied row's ShortDescription is its copy's final name (with any " 2" suffix).
    """
    return [(entry.original_filename, as_saved(entry.short_desc), as_saved(entry.long_desc))
            for entry in processor.store.entries]


def row_text(row: Tuple[str, str, str]) -> str:
    filename, short_desc, _long_desc = row
    return short_desc or f"{filename}, not described yet"


class Problem(Exception):
    """An error whose message is written for the person using GID."""


class TechnicalLog(io.TextIOBase):
    """Collects technical output (tracebacks, Python warnings) in a file, out of the window."""

    lock = threading.Lock()

    def write(self, text: str) -> int:
        if text:
            with self.lock:
                try:
                    os.makedirs(os.path.dirname(TECHNICAL_LOG), exist_ok=True)
                    with open(TECHNICAL_LOG, "a", encoding="utf-8") as log_file:
                        log_file.write(text)
                except OSError:
                    pass  # Losing technical detail must never stop a run.
        return len(text)

    @classmethod
    def record(cls, heading: str, error: BaseException) -> None:
        cls().write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} {heading} ===\n"
                    + "".join(traceback.format_exception(type(error), error, error.__traceback__)))

    @staticmethod
    def trim() -> None:
        """Keep the log small: start a new one once it passes 1 MB, keeping the last as .old."""
        try:
            if os.path.getsize(TECHNICAL_LOG) > 1_000_000:
                os.replace(TECHNICAL_LOG, TECHNICAL_LOG + ".old")
        except OSError:
            pass


def plain_message(error: BaseException) -> Optional[str]:
    """Return the error's own message if it was written for people, else None.

    GID's own error classes, and the ValueError, ImportError and file errors that
    gid.py raises itself, carry sentences meant for the person running it. The same types raised deep inside a
    library, and every other exception, carry technical wording.
    """
    if isinstance(error, Problem) or (type(error).__module__ == gid.__name__ and str(error)):
        return str(error)  # GID's own error classes always carry a plain message.
    frame = error.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    raised_by_gid = frame is not None and os.path.basename(frame.tb_frame.f_code.co_filename) in (
        "gid.py", "gid_gui.py")
    if raised_by_gid and isinstance(error, (ValueError, ImportError, OSError)) and str(error):
        return str(error)
    if isinstance(error, OSError) and error.filename and error.strerror:
        return f"GID could not use {error.filename}: {error.strerror}."
    return None


@contextlib.contextmanager
def captured_stderr():
    """Collect what GID prints to stderr, which outside the window is its plain error text."""
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        yield buffer


def stderr_lines(buffer: io.StringIO) -> List[str]:
    lines = [line.strip() for line in buffer.getvalue().splitlines() if line.strip()]
    return [line[len("Error: "):] if line.startswith("Error: ") else line for line in lines]


class LogRelay(logging.Handler):
    """Passes GID's log lines to the window from any thread."""

    def __init__(self, frame: "MainFrame"):
        super().__init__(logging.INFO)
        self.frame = frame

    def emit(self, record: logging.LogRecord) -> None:
        wx.CallAfter(self.frame.on_log, record.getMessage(), record.levelno)


class StreamRelay(io.TextIOBase):
    """Passes text that GID prints (sign-in links, account messages) to the window."""

    def __init__(self, frame: "MainFrame"):
        self.frame = frame

    def write(self, text: str) -> int:
        for line in text.splitlines():
            if line.strip():
                wx.CallAfter(self.frame.on_log, line.strip(), logging.INFO)
        return len(text)


class PathDropTarget(wx.FileDropTarget):
    """Lets an image or folder be dropped anywhere on the window."""

    def __init__(self, frame: "MainFrame"):
        super().__init__()
        self.frame = frame

    def OnDropFiles(self, x, y, filenames):
        if filenames:
            self.frame.set_path(filenames[0])
        return True


class MainFrame(wx.Frame):
    def __init__(self, initial_path: str = ""):
        super().__init__(None, title=TITLE)
        self.running = False
        self.errors_seen = 0
        self.result = RunResult()
        self.shown_names: List[str] = []
        self.updater = gid.Updater()
        self.pending_update: Optional[Tuple[Dict[str, bytes], List[str]]] = None
        self.relay = LogRelay(self)
        gid.logger.addHandler(self.relay)

        self._build_menu()
        self._build_controls()
        self.SetDropTarget(PathDropTarget(self))
        self.Bind(wx.EVT_CLOSE, self.on_close)

        self.SetMinSize(self.FromDIP(wx.Size(640, 560)))
        self.SetSize(self.FromDIP(wx.Size(820, 720)))
        self.CentreOnScreen()
        self.refresh_account()
        self.show_result()
        self.set_path(initial_path)
        self.path_text.SetFocus()
        wx.CallLater(1500, self.check_for_updates_quietly)

    # Layout

    def _build_menu(self) -> None:
        menu_bar = wx.MenuBar()
        file_menu = wx.Menu()
        self.menu_image = file_menu.Append(wx.ID_ANY, "Choose &Image...\tCtrl+O")
        self.menu_folder = file_menu.Append(wx.ID_ANY, "Choose &Folder...\tCtrl+Shift+O")
        self.menu_describe = file_menu.Append(wx.ID_ANY, "&Describe\tF5")
        file_menu.AppendSeparator()
        self.menu_copy = file_menu.Append(wx.ID_ANY, "&Copy Selected Descriptions")
        self.menu_workbook = file_menu.Append(wx.ID_ANY, "Open &Workbook\tCtrl+E")
        self.menu_described = file_menu.Append(wx.ID_ANY, "Open Described Fo&lder")
        file_menu.AppendSeparator()
        file_menu.Append(wx.ID_EXIT, "E&xit")
        account_menu = wx.Menu()
        self.menu_sign_in = account_menu.Append(wx.ID_ANY, "&Sign In with ChatGPT...")
        self.menu_sign_out = account_menu.Append(wx.ID_ANY, "Sign &Out")
        help_menu = wx.Menu()
        help_menu.Append(wx.ID_HELP, "GID on &GitHub")
        self.menu_updates = help_menu.Append(wx.ID_ANY, "Check for &Updates...")
        self.menu_technical_log = help_menu.Append(wx.ID_ANY, "Open &Technical Log")
        help_menu.Append(wx.ID_ABOUT, "&About GID")
        menu_bar.Append(file_menu, "&File")
        menu_bar.Append(account_menu, "&Account")
        menu_bar.Append(help_menu, "&Help")
        self.SetMenuBar(menu_bar)

        self.Bind(wx.EVT_MENU, self.on_choose_image, self.menu_image)
        self.Bind(wx.EVT_MENU, self.on_choose_folder, self.menu_folder)
        self.Bind(wx.EVT_MENU, self.on_describe, self.menu_describe)
        self.Bind(wx.EVT_MENU, self.on_copy, self.menu_copy)
        self.Bind(wx.EVT_MENU, self.on_open_workbook, self.menu_workbook)
        self.Bind(wx.EVT_MENU, self.on_open_described, self.menu_described)
        self.Bind(wx.EVT_MENU, self.on_sign_in, self.menu_sign_in)
        self.Bind(wx.EVT_MENU, self.on_sign_out, self.menu_sign_out)
        self.Bind(wx.EVT_MENU, lambda event: self.Close(), id=wx.ID_EXIT)
        self.Bind(wx.EVT_MENU, lambda event: webbrowser.open(REPO_URL), id=wx.ID_HELP)
        self.Bind(wx.EVT_MENU, self.on_check_for_updates, self.menu_updates)
        self.Bind(wx.EVT_MENU, self.on_open_technical_log, self.menu_technical_log)
        self.Bind(wx.EVT_MENU, self.on_about, id=wx.ID_ABOUT)

    def _build_controls(self) -> None:
        # Mnemonics avoid F, A and H, which open the File, Account and Help menus.
        # Only the three buttons most people need are on screen; the rest is in the
        # menus and in the results list's context menu.
        # The panel's window text becomes its accessible name, so leave it empty.
        panel = wx.Panel(self, name="")
        panel.SetLabel("")
        gap = self.FromDIP(6)
        outer = wx.BoxSizer(wx.VERTICAL)
        form = wx.FlexGridSizer(cols=2, vgap=gap, hgap=gap)
        form.AddGrowableCol(1)

        def form_row(label: Optional[wx.StaticText], control: wx.Window, *buttons: wx.Window) -> None:
            if label is None:
                form.AddSpacer(0)
            else:
                form.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            row = wx.BoxSizer(wx.HORIZONTAL)
            row.Add(control, 1 if buttons or not isinstance(control, (wx.Button, wx.CheckBox)) else 0,
                    wx.ALIGN_CENTER_VERTICAL)
            for button in buttons:
                row.Add(button, 0, wx.LEFT | wx.ALIGN_CENTER_VERTICAL, gap)
            form.Add(row, 1, wx.EXPAND)

        # Each label is created right before its control so screen readers pair them.
        path_label = wx.StaticText(panel, label="&Image or folder:")
        self.path_text = wx.TextCtrl(panel)
        self.path_text.SetHint("Paste a path, browse, or drop it on this window")
        self.browse_button = wx.Button(panel, label="&Browse...")
        form_row(path_label, self.path_text, self.browse_button)

        self.copy_check = wx.CheckBox(panel, label="&Copy described images into a Described folder (folders only)")
        self.copy_check.SetValue(True)
        form_row(None, self.copy_check)

        self.describe_button = wx.Button(panel, label="&Describe")
        self.describe_button.SetDefault()
        form_row(None, self.describe_button)

        status_label = wx.StaticText(panel, label="Sta&tus:")
        self.status_text = wx.TextCtrl(panel, value="Ready.", style=wx.TE_READONLY)
        form_row(status_label, self.status_text)
        progress_label = wx.StaticText(panel, label="Progress:")
        self.gauge = wx.Gauge(panel, range=1)
        form_row(progress_label, self.gauge)
        outer.Add(form, 0, wx.EXPAND | wx.ALL, gap * 2)

        def stacked(label: wx.StaticText, control: wx.Window, proportion: int, min_height: int) -> None:
            """A label above a large control, both on the form's left margin."""
            outer.Add(label, 0, wx.LEFT | wx.RIGHT | wx.TOP, gap * 2)
            control.SetMinSize(self.FromDIP(wx.Size(-1, min_height)))
            outer.Add(control, proportion, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, gap * 2)

        results_label = wx.StaticText(panel, label="&Results:")
        self.results = wx.ListCtrl(panel, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        # One column, so a screen reader reads each row once: its short description, which
        # for a copied image is also its new file name without the extension.
        self.results.InsertColumn(0, "Short description", width=self.FromDIP(700))
        self.results.Bind(wx.EVT_SIZE, self.on_results_size)
        stacked(results_label, self.results, 2, 90)

        long_label = wx.StaticText(panel, label="&Long description:")
        self.long_text = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        stacked(long_label, self.long_text, 3, 110)

        self.workbook_button = wx.Button(panel, label="Open &Workbook")
        outer.Add(self.workbook_button, 0, wx.LEFT | wx.RIGHT | wx.TOP, gap * 2)

        log_label = wx.StaticText(panel, label="Activity lo&g:")
        self.log_text = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        stacked(log_label, self.log_text, 1, 70)
        outer.AddSpacer(gap * 2)

        panel.SetSizer(outer)
        self.status_bar = self.CreateStatusBar()  # Shows the account; screen readers read it on request.
        self.inputs = (self.path_text, self.browse_button, self.copy_check, self.describe_button)

        self.browse_button.Bind(wx.EVT_BUTTON, self.on_browse)
        self.describe_button.Bind(wx.EVT_BUTTON, self.on_describe)
        self.results.Bind(wx.EVT_LIST_ITEM_SELECTED, self.on_result_selected)
        self.results.Bind(wx.EVT_CONTEXT_MENU, self.on_results_menu)
        self.results.Bind(wx.EVT_KEY_DOWN, self.on_results_key)
        self.workbook_button.Bind(wx.EVT_BUTTON, self.on_open_workbook)

    # Account

    def signed_in_email(self) -> Optional[str]:
        """Return the signed-in ChatGPT account's email ('' if unknown), or None if signed out."""
        state = gid.ChatGPTLogin().read()
        profile = state["profiles"].get(state["active"], {})
        if gid.ChatGPTLogin.PLAN_SCOPE in profile.get("tokens", {}).get("scopes", []):
            return profile.get("email", "")
        return None

    def refresh_account(self) -> None:
        try:
            email = self.signed_in_email()
        except gid.ChatGPTError as e:
            email, note = None, str(e)
        else:
            note = ""
        if email is not None:
            self.account = f"Signed in to ChatGPT as {email or 'a verified account'}."
        else:
            key_note = " Using the OpenAI API key from your settings." if os.environ.get("OPENAI_API_KEY") else ""
            self.account = (note or "Not signed in to ChatGPT. Sign in from the Account menu.") + key_note
        self.status_bar.SetStatusText(self.account)
        self.menu_sign_in.Enable(email is None and not self.running)
        self.menu_sign_out.Enable(email is not None and not self.running)

    def on_sign_in(self, event) -> None:
        self.start_job(
            "Finish signing in to ChatGPT in your browser. GID is waiting.",
            lambda: gid.ChatGPTLogin().login(""),
            "Signed in to ChatGPT."
        )

    def on_sign_out(self, event) -> None:
        def sign_out() -> None:
            with captured_stderr() as printed:
                gid.ChatGPTLogin().logout()
            for line in stderr_lines(printed):
                print(line)  # Goes to the activity log.

        self.start_job("Signing out of ChatGPT.", sign_out, "Signed out of ChatGPT.")

    # Choosing what to describe

    def set_path(self, path: str) -> None:
        self.path_text.SetValue(path or "")
        self.path_text.SetInsertionPointEnd()

    def on_browse(self, event) -> None:
        """Offer an image or a folder, since one system dialog cannot choose either."""
        menu = wx.Menu()
        image = menu.Append(wx.ID_ANY, "&Image...")
        folder = menu.Append(wx.ID_ANY, "&Folder...")
        menu.Bind(wx.EVT_MENU, self.on_choose_image, image)
        menu.Bind(wx.EVT_MENU, self.on_choose_folder, folder)
        # Open just below the button, where a keyboard or mouse user expects it.
        self.browse_button.PopupMenu(menu, wx.Point(0, self.browse_button.GetSize().height))
        menu.Destroy()

    def on_choose_image(self, event) -> None:
        patterns = ";".join("*" + ext for ext in gid.VALID_EXTENSIONS)
        with wx.FileDialog(self, "Choose an image to describe", wildcard=f"Images|{patterns}|All files|*.*",
                           style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                self.set_path(dialog.GetPath())
                self.describe_button.SetFocus()

    def on_choose_folder(self, event) -> None:
        with wx.DirDialog(self, "Choose a folder of images", style=wx.DD_DIR_MUST_EXIST) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                self.set_path(dialog.GetPath())
                self.describe_button.SetFocus()

    # Describing

    def on_describe(self, event) -> None:
        if self.running:
            return
        path = os.path.expanduser(self.path_text.GetValue().strip().strip('"'))
        is_image = os.path.isfile(path) and path.lower().endswith(gid.VALID_EXTENSIONS)
        if not (os.path.isdir(path) or is_image):
            self.status_text.SetValue("Choose an image or a folder of images first.")
            wx.MessageBox("GID could not find an image or folder at that path. Choose or paste another.",
                          TITLE, wx.OK | wx.ICON_INFORMATION, self)
            self.path_text.SetFocus()
            return
        try:
            use_api_key = self.signed_in_email() is None
        except gid.ChatGPTError:
            use_api_key = True
        if use_api_key:
            answer = wx.MessageBox("You are not signed in to ChatGPT. Sign in now?\n\n"
                                   "Choose No to use an OpenAI API key from your settings instead.",
                                   TITLE, wx.YES_NO | wx.CANCEL | wx.ICON_QUESTION, self)
            if answer == wx.YES:
                self.on_sign_in(event)
            if answer != wx.NO:
                return
        copy_images = self.copy_check.GetValue()
        name = os.path.basename(os.path.normpath(path)) or path
        self.result = RunResult()
        self.show_result()
        self.start_job(f"Describing {name}.", lambda: self.describe(path, copy_images, use_api_key), None)

    def describe(self, path: str, copy_images: bool, use_api_key: bool) -> RunResult:
        """Run in a worker thread: describe a folder or one image and return what to show."""
        options = (["--auth", "api-key"] if use_api_key else ["--auth", "chatgpt"])
        options += ([] if copy_images else ["--no-copy"]) + ["--", path]
        args = gid.CLI.build_parser().parse_args(options)
        with captured_stderr() as printed:
            try:
                config = gid.CLI.get_config(args)
            except SystemExit:
                reason = " ".join(stderr_lines(printed)) or "Check config.json and the prompt files."
                raise Problem(f"GID could not read its settings. {reason}")
        gid.CLI.select_auth(args, config)

        if os.path.isdir(path):
            processor = gid.ImageProcessor(folder_path=path, config=config)
            # Rows change on this thread, so a snapshot taken here is consistent. The list then
            # shows every image from the start and fills each one in as it is described.
            processor.on_progress = lambda: wx.CallAfter(self.show_live_rows, rows_of(processor))
            processor.process_all()
            return RunResult(rows_of(processor), processor.workbook_path, processor.described_folder_path)
        short_desc, long_desc = gid.CLI.describe_single_image(path, config)
        if short_desc == "Error":
            raise Problem(long_desc)
        return RunResult([(os.path.basename(path), as_saved(short_desc), as_saved(long_desc))])

    # Running jobs off the window's thread

    def start_job(self, status: str, work, done_status, after: Optional[Callable] = None) -> None:
        """Run work() off the window's thread.

        done_status is the status line when it succeeds: text, None, or a function of
        work's result. after(result) runs once the window has reported success.
        """
        self.running = True
        self.errors_seen = 0
        self.status_text.SetValue(status)
        # Move focus before disabling, so a screen reader lands on the status line.
        self.status_text.SetFocus()
        self.set_inputs_enabled(False)
        self.gauge.SetRange(1)
        self.gauge.Pulse()
        self.on_log(status, logging.INFO)

        def run():
            # GID's printed messages (sign-in links, account notes) go to the activity log.
            # Anything on stderr is technical by now and goes to the technical log.
            try:
                with contextlib.redirect_stderr(TechnicalLog()), contextlib.redirect_stdout(StreamRelay(self)):
                    outcome = work()
                wx.CallAfter(self.on_job_done, outcome, None, done_status, after)
            except Exception as e:  # Reported in the window; the run never crashes the app.
                message = plain_message(e)
                if message is None:
                    TechnicalLog.record(status, e)
                    e = Problem(UNEXPECTED_PROBLEM)
                wx.CallAfter(self.on_job_done, None, e, done_status, None)

        threading.Thread(target=run, daemon=True).start()

    def set_inputs_enabled(self, enabled: bool) -> None:
        for control in self.inputs:
            control.Enable(enabled)
        for item in (self.menu_image, self.menu_folder, self.menu_describe, self.menu_sign_in, self.menu_sign_out,
                     self.menu_updates):
            item.Enable(enabled)

    def on_job_done(self, outcome, error: Optional[Exception], done_status, after: Optional[Callable]) -> None:
        if not self:
            return
        self.report_job(outcome, error, done_status)  # Any dialog here is closed before going on.
        if error is None and after is not None:
            after(outcome)
        elif self.pending_update is not None and not self.running:
            found, self.pending_update = self.pending_update, None
            self.offer_update(found)

    def report_job(self, outcome, error: Optional[Exception], done_status) -> None:
        self.running = False
        self.set_inputs_enabled(True)
        self.refresh_account()  # Also re-enables only the sign-in or sign-out menu item that applies.
        self.gauge.SetRange(1)
        self.gauge.SetValue(1 if error is None else 0)
        if error is not None:
            message = str(error) or error.__class__.__name__
            self.status_text.SetValue(f"Stopped: {message}")
            self.on_log(f"Stopped: {message}", logging.ERROR)
            self.status_text.SetFocus()
            if isinstance(error, gid.ChatGPTSignInRequired):
                if wx.MessageBox(f"{message}\n\nSign in to ChatGPT again now?", TITLE,
                                 wx.YES_NO | wx.ICON_WARNING, self) == wx.YES:
                    self.on_sign_in(None)
                return
            wx.MessageBox(message, TITLE, wx.OK | wx.ICON_ERROR, self)
            return
        if isinstance(outcome, RunResult):
            outcome.errors = self.errors_seen
            self.result = outcome
            self.show_result()
            count = len(outcome.rows)
            summary = f"Done. {count} {'description' if count == 1 else 'descriptions'}"
            if outcome.errors:
                summary += f", {outcome.errors} {'error' if outcome.errors == 1 else 'errors'}; see the activity log"
            done_status = summary + "."
            if self.has_workbook():
                done_status += " Open the workbook to review or edit them."
        elif callable(done_status):
            done_status = done_status(outcome)
        self.status_text.SetValue(done_status or "Done.")
        self.on_log(done_status or "Done.", logging.INFO)
        self.announce_finished(done_status or "Done.")

    def announce_finished(self, message: str) -> None:
        """Put focus on the results and signal completion, even when GID is in the background."""
        if wx.Window.FindFocus() in (self.results, self.long_text) and self.result.rows:
            pass  # Already reading results that arrived during the run: keep their place.
        elif self.result.rows:
            if self.results.GetFirstSelected() < 0:
                self.results.Select(0)
                self.results.Focus(0)
            self.results.SetFocus()
        else:
            self.describe_button.SetFocus()
        if not self.IsActive():
            self.RequestUserAttention()
            wx.adv.NotificationMessage(TITLE, message, self).Show()
        wx.Bell()

    def on_log(self, message: str, level: int) -> None:
        if not self:
            return
        if level >= logging.ERROR:
            self.errors_seen += 1
        self.log_text.AppendText(message + "\n")
        match = PROGRESS_LINE.match(message)
        if match:
            done, total = int(match.group(1)), int(match.group(2))
            self.gauge.SetRange(total)
            self.gauge.SetValue(done)
            self.status_text.SetValue(f"Described {done} of {total}.")

    # Results

    def show_result(self) -> None:
        self.show_rows()
        self.workbook_button.Enable(self.has_workbook())
        self.menu_workbook.Enable(self.has_workbook())
        self.menu_described.Enable(self.has_described_folder())
        self.menu_copy.Enable(bool(self.result.rows))

    def show_live_rows(self, rows: List[Tuple[str, str, str]]) -> None:
        """Show a run's rows while it is still going, as each image is described."""
        if not self or not self.running:
            return
        self.result.rows = rows
        self.show_rows()
        self.menu_copy.Enable(bool(rows))

    def show_rows(self) -> None:
        """Show self.result.rows, changing rows in place so someone reading keeps their place."""
        rows = self.result.rows
        names = [row[0] for row in rows]
        if names == self.shown_names and self.results.GetItemCount() == len(rows):
            for index, row in enumerate(rows):
                if self.results.GetItemText(index) != row_text(row):
                    self.results.SetItemText(index, row_text(row))
        else:
            index = self.results.GetFirstSelected()
            selected = self.shown_names[index] if 0 <= index < len(self.shown_names) else None
            self.results.DeleteAllItems()
            for index, row in enumerate(rows):
                self.results.InsertItem(index, row_text(row))
            if selected in names:
                index = names.index(selected)
                self.results.Select(index)
                self.results.Focus(index)
        self.shown_names = names
        row = self.selected_row()
        long_desc = row[2] if row else ""
        if self.long_text.GetValue() != long_desc:  # Only when the selected row changed.
            self.long_text.SetValue(long_desc)

    def has_workbook(self) -> bool:
        return bool(self.result.workbook_path and os.path.exists(self.result.workbook_path))

    def has_described_folder(self) -> bool:
        return bool(self.result.described_folder and os.path.isdir(self.result.described_folder))

    def selected_row(self) -> Optional[Tuple[str, str, str]]:
        index = self.results.GetFirstSelected()
        return self.result.rows[index] if 0 <= index < len(self.result.rows) else None

    def on_results_size(self, event) -> None:
        event.Skip()
        # Let the only column fill the list's width.
        wx.CallAfter(lambda: self.results and self.results.SetColumnWidth(0, wx.LIST_AUTOSIZE_USEHEADER))

    def on_result_selected(self, event) -> None:
        row = self.selected_row()
        self.long_text.SetValue(row[2] if row else "")

    def on_results_menu(self, event) -> None:
        """Right-click, Shift+F10 or the Applications key on the results list."""
        menu = wx.Menu()
        copy = menu.Append(wx.ID_ANY, "&Copy Descriptions\tCtrl+C")
        workbook = menu.Append(wx.ID_ANY, "Open &Workbook")
        described = menu.Append(wx.ID_ANY, "Open Described Fo&lder")
        copy.Enable(self.selected_row() is not None)
        workbook.Enable(self.has_workbook())
        described.Enable(self.has_described_folder())
        menu.Bind(wx.EVT_MENU, self.on_copy, copy)
        menu.Bind(wx.EVT_MENU, self.on_open_workbook, workbook)
        menu.Bind(wx.EVT_MENU, self.on_open_described, described)
        self.results.PopupMenu(menu)
        menu.Destroy()

    def on_results_key(self, event) -> None:
        if event.GetKeyCode() == ord("C") and event.GetModifiers() == wx.MOD_CONTROL:
            self.on_copy(event)
        else:
            event.Skip()

    def on_copy(self, event) -> None:
        row = self.selected_row()
        if not row:
            return
        if wx.TheClipboard.Open():
            try:
                wx.TheClipboard.SetData(wx.TextDataObject(f"{row[1]}\n\n{row[2]}"))
            finally:
                wx.TheClipboard.Close()
            self.status_text.SetValue(f"Copied the descriptions of {row[1] or row[0]}.")

    def on_open_workbook(self, event) -> None:
        if self.result.workbook_path and os.path.exists(self.result.workbook_path):
            open_path(self.result.workbook_path)

    def on_open_described(self, event) -> None:
        if self.result.described_folder and os.path.isdir(self.result.described_folder):
            open_path(self.result.described_folder)

    # Window

    # Updates

    def check_for_updates_quietly(self) -> None:
        """At startup, look for a newer GID in the background and offer it if there is one."""
        if not self or not self.updater.can_update():
            return

        def check() -> None:
            try:
                found = self.find_update()
            except Exception as e:  # Offline, or GitHub is unavailable: GID checks again next time.
                TechnicalLog.record("Checking for updates at startup", e)
                return
            if found:
                wx.CallAfter(self.offer_update, found)

        threading.Thread(target=check, daemon=True, name="update check").start()

    def find_update(self) -> Optional[Tuple[Dict[str, bytes], List[str]]]:
        files = self.updater.download()
        changed = self.updater.changed_files(files)
        return (files, changed) if changed else None

    def on_check_for_updates(self, event) -> None:
        if not self.updater.can_update():
            wx.MessageBox("This copy of GID is a git checkout. Update it with git pull instead.", TITLE,
                          wx.OK | wx.ICON_INFORMATION, self)
            return
        self.start_job(
            "Checking for updates.", self.find_update,
            lambda found: "A new version of GID is available." if found else "GID is up to date.",
            after=lambda found: self.offer_update(found) if found else None
        )

    def offer_update(self, found: Tuple[Dict[str, bytes], List[str]]) -> None:
        if not self:
            return
        if self.running:
            self.pending_update = found  # Offered when the run finishes.
            return
        answer = wx.MessageBox("A new version of GID is available.\n\nUpdate now? GID will restart, which takes "
                               "a moment. Your sign-in, settings and workbooks are kept.",
                               TITLE, wx.YES_NO | wx.ICON_INFORMATION, self)
        if answer == wx.YES:
            files, changed = found
            self.start_job("Updating GID.", lambda: self.updater.apply(files, changed),
                           "GID was updated. Restarting.", after=lambda _: self.restart())

    def restart(self) -> None:
        """Open the updated GID and close this window."""
        launcher = os.path.join(self.updater.install_dir, "Start GID.bat")
        path = self.path_text.GetValue().strip()
        if sys.platform == "win32" and os.path.exists(launcher):
            # Start GID installs any packages the new version needs, then opens its window.
            if path and sys.version_info >= (3, 10):  # Older Pythons cannot pass arguments.
                os.startfile(launcher, "open", f'"{path}"')
            else:
                os.startfile(launcher)
        else:
            subprocess.Popen([sys.executable, os.path.join(self.updater.install_dir, "gid_gui.py")]
                             + ([path] if path else []))
        self.Close(force=True)

    def on_open_technical_log(self, event) -> None:
        if os.path.exists(TECHNICAL_LOG):
            open_path(TECHNICAL_LOG)
        else:
            wx.MessageBox("GID has not recorded any technical problems.", TITLE, wx.OK | wx.ICON_INFORMATION, self)

    def on_about(self, event) -> None:
        info = wx.adv.AboutDialogInfo()
        info.SetName("GID")
        info.SetDescription("Generate short and long image descriptions.")
        info.SetWebSite(REPO_URL)
        wx.adv.AboutBox(info, self)

    def on_close(self, event) -> None:
        if self.running and event.CanVeto():
            answer = wx.MessageBox("GID is still working. Descriptions from this run that are not saved yet will "
                                   "be lost. Close anyway?", TITLE, wx.YES_NO | wx.NO_DEFAULT | wx.ICON_WARNING, self)
            if answer != wx.YES:
                event.Veto()
                return
        gid.logger.removeHandler(self.relay)
        event.Skip()


def main() -> None:
    TechnicalLog.trim()
    # Errors outside a run (in a menu command, say) are recorded too, never shown raw.
    sys.excepthook = lambda kind, error, tb: TechnicalLog.record("Unexpected error in the window", error)
    threading.excepthook = lambda hook: TechnicalLog.record(f"Unexpected error in {hook.thread.name}",
                                                            hook.exc_value)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Crisp text at every display scale.
        except (AttributeError, OSError):
            pass
    app = wx.App()
    if hasattr(app, "MSWEnableDarkMode"):
        app.MSWEnableDarkMode()  # Follows the Windows app theme; high contrast still takes precedence.
    frame = MainFrame(sys.argv[1] if len(sys.argv) > 1 else "")
    frame.Show()
    app.MainLoop()


if __name__ == "__main__":
    main()
