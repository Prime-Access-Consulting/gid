# GID - Generate Image Descriptions (Agent Notes)

## Purpose
Generate short and long textual descriptions for images using the OpenAI API. The tool can process a single image (stdout only) or a folder (an Excel workbook plus optional copies).

## Repository Layout
- `gid.py`: single entry point, all logic lives here
- `gid_gui.py`: the desktop window, and the only way Start GID runs GID (wxPython, native Win32/Cocoa controls; not yet tested on macOS). It holds no description logic: it calls `CLI.build_parser`, `CLI.get_config`, `CLI.select_auth`, `ImageProcessor`, `CLI.describe_single_image`, and `ChatGPTLogin` in a worker thread, reads progress from the `gid` logger ("N of M" lines), and shows `ImageProcessor.store.entries`. Accessibility rules: every input has a visible label created immediately before it (that is how screen readers name native controls) and a mnemonic that avoids the menu letters F, A, and H; move focus before disabling controls; keep results and status in focusable read-only fields or lists; keep the main screen to the Browse, Describe, and Open Workbook buttons and put everything else in menus. Check changes with an MSAA dump (role, name, shortcut per control), not only screenshots. The window shows only plain-language text: during a run stderr goes to `~/.config/gid/window-technical.log` (Help, Open Technical Log), unexpected exceptions are replaced by one plain sentence and their traceback is logged, and only GID's own error classes and the ValueError, ImportError, and OSError raised in gid.py keep their message. Under pythonw.exe the standard streams are None, so the window replaces them before importing gid. The results list has one column, so a screen reader reads each row once: the short description, which for a copied image is its new file name without the extension (`handle_image_result` stores the copy's final name, " 2" suffix included, as ShortDescription); a row without one reads as its original filename plus "not described yet". During a folder run the window sets `ImageProcessor.on_progress`, which process_all calls on its own thread after reserving rows and after each result, and snapshots `store.entries` there; so the list shows every image from the start and fills each row in place as it is described. When the run ends, focus and selection stay put if the user is already in the list or the long description. Sina asked for this so rows never repeat the original filename and the short description. At startup the window runs `Updater` (in gid.py) in the background: it downloads the main-branch ZIP (about 80 KB), compares it file by file with the install folder, and offers an update when anything differs; Yes writes the changed files and restarts through Start GID.bat so new packages install. Git checkouts are skipped. wxPython is in `requirements.txt` for Windows and macOS only, because Linux has no prebuilt wheels.
- `tests/`: `unittest` suites (`python -m unittest discover -s tests -t .`); `test_images.py` covers Described copies, XMP, and HEIC; `test_update.py` covers `Updater`
- `config.json.sample`: sample config (copy to `config.json` to override defaults)
- `requirements.txt`: OpenAI SDK, openpyxl (workbooks), Pillow (image preparation), pillow-heif (HEIC photos; Python 3.10+, prebuilt for Windows x64/ARM64, macOS, and Linux), HTTPX, PyJWT with cryptography (ChatGPT sign-in), filelock (serialized refresh), and pywin32 (Windows credential protection), and wxPython (the desktop window; Windows and macOS)
- `README.md`: user-facing docs
- `Start GID.bat`: double-click Windows setup and launcher. Creates a per-user virtual environment, installs `requirements.txt` with `--only-binary=wxPython` (a wxPython source build would hang setup), and opens `gid_gui.py` with the venv's `pythonw.exe`, passing a dropped image or folder. The console menu (`--interactive`) was removed on 2026-12-05 at Sina's request; there is no console fallback, so a failed setup says so and stops.
- `Update GID.bat`: double-click Windows updater. Downloads the main-branch GitHub ZIP with the built-in `curl.exe`, checks that it contains `gid.py`, and unpacks it over its own folder with the built-in `tar.exe --strip-components=1`. Sign-in (`~/.config/gid`), the venv (`%LOCALAPPDATA%\GID\venv`), and `config.json` are outside the ZIP, so they survive. Unpacking replaces the running batch file, so everything from the extract onward is one parenthesized block that cmd has already read; keep it that way. Refuses to run in a git checkout. `.bat` files must keep CRLF (`.gitattributes`).

## Run Commands
```bash
# Sign in with ChatGPT on this computer, then use the normal image and folder commands
python3 gid.py --login

# Process a folder of images (creates the descriptions workbook and optional copies)
python3 gid.py /path/to/images

# Process a single image (outputs descriptions to console only)
python3 gid.py /path/to/image.jpg

# Recursively process all image-containing folders below cwd
python3 gid.py --recurse

# Recursively process image-containing folders named final below cwd
python3 gid.py --recurse final

# Override config values
python3 gid.py /path/to/images --temperature 0.8 --length 1000 --no-copy

# Use a specific config file
python3 gid.py /path/to/images --config /path/to/config.json

# Select a different model
python3 gid.py /path/to/images --model gpt-6.2-astra

# Select reasoning effort for supported reasoning models
python3 gid.py /path/to/images --reasoning-effort high

# Omit the reasoning parameter for models that do not support it
python3 gid.py /path/to/images --model some-model --no-reasoning

# Select the system prompt from prompts/web.md
python3 gid.py /path/to/images --prompt web

# Enable composite detection
python3 gid.py /path/to/images --composites

# Verbose logging (OpenAI + HTTPX request logs)
python3 gid.py /path/to/images --verbose
```

## CLI Flags
- `path` (positional): folder or image file path; with `--recurse`, this must be a bare folder name filter
- `--recurse`: recursively process image-containing folders from cwd; optional positional values filter by folder name; skips generated `Described` folders, hidden folders, source-control folders, and common environment/cache folders
- `-k`, `--api-key`: OpenAI API key
- `--login [PROFILE]`, `--logout`, `--auth-status`: standalone commands for GID’s local ChatGPT connection
- `--auth {chatgpt,api-key}`: select billing for this run. A selected ChatGPT profile takes precedence over config and environment keys. An explicit `--api-key` selects API billing. Plan failures stop the run without changing billing methods.
- `-m`, `--model`: OpenAI model ID, passed directly to the API
- `-p`, `--prompt`: system prompt file stem from a searched `prompts/` directory, e.g. `web` for `prompts/web.md`
- `--reasoning-effort`: reasoning effort for supported models; choices are `none`, `low`, `medium`, `high`, `xhigh`, `max` (`gpt-6.2-sol` rejects `none`; a rejected value is a fatal error, like an unsupported temperature)
- `--no-reasoning`: omit the API `reasoning` parameter for models that do not support it
- `-t`, `--temperature`: sampling temperature
- `-l`, `--length`: max tokens (mapped to `max_output_tokens`, which includes reasoning tokens); a response cut off at this limit is retried once with double the budget, then reported as an error
- `--init` (alias `--init-tsv`): create the workbook with hashes and empty descriptions/context (folder mode only, no API calls)
- `--force-init` (alias `--force-init-tsv`): reset the workbook during `--init` instead of preserving existing rows/context
- `--composites`: enable automatic composite detection (off by default)
- `--no-composites`: disable automatic composite detection (default; useful to override config)
- `--show-composites`: list detected composite sets and their matching files (folder mode only, no API calls or output writes)
- `--write-sample-config [PATH]`: write built-in defaults to a sample config file and exit (default `config.json.sample`)
- `-n`, `--no-copy`: skip copying in folder mode
- `-w`, `--workers`: max worker threads in folder mode (`0` = auto)
- `-v`, `--verbose`: enable OpenAI + HTTPX request logs (the `HTTP_LOGGERS` list, which includes `httpx2` for newer SDKs) and per-image notes on how each file was prepared for upload
- `-c`, `--config`: path to config file

## Configuration Resolution
1. Start from `Config.DEFAULT_CONFIG` in `gid.py`, which defines the real defaults (model `gpt-6.2-sol`; temperature `1.0`; max tokens `4000`; reasoning effort `medium`; composites disabled; max workers `0`; max image megapixels `16`; prompt defaults).
2. If a user config file exists, deep-merge it over the code defaults. The first match wins:
   - `--config` path, else `config.json` in the folder being described (for a single image, its folder), else `config.json` next to `gid.py`, else `~/.config/gid/config.json`
   - The current working directory is never searched
3. CLI flags override config values.
4. `OPENAI_API_KEY` is used only if no API key was provided by file or CLI.
Note: local `config.json` should contain only values that need overriding. `config.json.sample` mirrors the code defaults plus documentation placeholders such as `"api_key": "..."`; runtime does not depend on it and it can be regenerated with `--write-sample-config`. Placeholder API keys are treated as unset. Model IDs are passed directly to the OpenAI API; GID does not resolve aliases such as `latest` or `5`. Use full model IDs: `gpt-5.6` turned out to be an API alias for `gpt-5.6-sol`, and there is no `gpt-6.2` alias. Use `{short_description_max_words}` in prompt text rather than duplicating the numeric word limit. Set `parameters.reasoning_effort` to `null` or pass `--no-reasoning` to omit the API `reasoning` parameter.
Prompt fields can be inline prompt text or prompt file references. Bare path-like values such as `web`, `Brief`, `web.md`, or `prompts/web.md` are references, not inline text; missing referenced prompt files are errors. Prompt directories are searched in the same order: next to the target folder, next to the active config file, next to `gid.py` for bundled prompts, and in `~/.config/gid/prompts`; never the current working directory. `-p/--prompt` overrides `prompt.system_prompt` with one of these prompt files. `prompt.instructions_prompt` is placed before the selected system prompt.

## Modes and Output
- **Folder mode** (path is a directory):
  - Collects images with extensions: `.png .jpg .jpeg .gif .bmp .tiff .webp .heic .heif`
  - Sorts filenames case-insensitively and preserves that order for new single-image workbook rows, while API calls still run in parallel.
  - Writes `descriptions.xlsx` (`DescriptionStore`; sheet `descriptions`, bold frozen header, wrapped text) with columns:
    - `OriginalFilename`, `ShortDescription`, `LongDescription`, `Context`, `Composite`, `SHA1`
  - The workbook is the source of truth. Reviewers edit it in Excel (Windows or Mac) and save as xlsx; GID reads it back on the next run. Every cell is written as text, so a value starting with `=` is never a formula. On Windows, GID refuses to start API work while Excel holds the workbook locked.
  - A legacy `descriptions.tsv` (same stem as the workbook) is imported once when no workbook exists, then ignored. A legacy TSV that is not valid UTF-8 (typically re-saved by another program) is a fatal error with guidance, never decoded with a guessed encoding.
  - Short and long descriptions are collapsed to one line on load, so line breaks typed in Excel do not trigger regeneration. Newlines inside context are preserved.
  - Common smart punctuation is normalized to ASCII punctuation in workbook text fields.
  - Uses SHA-1 hashes to skip files already present in the workbook and to skip duplicates within the same run.
  - If `ShortDescription` or `LongDescription` is empty or appears malformed for a hash, including generic long-description openings such as "The image shows" or a short description that is over the word limit or ends mid-phrase (dangling word, possessive, or unbalanced quotes), it will be reprocessed to fill in descriptions, and the reason is logged as `Regenerating <file>: ...`.
  - `--init` preserves existing matching rows by default; if content changes under the same filename/base, it preserves context but clears descriptions. `--force-init` resets rows.
  - Copies images into `Described/` by default; `--no-copy` keeps everything in the source folder. Copies are byte for byte except HEIC/HEIF, which are written as full-size upright JPEGs (quality 95, EXIF and ICC profile kept) because many Windows PCs cannot open HEIC. `FileHelper.write_described_copy` never overwrites an existing file and keeps the source's modification time. Source files are never modified.
  - JPEG and PNG copies (including HEIC-converted JPEGs) carry the long description in XMP as `Iptc4xmpExt:ArtworkContentDescription` (namespace `http://iptc.org/std/Iptc4xmpExt/2008-02-29/`), an attribute on `rdf:Description`; this field and form were chosen by Sina. `DescriptionMetadata` splices the JPEG APP1 XMP segment or PNG `iTXt` `XML:com.adobe.xmp` chunk directly, so pixels are never re-encoded. Existing XMP is merged through ElementTree (prefixes kept, any earlier value in attribute or element form replaced). In multi-picture JPEGs (iPhone HDR gain maps) the APP2 MPF index is patched: the first image's size always, later images' offsets only when the edit lands after the MPF header. GIF, BMP, TIFF, and WEBP copies stay byte for byte with an info note; unreadable structure or XMP leaves the copy unchanged with a warning. The text is the workbook's normalized `LongDescription` at copy time and is not re-synced after reviewer edits. Nothing is written for `--no-copy`, single-image mode, or composites.
  - Short description is sanitized for filename safety; collisions are resolved with `" 2"`, `" 3"`, ... up to 100.
  - Composite detection is disabled by default (enable with `--composites`):
    - Files named like `base_<number>.<ext>` are grouped into one composite set.
    - If `base.<ext>` exists, it is included in the composite set automatically.
    - The composite row uses `OriginalFilename` with an extension (e.g., `sina.jpg`).
    - All composite files are sent together in one request; component rows are skipped.
    - The composite row's SHA-1 is computed from ordered filenames + file hashes, so changes reprocess.
- **Single image mode** (path is a file):
  - Outputs short description, then long description to stdout.
  - No files are created.
- **Recursive mode** (`--recurse`):
  - Always starts at the current directory.
  - With no positional value, processes every image-containing folder below the current directory.
  - With a bare positional name such as `final`, processes only image-containing folders whose basename matches.
  - Rejects path-like values such as `.` or `./photos`; change directories first to recurse from another root.
  - Runs folder-mode behavior for each matched folder, respecting other CLI options.
  - Resolves folder-local config and prompt directories per matched folder unless `--config` is supplied.
  - Skips generated `Described` folders, hidden folders, source-control folders, and common environment/cache folders.

## Image Preparation (Important)
- `FileHelper.prepare_image` decides what is uploaded for each image. Most files go up byte for byte. A file is redrawn in memory (never on disk) when it has more than `processing.max_image_megapixels` pixels (default `16`), when its EXIF orientation says the camera stored it turned, or when its format is not JPEG, PNG, WEBP, or a still GIF.
- The frame is always sent whole and in proportion. Never crop, tile, or send portions of an image, and never enlarge one.
- Why 16 megapixels: the API passes large images at full size (`detail` is left at its default) and image tokens scale with pixels (about 12k at 10 MP, 19k at 16, 29k at 24.5). `gpt-5.6` misplaced and double-counted things and called upright photos sideways above roughly 12 MP, so the cap used to be 10. On 2026-12-02 eight 24.5 MP exhibit photos (most stored rotated, one upside down) were described twice each by `gpt-6.2-sol` at 10, 16, and full size and by `gpt-6.2-astra` at 10 and full size, then scored against full-resolution reference transcriptions and a blind layout review: no setup made a major layout or rotation error; `gpt-6.2-sol` at 16 had the best text precision and read plaque names best (it spelled an unusual name correctly where 10 MP substituted the common spelling); astra was no better and made more small slips. Frames above 16 are untested beyond 24.5 MP. Re-test before changing the cap or the model.
- HEIC/HEIF files are opened through `pillow-heif`, registered as a Pillow plugin at import. libheif applies the HEIF rotation (`irot`/`imir`) while decoding and pillow-heif resets the EXIF and XMP orientation to match, so the pixels arrive upright and are never turned twice. They are always redrawn, since the API does not take HEIF. Without the package, each HEIC image fails with an install hint and the rest of the batch continues.
- Redrawn photos are sent as JPEG (quality 90, no chroma subsampling); PNG and GIF sources and anything with transparency are sent as PNG. The MIME type comes from the file's contents, not its extension. Pillow reports phone multi-picture JPEGs as `MPO`; those are treated as JPEG.
- SHA-1 hashes come from the original file bytes, so preparation never affects skip or regenerate decisions.

## OpenAI Call Behavior (Important)
- Uses the Responses API with `input_image` content and `instructions` for the system prompt.
- API-key mode sends `max_output_tokens=<max_tokens>` and includes `temperature` only when it differs from the default 1.0. If a model rejects temperature, GID raises a fatal configuration error instead of processing the rest of the batch.
- ChatGPT plan mode uses OpenAI’s public-client OAuth flow with a loopback callback, verified ID tokens, protected per-user storage, and serialized refresh. It checks the account’s model catalog and streams Responses with `store=false`. Only completed descriptions are accepted. Explicit temperature and length settings are unsupported on this route.
- For a ChatGPT plan, prefer the configured model, then the bundled Sol default, then other listed image models in catalog order. Share the selection across folder workers and rewrites. Only model-specific rejections advance this list. Plan limits and sign-in errors stop the run.
- Sends `reasoning={"effort": <reasoning_effort>}` from config/CLI unless reasoning is disabled with config `null` or `--no-reasoning`. The default is `medium`.
- If a row has `Context`, it is appended to the prompt as additional image facts (treated as true).
- The request text ends with the frame orientation (`landscape`, `portrait`, or `square`) measured from the upright pixel size, rendered through `prompt.orientation_template` (`{orientation}` placeholder; composites list one entry per image; an empty template sends nothing). The bundled prompt closes the long description with it and mentions rotation or tilt only when unmistakable. Do not ask the model to judge the frame's shape itself: it has called portrait frames landscape.
- Composite rows use `prompt.composite_image_prompt` from config.
- Short descriptions are validated against `short_description_max_words` (default 10) and never truncated. An over-long short, or one that ends mid-phrase, triggers up to two text-only rewrite requests built from `prompt.short_retry_prompt`; if the model still cannot comply, the image is reported as an error and left for the next run.
- A response that breaks the SHORT/LONG layout is resent once with the images plus `prompt.format_retry_prompt`, which quotes the rejected response and the reason.
- The bundled default prompt mandates verbatim transcription of all visible text, including labels, credit lines, and fine print; text is never summarized. Braille is the one exception: it is named ("a sign in print and braille"), never decoded, and never called raised dots. Text is copied letter for letter, never corrected, completed, or standardized to the form the model expects: on hard text the model otherwise writes stock wording (diploma Latin, the usual spelling of a name). Incidental writing that cannot be read with confidence is left out without comment; illegibility is noted only for a single sign or document seen up close, and in a wide view of a room, exhibit, or wall the unreadable small print on each panel counts as incidental.
- The bundled default prompt opens the long description with the subject and what is happening (never "A photograph shows...", the camera angle, or the frame), names the medium only for non-photographs, describes setting and background last, and leaves out incidental clutter. These rules came from reviewer edits; check a reviewer's before-and-after workbooks before loosening them.
- The bundled instructions prompt instructs the model to output:
  - `SHORT: ...` on line 1
  - `LONG: ...` on line 2
- The response parser accepts:
  - `SHORT:` and `LONG:` labels (with common punctuation like `:` or `-`)
  - Legacy two-line output only when the first line plausibly fits the short-description field
  - Malformed responses are rejected instead of using the first words of the long description as the short description
  - A SHORT value that wraps onto extra lines is joined into one line and then judged by word count, so it goes through the short rewrite path rather than being rejected outright

## Code Style Notes
- Standard library imports first, then third-party, then local
- 4-space indentation; partial type hints via `typing`
- Uses `ThreadPoolExecutor` for parallel describing
- Log output is minimal by default; `--verbose` enables HTTP request logs
