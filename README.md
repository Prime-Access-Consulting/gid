# GID - Generate Image Descriptions

GID generates short, filename-friendly image descriptions and longer human-readable descriptions with an OpenAI model. On Windows it runs as an accessible desktop window; `gid.py` is the same tool on the command line. It can process one image, one folder, or many folders recursively, and stores folder results in a resumable Excel workbook that reviewers can edit directly.

## Start on Windows

[Download GID as a ZIP](https://github.com/Prime-Access-Consulting/gid/archive/refs/heads/main.zip)

1. In File Explorer, select **Extract All** on the GID ZIP. Open the extracted folder and double-click **Start GID.bat**.
2. The first time, GID prepares itself, which can take a few minutes. If Python is missing, it offers to install it for your Windows account. Then the GID window opens.
3. Paste the path of an image or folder, choose **Browse**, or drop one onto the window, then select **Describe**. If you are not signed in yet, GID offers to sign you in: your browser opens, you choose your ChatGPT account and allow GID to use your plan, and you return to GID.

For a folder, GID writes the descriptions workbook and copies each image into a `Described` folder under its new name. The results list fills in as each image is described, so you can read results while the rest are still being worked on. Each row is the image's short description, which is also its new name. The long description of the selected row appears below the list, and **Open Workbook** opens the workbook for review. For one image, the descriptions appear in the window and no files are written.

Next time, open **Start GID.bat** again or drop an image or folder onto it. The launcher keeps its Python packages under `%LOCALAPPDATA%\GID\venv`.

The window is built from standard Windows controls, so screen readers, keyboard navigation, high contrast, and text scaling work as in other Windows apps. Every field has a visible label and an Alt shortcut, and the main screen has only three buttons: **Browse**, **Describe**, and **Open Workbook**. Sign-in is in the **Account** menu. Copying a row's descriptions and opening the `Described` folder are in the results list's context menu and the **File** menu. The window shows only plain-language messages; if something unexpected goes wrong, it says so and saves the technical details to a log you can open from the **Help** menu.

### Updates

When GID starts, it checks GitHub for a newer version. If there is one, it asks whether to update; choose **Yes** and GID replaces its files and restarts. You can also choose **Help**, then **Check for Updates**. **Update GID.bat** does the same from File Explorer while GID is closed. Your ChatGPT sign-in, the Python setup, and any `config.json` are not part of the download, so they are kept and you do not sign in again. Restarting through **Start GID.bat** installs any new packages. Edits to bundled files such as `prompts/default.md` are replaced, so keep custom prompts under a different name. A copy of GID that is a git checkout does not update this way; use `git pull` there.

## What It Does

- Generates both short and long descriptions for image files.
- Processes a single image to stdout, a folder to a workbook, or matching folders recursively.
- Writes a `descriptions.xlsx` workbook with original filename, descriptions, optional context, composite status, and SHA-1 hash.
- Preserves work between runs by using SHA-1 hashes and regenerating only missing or malformed descriptions.
- Reads reviewer edits back from the workbook on the next run, so descriptions can be corrected in Excel on Windows or Mac without any encoding round trip.
- Supports a context-first workflow with `--init`, so users can add per-image facts before generation.
- Optionally copies described images into a `Described/` folder using sanitized short descriptions as filenames, with the long description embedded in each JPEG and PNG copy's XMP metadata (`Iptc4xmpExt:ArtworkContentDescription`).
- Can skip copying with `--no-copy` and keep all output in the source folder.
- Transcribes every piece of visible text word for word in the long description, and never truncates short descriptions: an over-long or mid-phrase short description is sent back to the model for a rewrite.
- Resamples oversized photos down to a size the model reads accurately before upload, always as a whole frame: images are never cropped or split into parts, and the files on disk are never changed.
- Reads iPhone HEIC photos (`.heic`, `.heif`) without any extra steps: they are converted to JPEG in memory for upload, and their copies in `Described/` are JPEGs that any computer can open. The original HEIC files are left as they are.
- Supports prompt files, custom config files, model overrides, reasoning controls, and temperature/max-token settings.
- Supports optional composite detection for filename sequences such as `base_1.jpg`, `base_2.jpg`, `base_3.jpg`.

## Installation

### Prerequisites

- Python 3.8+
- A ChatGPT account that can authorize plan usage in GID, or an OpenAI API key with access to the configured model. GID defaults to `gpt-6.2-sol`.

### Command-line setup

1. Clone the repository:

   ```bash
   git clone https://github.com/prime-access-consulting/gid.git
   cd gid
   ```

2. Install dependencies:

   ```bash
   python3 -m pip install -r requirements.txt
   ```

   On Windows, use `py -3` or `python` if that command points to Python 3. HEIC support comes from the `pillow-heif` package, which is installed on Python 3.10 and newer; on older Python, GID reports HEIC files as errors and processes everything else.

3. To use your ChatGPT plan, run:

   ```bash
   python gid.py --login
   ```

   Choose your account and workspace in the browser and allow GID to use your ChatGPT plan. Return to the terminal for confirmation. You can then run `python gid.py photo.jpg` or pass a folder. GID prints the selected account to stderr so single-image stdout contains only the descriptions.

   To use API billing instead, set your own API key:

   ```bash
   # Linux/macOS
   export OPENAI_API_KEY=your_api_key_here

   # Windows Command Prompt
   set OPENAI_API_KEY=your_api_key_here

   # Windows PowerShell
   $env:OPENAI_API_KEY="your_api_key_here"
   ```

   You can also pass a key per command:

   ```bash
   python3 gid.py /path/to/images --api-key your_api_key_here
   ```

## Quick Start

Pass `gid.py` an image or folder to process it. Running `python gid.py` with no arguments prints command-line help. The desktop window is `gid_gui.py`; on Windows, **Start GID.bat** opens it.

Process a folder of images:

```bash
python3 gid.py /path/to/images
```

By default, folder mode creates `Described/descriptions.xlsx` and copies processed images into `Described/` with filenames based on their short descriptions.

Process a folder without copying images:

```bash
python3 gid.py /path/to/images --no-copy
```

With `--no-copy`, GID writes `descriptions.xlsx` directly in the source folder.

Process one image:

```bash
python3 gid.py /path/to/image.jpg
```

Single-image mode prints the short description and long description to stdout. It does not write files.

### Manage your ChatGPT sign-in

- Run `python gid.py --auth-status` to see the default billing method, profile name, and sign-in state. Review plan usage and set limits in [ChatGPT Settings](https://chatgpt.com/settings/usage).
- After `--login`, GID prefers the selected ChatGPT profile even if `OPENAI_API_KEY` or a folder config contains a key. To use your existing key for one run, pass `--auth api-key`. Passing `--api-key` also selects API billing for that run.
- Run `python gid.py --login work` to connect a separately named account or workspace. Use `--login` alone to reconnect the current profile, or `--login default` to return to a profile named `default`.
- Run `python gid.py --logout` to revoke the active session and remove its tokens from this computer. The profile stays selected so a later run prompts for sign-in. Use `--auth api-key` to switch billing explicitly.
- GID saves credentials under your user account in `~/.config/gid/chatgpt.session`. Windows encrypts the file for the current user. On macOS and Linux only the owner has file permissions. Anyone you share GID with signs in on their own computer.
- GID uses the requested model when your ChatGPT account offers it. If it is unavailable, GID prefers `gpt-6.2-sol`, then tries other listed image models in the order supplied by your account. GID names each fallback in the terminal. API-key runs use the exact configured model.
- If a plan limit stops a folder run, completed descriptions are saved. Rerun the same command when usage is available again.

ChatGPT plan requests use streaming. This route supports image descriptions and reasoning effort. Temperature and output-token limits require API-key mode. Leave both at their config defaults and omit `--temperature` and `--length` when using your ChatGPT plan. [OpenAI’s supported request options](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)

Recursively process every image-containing folder below the current directory:

```bash
python3 gid.py --recurse
```

Recursively process only folders named `final` below the current directory:

```bash
python3 gid.py --recurse final
```

## Common Workflows

### Add Context Before Describing

Create the workbook with image hashes and empty description/context fields:

```bash
python3 gid.py /path/to/images --init
```

Fill in the `Context` column with per-image facts, then run GID normally:

```bash
python3 gid.py /path/to/images
```

`--init` does not call the API. By default, rerunning it preserves existing rows, context, and descriptions when hashes still match. If a file changes under the same filename or composite base, GID preserves context and clears descriptions so the row can be regenerated. Use `--force-init` to reset the workbook.

### Review and Edit Descriptions

Open `Described/descriptions.xlsx` in Excel on Windows or Mac, edit the `ShortDescription`, `LongDescription`, or `Context` cells, save it as an Excel workbook, and close it. The next GID run reads the edited rows back:

- Edited rows are kept as long as the short description still fits the filename rules (at most `short_description_max_words` words, a complete phrase, no forbidden characters) and the long description is present.
- Rows that fail those checks are regenerated, and GID logs the reason as `Regenerating <file>: ...`.
- Line breaks typed inside a description cell are collapsed to one paragraph. Line breaks inside `Context` are preserved.

Do not save the workbook as CSV or tab-delimited text; Excel writes those in a legacy encoding that damages accented characters.

### Tune Generation

Use a specific model:

```bash
python3 gid.py /path/to/images --model gpt-6.2-astra
```

Adjust temperature with an API key:

```bash
python3 gid.py /path/to/images --auth api-key --temperature 0.7
```

Temperature defaults to `1.0`. GID only sends `temperature` when it differs from the default; if the selected model rejects temperature, GID exits with a clear error instead of continuing through the batch.

Adjust max output tokens with an API key:

```bash
python3 gid.py /path/to/images --auth api-key --length 1200
```

The `--length` value is the model's whole output budget, including any reasoning tokens. If a response is cut off at that limit, GID retries once with double the budget and reports an error for that image if it is still cut off, rather than saving a truncated description.

Set reasoning effort for models that support it:

```bash
python3 gid.py /path/to/images --reasoning-effort high
```

Omit the reasoning parameter for models that do not support it:

```bash
python3 gid.py /path/to/images --model some-model --no-reasoning
```

### Use Prompt Files

Use `prompts/web.md` as the system prompt:

```bash
python3 gid.py /path/to/images --prompt web
```

Prompt references such as `web`, `web.md`, and `prompts/web.md` refer to Markdown prompt files. Missing referenced prompt files are fatal errors.

### Composite Images

Composite processing is disabled by default. Enable it when files represent one logical image set:

```bash
python3 gid.py /path/to/images --composites
```

GID detects files named with the `base_<number>.<ext>` pattern, such as `sina_1.jpg`, `sina_2.jpg`, and `sina_3.jpg`. If `sina.jpg` also exists, it is included in the composite set. Component rows are skipped during processing, and one composite row receives the generated description.

To add shared context first:

```bash
python3 gid.py /path/to/images --init --composites
```

Then add context to the composite row and rerun with `--composites`.

## Recursive Processing

`--recurse` always starts from the current directory.

With no positional value, GID processes every folder below the current directory that directly contains image files:

```bash
python3 gid.py --recurse
```

With a positional value, it must be a bare folder name filter:

```bash
python3 gid.py --recurse final
```

Path-like values such as `.` or `./photos` are rejected in recursive mode. To recurse from another location, change into that directory first and run `python3 /path/to/gid.py --recurse`.

Recursive mode skips generated `Described` folders, hidden folders, source-control folders, and common environment/cache folders. Other CLI options are applied to every matched folder. Folder-local `config.json` files and `prompts/` directories are resolved per matched folder unless `--config` is supplied.

## Configuration

GID starts from defaults defined in `gid.py`, then merges config file values, then applies CLI overrides.

If `--config` is supplied, GID uses that file for every target and the file must exist. Otherwise, config files are searched in this order:

1. `config.json` in the target folder (for a single image, the folder that holds it)
2. `config.json` next to `gid.py`
3. `~/.config/gid/config.json`

The current working directory is not searched, so running GID from a different folder never changes the result.

Placeholder API keys such as `"..."` are treated as unset, so `OPENAI_API_KEY` can still provide the key.

The config file is strict JSON. Comments are not allowed in the file itself.

```json
{
  "api": {
    "api_key": "...",
    "model": "gpt-6.2-sol"
  },
  "parameters": {
    "temperature": 1.0,
    "max_tokens": 4000,
    "reasoning_effort": "medium"
  },
  "processing": {
    "no_copy": false,
    "no_composites": true,
    "max_workers": 0,
    "max_image_megapixels": 16.0,
    "verbose": false
  },
  "output": {
    "output_folder_name": "Described",
    "workbook_filename": "descriptions.xlsx"
  },
  "prompt": {
    "system_prompt": "default",
    "instructions_prompt": "instructions",
    "single_image_prompt": "Describe the following image using the required SHORT/LONG output format.",
    "composite_image_prompt": "Describe the following images together as a single composite using the required SHORT/LONG output format.",
    "context_template": "Additional image facts provided by the user (treat as true and naturally incorporate that knowledge if helpful or necessary to inform the description): {context}",
    "orientation_template": "Frame orientation, measured from the image file: {orientation}.",
    "format_retry_prompt": "Your previous response was rejected because it {problems}. The rejected response was:\n\n{previous_response}\n\nDescribe the image or images again, following the required SHORT/LONG output format exactly.",
    "short_retry_prompt": "The short description below was rejected because it {problems}. Rewrite it as a complete, self-contained phrase of no more than {short_description_max_words} words that names the main subject. Keep the original meaning, and use the long description only to decide what matters most. Do not use quotation marks of any kind or the characters \\ / : * ? \" < > |. Do not end with punctuation, an article, a preposition, a conjunction, or a possessive. Reply with exactly one line in the form: SHORT: <short description>\n\nRejected short description: {short_description}\n\nLong description: {long_description}",
    "short_description_max_words": 10
  }
}
```

Key settings:

| Setting | Notes |
| --- | --- |
| `api.api_key` | Optional; prefer `OPENAI_API_KEY` or `--api-key` for secrets. |
| `api.model` | Preferred model ID on a ChatGPT plan. In API-key mode, GID sends the exact ID. |
| `parameters.temperature` | Sampling temperature. Not every model supports this parameter. |
| `parameters.max_tokens` | Maximum response tokens, mapped to `max_output_tokens`, which includes reasoning tokens. A response cut off at this limit is retried once with double the budget. |
| `parameters.reasoning_effort` | `none`, `low`, `medium`, `high`, `xhigh`, `max`, or `null` to omit reasoning. Models accept different subsets: `gpt-6.2-sol` takes `low` through `max` and rejects `none`. A value the model rejects stops the run before any other image is sent. |
| `processing.no_copy` | `true` writes the workbook in the source folder instead of `Described/` and copies nothing. |
| `processing.no_composites` | `true` disables automatic composite detection. |
| `processing.max_workers` | Maximum worker threads in folder mode; `0` means auto. |
| `processing.max_image_megapixels` | Images with more pixels than this are resampled down to it before upload; see Image Preparation. Must be greater than 0. |
| `output.output_folder_name` | Folder used for copied output and the workbook when copying is enabled. |
| `output.workbook_filename` | Workbook filename. A legacy `.tsv` with the same stem is imported once when no workbook exists. |
| `prompt.orientation_template` | Added to each request to state the frame's orientation (`landscape`, `portrait`, or `square`) as measured from the image file. Placeholder: `{orientation}`. Set to `""` to send nothing. |
| `prompt.format_retry_prompt` | Sent with the images, once, when a response breaks the SHORT/LONG layout. Placeholders: `{problems}`, `{previous_response}`. |
| `prompt.short_retry_prompt` | Sent text-only, up to twice, when the short description is too long or ends mid-phrase. Placeholders: `{problems}`, `{short_description}`, `{long_description}`. |
| `prompt.short_description_max_words` | Maximum words in the short description. Never enforced by truncation; see Prompt Behavior. |

Regenerate the sample config from built-in defaults:

```bash
python3 gid.py --write-sample-config
```

## Image Preparation

GID sends each image to the model as a whole frame. Most files are uploaded exactly as they are on disk. A file is redrawn in memory first, without touching the original, in three cases:

- **It is larger than `processing.max_image_megapixels` (default `16`).** The API passes large images through at full size and charges image tokens in proportion to their pixels. The older `gpt-5.6` misplaced and double-counted things above roughly 12 megapixels, so the limit used to be 10. In a blind review of eight exhibit photos, `gpt-6.2-sol` and `gpt-6.2-astra` made no such errors at 16 or 24.5 megapixels, and `gpt-6.2-sol` read plaque names and other fine print best at 16, so larger images are resampled down to that size. A 24-megapixel phone photo (5712 x 4284) is sent at 4618 x 3464.
- **The camera stored it turned.** Phone photos held upright are usually stored sideways with an EXIF rotation note. GID turns the pixels upright itself rather than relying on the API to read the note.
- **The format is not one the API accepts.** BMP and TIFF files are converted, and an animated image is sent as a still of its first frame.

Resampling keeps the frame's proportions: an image is never cropped, never split into parts, and never enlarged. Photos are re-encoded as high-quality JPEG; PNG and GIF graphics and anything with transparency stay lossless PNG. The megapixel limit is about pixel count, not file size: a 4 MB JPEG can still be a 24-megapixel image.

SHA-1 hashes are always computed from the original file, so preparing an image for upload never changes which rows are skipped or regenerated. Run with `--verbose` to log how each file was prepared.

## Prompt Behavior

Prompt fields can be inline prompt text or prompt file references. Bare path-like values such as `web`, `Brief`, `web.md`, and `prompts/web.md` are treated as prompt file references, not inline prompt text. Inline prompt text should be actual prompt prose, usually a full sentence or paragraph.

Prompt directories are searched in this order:

1. `prompts/` next to the target folder
2. `prompts/` next to the active config file
3. Bundled `prompts/` next to `gid.py`
4. `~/.config/gid/prompts`

As with config files, the current working directory is not searched.

`--prompt NAME` overrides `prompt.system_prompt` with one of those prompt files. `prompt.instructions_prompt` is placed before the selected system prompt so reusable output-format instructions stay prominent across prompt variants.

Use `{context}` in `context_template`; it is replaced with the row's `Context` value. Use `{orientation}` in `orientation_template`. Use `{short_description_max_words}` in prompt text when referring to the configured short-description length. The retry prompts take `{problems}` plus `{previous_response}` for `format_retry_prompt`, or `{short_description}` and `{long_description}` for `short_retry_prompt`.

The bundled instructions prompt asks the model to return two labeled fields:

```text
SHORT: <short description>
LONG: <long description>
```

GID strips these labels when saving to the workbook. Long descriptions are saved as one plain-text paragraph. If the model returns a malformed response, GID rejects that result instead of inventing a filename from the long description.

The short description is never truncated. If the model returns more than `short_description_max_words` words, or a phrase that ends mid-thought (for example on "with", a possessive, or an unclosed quotation mark), GID sends a small text-only follow-up asking the model to rewrite it, up to two times, and reports an error for that image if it still cannot get a valid one. If a response does not use the SHORT/LONG layout at all, GID resends the images once together with the rejected response and the reason.

The bundled default prompt requires every piece of visible text in an image to be transcribed word for word in the long description, including labels, credit lines, and fine print. Text is never summarized. Two things are deliberately not transcribed: braille, which is named (for example "a sign in print and braille") but never decoded or described as raised dots, and incidental writing that cannot be read with confidence, such as a signature or tiny background print, which is left out without comment.

Long descriptions open with the subject and what is happening rather than with the medium ("A photograph shows...") or the camera angle. The medium is named only when it is not an ordinary photograph, and the setting and background are described last.

GID measures each frame's orientation from the image file and states it in the request through `prompt.orientation_template`. The bundled default prompt closes the long description with it, for example "The photo is in landscape orientation." The model is told to use the measured value rather than judge the frame itself, and to add that a picture is sideways, upside down, or tilted only when that is unmistakable, because its own sense of orientation is unreliable. For composites, the request lists the orientation of each image in order.

## Output Format

### Workbook

Folder mode writes `descriptions.xlsx` with one sheet named `descriptions` and these columns:

1. `OriginalFilename`: Original image filename.
2. `ShortDescription`: Short description suitable for filenames, at most `short_description_max_words` words as written by the model, never truncated.
3. `LongDescription`: Detailed description of the image content.
4. `Context`: Optional per-image facts supplied by a user.
5. `Composite`: `yes` or `no`; `yes` means the row represents a composite image set.
6. `SHA1`: SHA-1 hash used for deduplication and resumability.

The workbook is Unicode throughout, so accented characters survive editing in Excel on any platform. Every value is stored as text, so a description that starts with `=` is never treated as a formula. Long descriptions are one plain-text paragraph, and line breaks typed into a description cell are collapsed on the next run. Newlines inside `Context` are preserved. Common smart punctuation is normalized to ASCII punctuation. On Windows, GID refuses to start while the workbook is open in Excel, so a batch is never lost to a locked file.

If `ShortDescription` or `LongDescription` is empty or appears malformed, including generic long-description openings such as "The image shows" or a short description that is over the word limit or ends mid-phrase, GID will regenerate that row.

### Legacy TSV Files

Folders described by earlier versions of GID contain `descriptions.tsv`. When no workbook exists yet, GID imports the TSV once, writes the workbook, and ignores the TSV from then on. A TSV that another program re-saved in a non-UTF-8 encoding is rejected with a message naming the file; re-save it as UTF-8 or delete it to regenerate.

### Described Folder

Unless `--no-copy` is set, processed images are copied to `Described/` with filenames based on their short descriptions. Filename collisions are resolved with numeric suffixes.

HEIC photos are copied as full-size, upright JPEGs (quality 95) that keep the photo's EXIF data, XMP, color profile, and modification time, because many Windows computers cannot open HEIC files. The workbook's `OriginalFilename` still names the HEIC file.

#### Description metadata

Each JPEG and PNG copy carries its long description in XMP, as the IPTC Extension property `Iptc4xmpExt:ArtworkContentDescription` (namespace `http://iptc.org/std/Iptc4xmpExt/2008-02-29/`), written as an attribute on `rdf:Description`. HEIC photos qualify, because their copies are JPEGs. The text is the same as the workbook's `LongDescription` when the copy is made.

- Only copies are written. Source images are never modified, and nothing is written with `--no-copy`, in single-image mode, or for composite rows.
- The description is added at the file-structure level, so the image is never re-encoded. Existing EXIF and XMP are kept: any earlier `ArtworkContentDescription` is replaced and every other XMP property is left alone. Multi-picture JPEGs from phones, which store an HDR gain map after the main image, keep their second image readable.
- GIF, BMP, TIFF, and WEBP copies are copied byte for byte without the description, and GID logs a note for each. A file whose structure or XMP cannot be read is also copied unchanged, with a warning.
- The metadata is not updated when reviewers later edit the workbook, so a copy keeps the description it was made with.

## CLI Reference

```text
usage: gid.py [-h] [--login [PROFILE] | --logout | --auth-status]
              [--auth {chatgpt,api-key}] [--recurse] [-t TEMPERATURE] [-l LENGTH] [-n] [-k API_KEY]
              [-w WORKERS] [-v] [-c CONFIG] [--init] [--force-init]
              [--composites | --no-composites] [--show-composites]
              [--write-sample-config [PATH]] [-m MODEL] [-p NAME]
              [--reasoning-effort {none,low,medium,high,xhigh,max} | --no-reasoning]
              [path]

positional arguments:
  path                  Path to folder or single image file. With --recurse,
                        this must be a bare folder name to find.

options:
  -h, --help            show this help message and exit
  --login [PROFILE]     Connect or reconnect a ChatGPT account in your browser.
  --logout              Sign out of the active ChatGPT profile.
  --auth-status         Show the default billing method and saved profiles.
  --auth {chatgpt,api-key}
                        Select the billing method for this run.
  --recurse             Recursively process image-containing folders from the
                        current directory. An optional positional value
                        filters by folder name.
  -t, --temperature TEMPERATURE
                        Sampling temperature for OpenAI (default=1.0).
  -l, --length LENGTH   Max tokens (default=4000).
  -n, --no-copy         If provided, do NOT copy files to the output folder
                        (folder mode only).
  -k, --api-key API_KEY
                        OpenAI API key (overrides config file and environment
                        variable).
  -w, --workers WORKERS
                        Maximum number of concurrent workers in folder mode
                        (0=auto, default=0).
  -v, --verbose         Enable verbose output including HTTP requests.
  -c, --config CONFIG   Path to the configuration file (default: config.json
                        in the folder being described, then next to gid.py,
                        then ~/.config/gid/config.json)
  --init, --init-tsv    Create the workbook with hashes and empty
                        descriptions/context, without calling the API (folder
                        mode only; use --composites to include composite
                        rows).
  --force-init, --force-init-tsv
                        Reset the workbook when using --init instead of
                        preserving existing rows/context.
  --composites          Enable automatic composite detection (folder mode
                        only).
  --no-composites       Disable automatic composite detection (default; useful
                        to override config).
  --show-composites     List discovered composite sets and their matching
                        files (folder mode only; no API calls or output
                        writes).
  --write-sample-config [PATH]
                        Write built-in defaults to a sample config file and
                        exit (default: config.json.sample).
  -m, --model MODEL     OpenAI model ID to send to the API (default: gpt-6.2-sol).
  -p, --prompt NAME     System prompt file name from a prompts/ directory (for
                        example: web for prompts/web.md).
  --reasoning-effort {none,low,medium,high,xhigh,max}
                        Reasoning effort for supported models (default:
                        medium). Choices: none, low, medium, high, xhigh, max.
  --no-reasoning        Do not send a reasoning parameter; use this for models
                        that do not support reasoning.
```

## License

[Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE)

This project is licensed for non-commercial use only. If you'd like to use this project for commercial purposes, please contact the author.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

This tool uses OpenAI's API to generate image descriptions.
