# Vocal-to-Remix PHP GUI

PHP frontend for the model. The page (`index.php`) collects a vocal upload +
prompt + generation settings, `api/generate.php` validates them and launches
`src/4_inference.py` as a detached background job, the browser polls
`api/status.php` for progress/log output, and `api/download.php` streams the
resulting `remix.wav` / `remix.mp3` (with HTTP Range support for seeking).

```
php_gui/
├── index.php          # UI (upload, presets, sliders, player, recent generations)
├── lib.php            # shared helpers (paths, python binary, job state)
├── config.php         # python_bin override, max upload size
└── api/
    ├── generate.php   # POST upload -> job id (background Python job)
    ├── status.php     # GET ?job=<id> -> state, log tail, file URLs
    └── download.php   # GET ?job=<id>&file=remix.wav|remix.mp3[&download=1]
```

Jobs, inputs, logs and outputs are stored in `../outputs/jobs/<job_id>/`
(`job.sh`, `log.txt`, `meta.json`, `input.<ext>`, `remix.wav|mp3`).

## Run (development, PHP built-in server)

```bash
# GUI-only setup (installs/checks PHP 8+, lints this GUI, creates outputs/;
# does NOT install the LLM stack - that is ./setup.sh in the project root):
./setup_gui.sh

# One-time core install (for actual generation): cd vocal_to_remix && ./setup.sh && source activate.sh
# From the project root (the folder containing php_gui/):
php -S 127.0.0.1:8080 -t .
# Open http://127.0.0.1:8080/php_gui/
```

## Run (Apache / nginx + php-fpm)

1. Set the web server document root to the project root (`vocal_to_remix/`)
   and enable PHP execution for `php_gui/` (deny direct access to
   `data/`, `src/`, `checkpoints/` if you prefer a locked-down setup —
   in that case put only `php_gui/` under the docroot and adjust
   `vr_root()` in `lib.php`).
2. Raise PHP limits for audio uploads: `upload_max_filesize` and
   `post_max_size` ≥ 200M (or your `max_upload_mb` in `config.php`).
3. The web-server user needs write access to `outputs/` and execute
   access to the venv python. On Linux it runs detached via `nohup bash`,
   so no `shell_exec` allow-list tweaks are normally required.
4. MP3 output needs `ffmpeg` on the server (`apt install ffmpeg`).

## Which Python is used?

`lib.php::vr_python_bin()` resolves in order:
`$VOCAL_PY` / `$PYTHON_BIN` environment → `python_bin` in `config.php` →
`<project>/venv/bin/python` → `python3`. Generation therefore uses the
project venv (with torch/audiocraft) when `./setup.sh` has been run.

## Security notes

All shell arguments go through `escapeshellarg()`, checkpoint names are
validated against the actual files in `checkpoints/` (or the literal
`pretrained`), uploads are extension-whitelisted and size-limited, and job
ids are restricted to `[A-Za-z0-9_-]`. Treat the endpoint as trusted-LAN
only unless you add authentication in front of it.
