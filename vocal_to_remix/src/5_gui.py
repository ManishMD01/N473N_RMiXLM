#!/usr/bin/env python3
"""
Gradio GUI for the Vocal-to-Remix model.

Upload an isolated vocal, pick/typed a style prompt, press Generate and
listen to the remix. Uses the exact same RemixGenerator as the CLI in
src/4_inference.py, so GUI and CLI results are identical for the same
settings. The model is loaded lazily on the first Generate click (and
reloaded only when the checkpoint/device selection changes), so the UI
starts instantly and can also be used with the base pretrained model
before any fine-tuning has been done.

Run:
    python src/5_gui.py [--server-name 0.0.0.0 --server-port 7860 --share]

Then open http://127.0.0.1:7860 in a browser.
Generated files are saved under outputs/ in the project root.
"""

import argparse
import gc
import importlib.util
import logging
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import gradio as gr
except ImportError:  # allow `--help` / import without gradio installed
    gr = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train_config.yaml"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

PRETRAINED_VALUE = "__pretrained__"

STYLE_PRESETS: Dict[str, str] = {
    "Custom…": "",
    "Energetic house": "energetic house remix, 128 bpm, driving bassline, punchy kick and crisp hi-hats",
    "Melodic techno": "melodic techno, 125 bpm, atmospheric pads, rolling bassline",
    "Dubstep drop": "aggressive dubstep, 140 bpm, half-time drums, heavy growl bass",
    "Chill lo-fi": "chill lo-fi hip hop beat, 90 bpm, dusty drums, jazz chords, vinyl crackle",
    "Uplifting trance": "uplifting trance, 138 bpm, euphoric supersaw lead, emotional breakdown",
    "Deep house": "minimal deep house, 122 bpm, subtle percussion, warm chords",
    "Pop remix": "polished pop remix, 105 bpm, bright synths, catchy hooks",
}

# --- Lazy model handling -----------------------------------------------------
# torch / audiocraft are imported only when a generation is actually run, so
# starting the UI (and showing the checkpoint picker) never blocks on model
# download/load, and `--help` works without the ML stack installed.

_generator = None
_generator_key: Optional[Tuple[str, str, str]] = None
_generator_lock = threading.Lock()
_config_path = DEFAULT_CONFIG


def _load_inference_module():
    """Load src/4_inference.py (not importable by name: starts with a digit)."""
    spec = importlib.util.spec_from_file_location("vocal_to_remix_inference", SRC_DIR / "4_inference.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load inference module from {SRC_DIR / '4_inference.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_device(selection: str) -> str:
    import torch  # lazy

    if selection in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if selection == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was selected but no CUDA GPU is available. "
                         "Choose Auto or CPU, or fix the GPU/driver setup.")
    return str(selection)


def list_checkpoint_choices() -> List[Tuple[str, str]]:
    """Dropdown choices: (label, value). Value is a project-relative path."""
    choices: List[Tuple[str, str]] = [
        ("Base pretrained model (facebook/musicgen-melody, untrained)", PRETRAINED_VALUE)
    ]
    if CHECKPOINT_DIR.is_dir():
        for ckpt in sorted(CHECKPOINT_DIR.glob("*.pt")):
            try:
                rel = str(ckpt.relative_to(PROJECT_ROOT))
            except ValueError:
                rel = str(ckpt)
            choices.append((ckpt.name, rel))
    return choices


def get_generator(checkpoint_value: str, device_selection: str):
    """Return a cached RemixGenerator, (re)loading only when the key changes."""
    global _generator, _generator_key

    device = _resolve_device(device_selection)
    if device_selection in (None, "auto"):
        device_label = "auto"
    else:
        device_label = device_selection
    key = (str(checkpoint_value), device_label, str(_config_path))

    with _generator_lock:
        if _generator is not None and _generator_key == key:
            return _generator

        if _generator is not None:  # free the old model before loading the new one
            del _generator
            _generator = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        checkpoint_path: Optional[str] = None
        if checkpoint_value and str(checkpoint_value) != PRETRAINED_VALUE:
            candidate = Path(str(checkpoint_value))
            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {candidate}. Train a model first "
                    "(python src/3_train.py) or pick the base pretrained model.")
            checkpoint_path = str(candidate)

        if not Path(_config_path).exists():
            raise FileNotFoundError(f"Config not found: {_config_path}")

        logger.info("Loading RemixGenerator (checkpoint=%s, device=%s, config=%s)",
                    checkpoint_path or "pretrained", device, _config_path)
        inference = _load_inference_module()
        _generator = inference.RemixGenerator(
            checkpoint_path=checkpoint_path or "pretrained",
            config_path=str(_config_path),
            device=device,
        )
        _generator_key = key
        return _generator


def audio_info_text(filepath: Optional[str]) -> str:
    """Human-readable info about the uploaded vocal (duration, chunks)."""
    if not filepath:
        return "No vocal uploaded yet."
    try:
        import soundfile as sf

        info = sf.info(str(filepath))
        duration = info.frames / float(info.samplerate) if info.samplerate else 0.0
        text = (f"Duration: {duration:.1f}s · Sample rate: {info.samplerate} Hz · "
                f"Channels: {info.channels} · Format: {info.format}")
        if duration > 30.0:
            n_chunks = int((duration - 30.0) // 25.0) + 1  # 30s chunks, 5s overlap
            text += (f"\nLonger than 30s: generation will run in ~{n_chunks} chunk(s) "
                     "with crossfade and take proportionally longer.")
        return text
    except Exception as exc:  # missing soundfile etc. - generation will surface the real error
        return f"Could not inspect audio ({exc}). It will be processed on Generate."


def _wav_to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    from pydub import AudioSegment

    audio = AudioSegment.from_wav(str(wav_path))
    audio.export(str(mp3_path), format="mp3", bitrate="320k")
    return mp3_path


def generate_remix(
    vocal_path: Optional[str],
    prompt: str,
    checkpoint_value: str,
    device_selection: str,
    output_format: str,
    temperature: float,
    top_k: float,
    top_p: float,
    cfg_coef: float,
    max_new_tokens: float,
    history: Optional[List],
    progress=gr.Progress(track_tqdm=True) if gr is not None else None,
):
    """Gradio handler. Returns (audio, wav_file, mp3_file, gallery, status, history_state)."""
    history = list(history or [])
    if not vocal_path:
        raise gr.Error("Please upload or record a vocal first.")
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a style prompt (or pick a preset).")

    progress(0.05, desc="Loading model (first run downloads pretrained weights)…")
    generator = get_generator(checkpoint_value, device_selection)

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    gen_kwargs = dict(
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        cfg_coef=float(cfg_coef),
        max_new_tokens=int(max_new_tokens),
    )

    progress(0.15, desc="Generating remix… (long vocals are chunked at 30s)")
    wav_path = run_dir / "remix.wav"
    generator.generate(
        vocal_path=str(vocal_path),
        prompt=prompt.strip(),
        output_path=str(wav_path),
        format="wav",
        **gen_kwargs,
    )

    mp3_path: Optional[Path] = None
    if output_format in ("mp3", "both"):
        progress(0.9, desc="Encoding MP3…")
        mp3_path = _wav_to_mp3(wav_path, run_dir / "remix.mp3")

    progress(1.0, desc="Done")
    primary_path = str(mp3_path) if output_format == "mp3" else str(wav_path)
    caption = f"{prompt.strip()} | {checkpoint_value}"
    history = [(primary_path, caption)] + history

    status = (
        f"Done → {run_dir}\n"
        f"Prompt: {prompt.strip()}\n"
        f"Checkpoint: {checkpoint_value}\n"
        f"Files: {wav_path.name}" + (f", {mp3_path.name}" if mp3_path else "")
    )
    logger.info(status.replace(chr(10), " | "))
    return (
        primary_path,
        str(wav_path) if output_format in ("wav", "both") else None,
        str(mp3_path) if mp3_path else None,
        history,
        status,
        history,
    )


def build_ui(initial_checkpoint: str = PRETRAINED_VALUE,
             initial_device: str = "auto"):
    if gr is None:
        raise RuntimeError("gradio is not installed. Run: pip install gradio")

    choices = list_checkpoint_choices()
    values = [v for _, v in choices]
    if str(initial_checkpoint) not in values:
        initial_checkpoint = PRETRAINED_VALUE

    def on_preset_change(preset, current_prompt):
        text = STYLE_PRESETS.get(str(preset), "")
        return text if text else current_prompt

    def on_refresh_checkpoints(current):
        refreshed = list_checkpoint_choices()
        vals = [v for _, v in refreshed]
        value = current if current in vals else PRETRAINED_VALUE
        hint = ("No fine-tuned checkpoints found in checkpoints/ yet - "
                "the base pretrained model is available for testing."
                if len(refreshed) == 1 else
                f"{len(refreshed) - 1} checkpoint(s) found in checkpoints/.")
        return gr.update(choices=refreshed, value=value), hint

    def on_clear():
        return None, None, None, [], "Cleared.", []

    with gr.Blocks(title="Vocal-to-Remix") as demo:
        gr.Markdown(
            "# 🎛️ Vocal-to-Remix\n"
            "Upload an **isolated vocal**, describe the remix style, and generate a full track. "
            "First generation loads (and if needed downloads) the MusicGen model, so it can take a while; "
            "vocals longer than 30s are processed in crossfaded chunks."
        )
        history_state = gr.State([])

        with gr.Row():
            with gr.Column(scale=2):
                vocal_input = gr.Audio(
                    sources=["upload", "microphone"], type="filepath",
                    label="Input vocal (.wav / .mp3 / .flac / .ogg)")
                audio_info = gr.Textbox(label="Audio info", interactive=False, lines=2)

                preset_input = gr.Dropdown(
                    choices=list(STYLE_PRESETS.keys()), value="Custom…",
                    label="Style preset (fills the prompt below)")
                prompt_input = gr.Textbox(
                    label="Style prompt",
                    value="energetic house remix, 128 bpm, driving bassline",
                    lines=3,
                    placeholder="e.g. energetic house remix, 128 bpm, driving bassline")

                with gr.Accordion("Model & generation settings", open=False):
                    checkpoint_input = gr.Dropdown(
                        choices=choices, value=initial_checkpoint,
                        label="Model checkpoint")
                    checkpoint_hint = gr.Markdown(
                        "No fine-tuned checkpoints found in checkpoints/ yet - "
                        "the base pretrained model is available for testing."
                        if len(choices) == 1 else
                        f"{len(choices) - 1} checkpoint(s) found in checkpoints/.")
                    refresh_btn = gr.Button("⟳ Refresh checkpoint list", size="sm")
                    device_input = gr.Dropdown(
                        choices=["auto", "cuda", "cpu"], value=initial_device,
                        label="Device")
                    format_input = gr.Radio(
                        choices=["wav", "mp3", "both"], value="wav",
                        label="Output format")
                    temperature_input = gr.Slider(0.5, 1.5, value=1.0, step=0.05,
                                                  label="Temperature (creativity)")
                    top_k_input = gr.Slider(50, 500, value=250, step=10,
                                            label="Top-k sampling")
                    top_p_input = gr.Slider(0.0, 1.0, value=0.0, step=0.05,
                                            label="Top-p sampling (0 = disabled)")
                    cfg_input = gr.Slider(1.0, 8.0, value=3.0, step=0.5,
                                          label="CFG coefficient (prompt adherence)")
                    tokens_input = gr.Slider(250, 3000, value=1500, step=50,
                                             label="Max new tokens (~50 tokens/sec; 1500 ≈ 30s)")

            with gr.Column(scale=2):
                with gr.Row():
                    generate_btn = gr.Button("🎵 Generate remix", variant="primary", scale=3)
                    clear_btn = gr.Button("Clear", scale=1)
                audio_output = gr.Audio(label="Generated remix", type="filepath")
                with gr.Row():
                    wav_download = gr.File(label="Download .wav", file_types=[".wav"])
                    mp3_download = gr.File(label="Download .mp3", file_types=[".mp3"])
                status_output = gr.Textbox(label="Status", interactive=False, lines=4)
                gallery_output = gr.Gallery(
                    label="This session's generations", columns=4, object_fit="contain")

        gr.Markdown(
            "**Tips:** be specific — genre + BPM + instrumentation "
            "(`aggressive dubstep, 140 bpm, half-time drums`). "
            "Higher CFG follows the prompt more strictly; higher temperature is more varied. "
            "Generations are saved under `outputs/` in the project folder. "
            "Train your own vocal-to-remix model with `python src/3_train.py` "
            "and it will appear in the checkpoint list after clicking Refresh."
        )

        vocal_input.change(audio_info_text, inputs=[vocal_input], outputs=[audio_info])
        preset_input.change(on_preset_change,
                            inputs=[preset_input, prompt_input], outputs=[prompt_input])
        refresh_btn.click(on_refresh_checkpoints,
                          inputs=[checkpoint_input],
                          outputs=[checkpoint_input, checkpoint_hint])

        generate_btn.click(
            generate_remix,
            inputs=[vocal_input, prompt_input, checkpoint_input, device_input,
                    format_input, temperature_input, top_k_input, top_p_input,
                    cfg_input, tokens_input, history_state],
            outputs=[audio_output, wav_download, mp3_download, gallery_output, status_output, history_state],
        )
        clear_btn.click(on_clear,
                        outputs=[audio_output, wav_download, mp3_download, gallery_output, status_output, history_state])

    return demo


def main():
    global _config_path

    parser = argparse.ArgumentParser(description="Vocal-to-Remix Gradio GUI")
    parser.add_argument("--server-name", type=str, default="127.0.0.1",
                        help="Server address (use 0.0.0.0 to expose on the network)")
    parser.add_argument("--server-port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link (requires internet)")
    parser.add_argument("--checkpoint", type=str, default=PRETRAINED_VALUE,
                        help="Initial checkpoint: __pretrained__ or a path under checkpoints/")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml",
                        help="Training/inference config YAML path")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                        help="Initial device selection")
    args = parser.parse_args()

    config_candidate = Path(args.config)
    if not config_candidate.is_absolute() and not config_candidate.exists():
        config_candidate = PROJECT_ROOT / args.config
    _config_path = config_candidate

    if gr is None:
        parser.error("gradio is not installed. Run: pip install gradio (or pip install -r requirements.txt)")

    checkpoint_dir_hint = CHECKPOINT_DIR if CHECKPOINT_DIR.is_dir() else None
    logger.info("Checkpoints dir: %s", checkpoint_dir_hint or f"{CHECKPOINT_DIR} (not created yet)")
    logger.info("Outputs will be saved under %s", OUTPUT_ROOT)

    demo = build_ui(initial_checkpoint=args.checkpoint, initial_device=args.device)
    demo.queue()
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)


if __name__ == "__main__":
    main()
