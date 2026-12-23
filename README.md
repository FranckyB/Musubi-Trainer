# Musubi Trainer

Musubi Trainer is a browser app for preparing datasets and training LoRAs. It queues jobs and runs them with [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner) or [sd-scripts](https://github.com/kohya-ss/sd-scripts).

Datasets hold the pictures, clips, and captions. Jobs hold the training settings, cache, and output.

Need the full walkthrough? See the [manual](docs/MANUAL.md).

## Models

SDXL / Pony / Illustrious, FLUX.2 / Klein, Krea 2, MiniMax H3, LTX 2.3, Wan, Z-Image, Qwen-Image, and MOSS-Image.

## Setup

Windows needs Python 3.11. Linux needs Python 3.12. Audio and video tools need `ffmpeg` and `ffprobe` on `PATH`.

Windows:

```bat
Setup.bat
Launch.bat
```

Linux:

```bash
bash Setup.sh
bash Launch.sh
```

The app opens at `http://127.0.0.1:8780/`. On Windows, Setup asks which CUDA profile to use. On Linux, `bash Setup.sh --help` lists the options.

## First run

1. Open **Settings → General**. Browse to existing trainer folders, or choose **Auto-Download**.
2. Open **Settings → Models**. Point at your files, scan a ComfyUI models folder, or auto-download. A family shows **Ready** when a model has every required file.
3. Save.

**Create Job** lists only ready models.

## How it works

1. **Create dataset**, then **Add files**.
2. Open the dataset. Caption pictures with **Captions**, or transcribe clips with **Transcribe all**. Captions save as you type.
3. Use the other tools when you need them. On pictures, select items first or leave the selection empty to run a tool on the whole dataset. **Auto-split** and **Fix audio** ask you to pick clips in the dialog.
4. **Create Job**, choose a model and preset, add datasets, and save. Save the settings as a preset if you want to reuse them.
5. Press **Start**. Enabled jobs train in order. A failed job does not stop the queue.

Double-click a dataset to open it. Right-click a card or a job for more actions. The [manual](docs/MANUAL.md) covers each tool, the queue, and MiniMax H3.

## Highlights

- Image, audio, and video datasets
- Captions, masks, crop, resize, duplicates, transcription, and auto-split
- Job queue with per-job settings, presets, pause, and resume
- Masked training on supported models
- EMA merge of checkpoints, and **Send to Comfy**
- Archive and restore for datasets and jobs

## MiniMax H3

Set all four MiniMax files in Settings. Training uses the first 5.17 seconds of each clip. Audio clips must be at least that long; Auto-split's MiniMax option cuts clips to that window. MiniMax needs a lot of VRAM; if a job runs out of memory, swap more transformer blocks, lower rank, or lower resolution.

## Folders

- `Datasets/` — source media and captions
- `Jobs/` — one folder per job: settings, cache, output, progress
- `Trainers/` — Musubi and sd-scripts, if Auto-Download installed them
- `src/settings.json` — app settings

## Queue

Statuses are `queued`, `running`, `paused`, `resume`, `done`, `failed`, and `broken`. Editing a job checks its output again; raising the target steps can turn `done` into `resume`. **Start** becomes a cancel button while the queue is running.

## Desktop app

The browser is the main interface. The older desktop app is still there: `bash Launch-Desktop_deprecated.sh` on Linux, or `venv\Scripts\python.exe -m src.app` on Windows.
