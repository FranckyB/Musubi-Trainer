# Musubi Trainer manual

This is the detailed guide. For setup and the short workflow, start with the [README](../README.md).

Musubi Trainer prepares datasets and trains LoRAs in the browser. Datasets hold pictures, clips, and captions. Jobs hold the training settings, cache, and output. The queue runs jobs with Musubi Tuner or sd-scripts.

## Setup

Windows needs Python 3.11. Linux needs Python 3.12. Audio and video tools need `ffmpeg` and `ffprobe` on `PATH`. GPU training needs an NVIDIA driver that matches the PyTorch CUDA profile you pick.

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

The app opens at `http://127.0.0.1:8780/`. On Windows, Setup asks which CUDA profile to use. On Linux, `bash Setup.sh --help` lists `--cuda` and `--sage-wheel`.

Setup creates one shared `venv` for the app and the trainers. If SageAttention cannot install automatically, download a matching wheel and rerun Setup with `--sage-wheel`.

To start the server without opening a browser:

```bash
venv/bin/python -m src.web --open
```

On Windows, use `venv\Scripts\python.exe`. `--port` and `--help` are available.

## First run

1. Open **Settings → General**. Browse to existing Musubi and sd-scripts folders and Save, or choose **Auto-Download** to clone them into `Trainers/`.
2. Open **Settings → Models**. Point at the files you need, scan a ComfyUI models folder, or auto-download. A family shows **Ready** when at least one of its models has every required file.
3. Save.

**Create Job** lists only ready models. A missing path is marked in red. Browse opens the nearest existing folder when a saved path is gone.

Musubi trains FLUX.2, Krea 2, LTX, MiniMax H3, Qwen-Image, Wan, and Z-Image. sd-scripts trains SDXL, Pony, Illustrious, and MOSS-Image. EMA merge uses the Musubi checkout even for SDXL and MOSS-Image jobs, so keep Musubi configured.

Set the ComfyUI models path if you want Scan and **Send to Comfy**. An optional Hugging Face token is used for gated downloads.

## Datasets

**Create dataset** asks only for a name. Add pictures, audio, or video with **Add files**. The dataset type follows the files you add. Folders dropped into `Datasets/` appear after a refresh.

A click selects a dataset. **Edit** or a double-click opens it. Right-click a card to open, archive, or delete it. **Archive datasets** and **Restore datasets** keep a set out of the library without deleting it. **Delete datasets** removes the folder after confirmation, including media, captions, and masks.

Inside a dataset:

- Click a card to select it. Ctrl-click (Cmd-click on macOS) toggles. Shift-click selects a range. Drag to extend the selection.
- With nothing selected, picture tools run on the whole dataset. **Auto-split** and **Fix audio** still ask you to pick clips in the dialog.
- Click a picture to open a full-size view. Click the picture or the dimmed backdrop to close it.
- Captions save as you type.
- **Datasets** or the browser Back button returns to the library.

On an image dataset the toolbar is **Add files**, **Captions**, **Masks**, **Edit text**, **Duplicates**, **Crop images**, and **Image Resize**. The mask icon beside **Masks** shows or hides masks.

On an audio dataset the toolbar is **Transcribe all**, **Auto-split**, **Fix audio**, and **Edit text**. A video dataset has those same tools, plus **Extract audio**. Masks, crop, resize, and duplicates stay on image datasets.

## Image tools

### Captions

**Captions** writes training captions. Choose a model and a task, then caption the selection or the whole set. **Trigger word only** writes the trigger at the start of each caption. **Re-caption** on a picture opens the same sheet for that picture.

Models:

- Florence-2 PromptGen
- JoyCaption Beta One
- Qwen3-VL 4B, Qwen3-VL 8B, or Qwen3.5 9B, when that text encoder is set in Settings

Nothing downloads until you choose a model and start. The model stays loaded until you unload it, switch models, or a training job starts.

Batch captioning can overwrite existing captions, or add the new caption as another line. A caption file with several lines is picked at random when that picture trains.

### Edit text

**Edit text** finds and replaces caption words, or adds text to the start or end. Preview first. Nothing is written until you apply it. Added text goes after the trigger word when a caption starts with it. A caption that already has the words is left as it is.

### Masks

**Masks** makes a grayscale mask for each picture. Choose what the mask should show, such as the person, the face and hair, or the background. **Background weight** is how much of the rest of the picture still counts.

White trains fully, black contributes no loss, and gray gives partial weight. **Show masks** overlays them on the grid.

**Edit masks** opens Brush, Eraser, and Blur. Hold Ctrl to erase, or Shift to blur. `[` and `]` change brush size. Ctrl+Z undoes. `1`, `2`, and `3` switch overlay, mask, and picture. Left and Right move to the previous or next picture and save as they go. **Expand & feather mask** grows and softens the whole mask. **Save mask** writes a grayscale PNG at the picture's full size.

Right-click a picture to crop it, resize it, or create, edit, or clear its mask.

### Crop images

**Crop images** opens the full-resolution original. Drag a corner or edge to resize the frame, or drag inside to move it. 3:4, 1:1, and 4:3 keep that ratio. **Apply crop** replaces the training image with a PNG and keeps the original.

**Auto-frame faces** suggests frames for the current picture, the selection, or every picture in the editor. Review with Previous and Next, then **Apply crop** or **Apply pending frames**. Pictures with no usable face stay as they are. **Keep original as a training image** adds a separate close-up with its caption and mask.

**Restore original** puts the full picture and its original mask back.

### Image Resize

**Image Resize** shrinks larger pictures toward a megapixel target, 2 MP by default. Aspect ratio is kept. Pictures are never enlarged. **Restore pre-resize** puts the earlier file back. Crop first if you need both: resize uses the cropped picture.

### Duplicates

**Duplicates** groups near-copies. The keep picture stays. Copies start selected so you can move them out of training.

## Audio and video tools

**Transcribe all** writes captions with Whisper. Choose a language. Batch transcription can overwrite existing captions. A clip's **Transcribe** button does the same for that clip.

**Fix audio** and **Auto-split** open with a clip list. Select the clips to process; the run button stays off until at least one is selected.

**Fix audio** checks for music and noise, cleans only when needed, then normalizes loudness. Originals are kept for **Revert**. Captions stay as they are. After a batch run, play each clip and revert any you do not want.

**Auto-split** cuts speech at pauses. Sources and short pieces move to `processed/` inside the dataset. Nothing is deleted. **MiniMax compatible (5.2 seconds)** keeps complete words, prefers sentence and pause boundaries, and pads each piece with silence to 5.2 seconds.

A click on a waveform plays that clip. A second click stops it. Double-click opens the clip editor, where you can trim, fix, or revert. **OK** saves. **Cancel** discards the working copy.

**Extract audio** writes WAV files into the dataset and moves the source videos and their captions to `processed/`. Auto-split then works on those WAV files.

If Whisper's CUDA libraries cannot load, transcription and Auto-split retry on the CPU and the terminal logs a warning.

## Jobs

Select datasets first if you want them filled in, then **Create Job**. Choose a model, LoRA or LoKr, dim, alpha, and a name. **(Default)** loads the recommended starting settings. Saved presets keep their own values. **Save preset** stores the current form for that family.

**Create 1 job per dataset** makes a separate job for each selected dataset. Otherwise one job can use several datasets, each with its own repeats.

Hover an underlined setting name for a short explanation. The footer estimates epochs from the datasets, steps, repeats, and batch size.

Masked training is available for SDXL, Pony, Illustrious, MOSS-Image, and Krea 2. **Use mask** needs a mask for every picture in the job. Krea 2 also has **Normalize mask loss**, on by default for new jobs, so a small subject keeps the same training strength as a large one. Other families train on the whole picture.

A job can be opened and saved as a preset even if a dataset is missing. Restore or replace that dataset before training.

## Queue

Press **Start**. Enabled jobs run in order. Each job checks the dataset, caches latents, caches the text encoder, then trains. A finished step is logged as skipped. If one job fails, the queue continues.

While a run is going, **Start** becomes a cancel button and asks before stopping. The status panel shows step, loss, speed, time left, and a loss chart. **Show logs** expands the combined app and tool output.

Statuses:

- `queued` — waiting to run
- `running` — training now
- `paused` — held, skipped until enabled
- `resume` — stopped with progress saved, or target steps were raised
- `done` — reached its target steps
- `failed` — the last run stopped with an error
- `broken` — output names do not match the job; **Fix LoRA Names** appears on the job menu

Drag a job to reorder it. The checkbox enables or disables it. Right-click a job to edit, duplicate, recache, reset, archive, or delete it. **Reset Job** clears output, caches, logs, and progress, and keeps the settings. Stop a running job before editing or resetting it.

**Duplicate Job** copies settings and dataset references into a new queued job, without output or progress.

## After training

**EMA Merge Selected** blends checkpoints from the same run into one LoRA. Select one job to pick which numbered checkpoints to include; at least two are required. Select several jobs to merge each one. Choose a mode and a preset, then **Merge**. Finished LoRAs and earlier merges are left out of the automatic pick.

**Send to Comfy** copies or moves a job's `.safetensors` files to `loras/training/<job name>/` under the ComfyUI models folder. Existing files there are skipped. EMA can write the merge straight to that folder.

## MiniMax H3

Set every MiniMax file in Settings: the DiT, video VAE, audio VAE, and Qwen3-VL 32B text encoder.

Video datasets train as video. Image datasets use MiniMax's image path. Audio datasets are turned into black-frame videos so MiniMax can read them. That trains video and audio together.

Training uses the first 124 frames of each clip, about 5.17 seconds. Audio clips must be at least that long. Auto-split's MiniMax option cuts clips to that window. Batch size is fixed at 1.

New jobs start with guidance loss on, 48 transformer blocks swapped, 50 text-encoder blocks swapped during caching, and rank 16. If a job runs out of memory:

- Raise transformer blocks to swap toward 48.
- Set swap ring buffers to 1 and turn on CPU offload for checkpointing.
- Lower rank or resolution.
- Recache if the source clips changed.

## Starting settings

**(Default)** and the built-in presets are starting points. Compare checkpoints; the right number of steps depends on the dataset.

| Family | Learning rate (AdamW8bit) | Notes |
|---|---|---|
| SDXL / Pony / Illustrious | `1e-4` | SDXL diffusion trainer |
| FLUX.2 / Klein | `1e-4` | `flux2_shift` |
| Krea 2 | `1e-4` | `krea2_shift` |
| MOSS-Image | `1e-4` | `sigma`, `logit_normal` |
| Wan | `2e-4` | `shift`, shift `3` |
| Z-Image | `1e-4` | `shift`, shift `2` |
| Qwen-Image | `5e-5` | `qwen_shift` |
| MiniMax H3 | `1e-4` | uniform sampling, shift `1` |
| LTX 2.3 | from the LTX presets | check the installed trainer |

Prodigy uses learning rate `1`. New built-in profiles start at dim 8 / alpha 8, except MiniMax at 16 / 16. Raise capacity for complex concepts or styles. Gradient checkpointing is on for new jobs. Compile and SDXL FP8 are opt-in.

## Folders

- `Datasets/<name>/` — source media, captions, and masks
- `Jobs/<name>/` — settings, cache, output, and `progress.json`
- `Jobs/_order.json` — queue order
- `Archives/Datasets/` — archived datasets
- `Archives/Jobs/` — archived jobs
- `Trainers/` — Musubi and sd-scripts, if Auto-Download installed them
- `src/settings.json` — app settings

Captions live next to the media as `.txt` files. Masks are grayscale PNGs in `masks/`. Originals kept by crop, resize, or audio cleanup stay with the dataset so those tools can restore them.

## Logs

The terminal that launched the app shows notifications, queue and tool progress, and errors. Routine polling is not logged. After a page refresh, a running dataset tool reconnects.

## Desktop app

The browser is the main interface. The older desktop app is still there: `bash Launch-Desktop_deprecated.sh` on Linux, or `venv\Scripts\python.exe -m src.app` on Windows. It needs Tk and does not include every newer web feature.
