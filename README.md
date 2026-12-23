# Musubi-Trainer

Musubi-Trainer is a browser-based launcher for dataset management and queued LoRA jobs using Musubi-Tuner / sd-scripts.
Those trainer checkouts are not vendored in this repository; link existing folders in Settings or explicitly choose Auto-Download to install them into `Trainers/`.

The app is now job-first:

- Datasets are source assets only
- Jobs are the trainable queue items
- Each job has its own settings, cache, output, and progress metadata

## Current Support

- Model families: SDXL / Pony / Illustrious, FLUX.2 / Klein, Krea2, MiniMax H3, LTX, Wan, Z-Image, Qwen, MOSS-Image
- Tested in this launcher: Klein and LTX
- Setup scripts are provided for Windows and Linux.

## Current Stage Note

- Multi-family support is now available.
- Ongoing validation and quality-of-life updates continue across families.
- Datasets can contain images, audio, or video. Prepare the media and captions needed for the chosen trainer.

## Highlights

- Dataset card UI with thumbnails
- Built-in dataset caption editor with live autosave
- Queue-based job system with per-job settings
- Preset system for saving and reusing job configurations
- Per-family preferred preset support for faster Create Job setup
- Job statuses: `queued`, `running`, `paused`, `resume`, `done`, `failed`, `broken`
- Resume-aware step tracking using explicit `progress.json` metadata
- Edit jobs in place and re-evaluate status from current outputs + new target steps
- Jobs with missing datasets can still be opened and saved as presets; replace or restore missing datasets before saving the job.
- Jobs retain a local thumbnail when their source dataset is archived or removed, including when the job itself is archived and restored.
  Older jobs can recover a thumbnail from an available or archived dataset; a dataset removed before a thumbnail was saved cannot be previewed.
- Rename a job while editing; its job folder and matching checkpoint names move with it, and its queue position is preserved.
- Queue continues after failures and shows end-of-run summary
- In-progress Start button with click-to-cancel confirmation
- EMA merge for selected jobs from the queue toolbar
- With one job selected, Post-Hoc EMA lists numbered checkpoints for individual selection (all
  selected initially); finished LoRAs and earlier merges are excluded. At least two are required.
  Click a row to toggle it, or hold the mouse button and drag across rows to select or deselect
  several at once. Focused rows also toggle with Space or Enter; no checkbox targeting is needed.
  The dialog grows with the list up to the viewport height. Multiple selected jobs retain batch merging.
- Web EMA uses the configured Musubi checkout and trainer Python, just like desktop, including for
  MOSS/SDXL jobs. Install/configure Musubi under Settings → General even when training with sd-scripts.
- Settings persistence in `src/settings.json`

## How It Works

Browser disconnects during responses (for example, refreshing while GPU metrics are polling)
are logged at debug level without retrying a response on the closed connection.
Web notifications and activity messages also appear in the terminal that launched the app.
Queue/tool progress, browser script errors, and HTTP errors are logged there too; unexpected
server errors include their traceback. Routine polling requests are not logged.

1. Create or import datasets under `Datasets`.
2. Edit captions from dataset cards:
   Audio and video previews use 16:9 frames inside the dataset editor; library thumbnails keep their original layout.
   Audio and video clips share one case-insensitive alphabetical list, rather than being grouped by format.
   Audio/video library cards preview the first dataset item with a video frame or an audio waveform.
   Video thumbnails use cached still frames rather than loading every video. Click a video thumbnail
   in the editor to open a fitted full-size viewer with playback controls; click outside to close.
   Audio/video toolbars offer Transcribe all (language and caption overwrite), Fix audio, and Auto-split.
   Click an image or a card's name/border to select it. Ctrl+click (Cmd+click on macOS)
   toggles individual items; Shift+click selects a range, and Ctrl+Shift adds a range.
   Drag across cards to extend selection. Select all/none and the selected count are in the toolbar;
   no selection means tools operate on all items. Captioning, masks (including mask-editor navigation),
   crop, resize, text edits, duplicate checks and audio tools respect the selection.
   An individual item's context-menu tool targets only that item.
   Double-click an image to preview it; video previews, audio playback, captions, masks and Edit
   remain available while selecting. Crop images precedes Image Resize in the toolbar.
   Selected cards use blue fill/frame, with Delete selected below the grid.
   Delete selected asks once before removing the chosen files, captions, masks and saved originals;
   unselected items are kept. Failed deletions are reported by filename and remain selected for retry.
   Transcription and Auto-split retry on CPU if Whisper's CUDA libraries cannot load;
   the terminal logs a warning, and processing is slower.
   Fix audio checks for music/noise, separates music when detected, denoises as needed, then normalizes
   out-of-range loudness toward -18 LUFS with a -1.5 dB true-peak target;
   originals remain backed up and captions are unchanged. The clip editor uses the same cleanup on its
   working copy. Individual clips use Fix audio inside Edit, not a separate clip-menu command;
   successful cleanup refreshes the waveform and playback in the same window for review.
   Edits are saved with OK or discarded with Cancel. Failures keep the window open.
   The toolbar Fix audio dialog selects clips for batch cleanup, shows progress,
   and stays open afterward with playback and Revert for each processed clip.
   Closing or replacing the clip editor stops playback and its playhead updates.
   Revert is disabled when the current clip matches the saved original, even if its backup exists.
   Captions, Masks, Transcribe, Auto-split, Extract audio, and the clip editor use the same
   separated status footer. The bottom activity bar and shared logs remain available too.
   While dataset tools are processing, outside-click and Escape cannot dismiss their dialogs;
   use Stop to request cancellation and close. Failed cancellation keeps the dialog open.
   The browser/mouse Back button returns from a dataset to the home page, and Forward reopens it.
   Navigation is blocked while a processing dialog is active until you stop the tool.
   Short clips are padded for separator inference and trimmed back to their original duration.
   The clip editor cannot be dismissed while processing; closing it stops playback.
   Auto-split starts with clip selection, supports optional cleanup, and moves successful sources to
   `processed/` and short pieces to the same folder, with captions, outside training.
   The MiniMax compatible toggle cuts at complete-word boundaries, preferring sentence endings
   and pauses longer than one second. Long phrases split between words. Speech stays within the
   124-frame training window; each source excerpt is cut using Whisper's timestamps before
   padding its ending with silence to exactly 5.2 seconds. Source excerpts do not overlap,
   and no-speech clips are skipped. Zero-duration Whisper words stay with neighboring timed
   speech, with a terminal warning, rather than being dropped or shifting later timestamps.
   Invalid timings or words too long to fit are reported rather
   than silently cut. Normal split length, pause and short-piece settings are ignored.
   Clips with no usable output or cancelled/failed processing stay in place. Extract audio writes WAV
   files in the dataset and moves source videos and their captions directly into `processed/`.
   - Double-click a dataset card to open the caption editor.
   - Right-click a dataset card and choose `Edit Dataset`.
3. Caption text is auto-saved to matching `.txt` files (created automatically when missing).
   **Re-caption** opens settings for one image and starts only when you choose Caption; it replaces
   the existing caption unless **Add as another line** is selected. Batch captioning retains its
   overwrite option.
   Edit text previews show the revised caption once, with inserted or replaced words in bold white.
   Duplicates uses compact grouped thumbnails: Keep images cannot be selected, while copies start
   selected for moving outside training. Click or drag to adjust copies; Select all/none is below the list.
   Right-click an image to create, edit, or clear its mask. The Masks tool can generate masks for the
   dataset or clear all masks after confirmation. Single-image generation replaces its existing mask.
   **Edit masks** opens a workspace with Brush, Eraser and Blur tools, plus size, softness, strength, zoom, overlay,
   mask-only view, and undo. Hold Ctrl while drawing to erase, or Shift to blur the mask;
   Shift takes precedence if both are held. The toolbar highlights the temporary tool and returns
   to your selection when the keys are released. Use `[` and `]` to adjust brush size; the outline
   under the pointer previews its size when not drawing. Use Ctrl+Z to undo and `1`, `2`, `3`
   to switch between overlay, mask and picture views. Click the brush or eraser color square,
   then click the picture to sample that color from the underlying mask, even in overlay or picture
   view. The corresponding tool is selected after sampling; press Esc to cancel. Brush color can also be set
   directly from 0 (black) to 255 (white). The eraser has an independent color from 0% (black)
   to 100% (white), including when held temporarily with Ctrl; for example, 10% paints a
   background weight of approximately 10%. Strength controls how strongly either color is applied.
   **Expand & feather mask** grows and feathers the entire mask without reducing existing weights;
   its radius is in original-image pixels. Undo reverses the effect. Regenerate creates a new working mask for the current picture using the
   current Masks settings; it can be undone and does not replace the saved mask until Save.
   Pictures without masks start white; navigating saves edits. Save closes the editor when it was
   opened for a single picture (or the dataset contains only one picture), while
   closing with unsaved edits asks before discarding them. Edited masks are grayscale PNGs at
   the upright picture's full resolution; white trains fully, black contributes no loss, and gray
   gives partial weight. Stop mask generation before saving edits.
   Krea2 requires masks to match source-image dimensions exactly. A size mismatch does not mean
   your edits are lost: back up and align the existing mask to its source rather than regenerating it.
   Generated masks appear automatically: only the selected image for single-image generation,
   or all available masks during batch generation.
   The mask visibility toggle sits beside Masks and matches the toolbar button height.
   Right-click a dataset on the library page to open its folder, archive it, or delete it.
   **Image Resize** is resize-only and defaults to **2 MP**.
   Larger images shrink toward the selected megapixel area,
   preserving their aspect ratio to pixel precision without rounding to training buckets or upscaling.
   Pre-resize versions are preserved in `originals/`.
   Existing PNGs belonging to another source are never replaced.
   **Crop images** (or right-click an image and choose **Crop image**) opens a manual crop
   workspace with three quick-access 3:4, 1:1, and 4:3 ratio buttons. Drag a corner or edge
   to resize the frame while keeping its ratio; drag inside to move it, or use Up/Down
   and Alt+Left/Right (Shift moves 10 pixels). In both Crop and Edit masks, Left/Right
   navigates to the previous/next image, saving changes just like the navigation buttons.
   Arrow keys retain their normal behavior while adjusting input fields and sliders.
   Previous/Next applies changed crops before navigating;
   **Apply crop** refreshes dataset images and thumbnails immediately and closes the editor
   when no face previews remain; **Apply pending frames** closes it after the batch succeeds.
   The editor continues to show the original for further adjustments. Crops replace the training image with
   a PNG while preserving the original bytes and mask under `originals/manual-crops/`.
   Reopening a cropped image displays the full original for re-cropping. **Restore original**
   restores the full image and its original mask, replacing any subsequent mask edits.
   Captions are retained. Stop running dataset tools before cropping or restoring.
   Crop and resize have separate history: **crop -> resize** resizes the full-resolution
   cropped image, not the uncropped original. Repeated resizing starts from that same
   pre-resize image, avoiding cumulative downscaling. **Restore pre-resize** in Image Resize
   restores that image and mask while keeping the crop; the dataset-wide button restores
   all tracked resized images without a confirmation prompt. **Restore original** in Crop editor removes both stages immediately,
   without a confirmation prompt. Removing an added close-up still asks for confirmation.
   Manual cropping after a resize always opens the original, not downscaled pixels.
   Applying a new crop clears the old resize stage; resize again afterward.
   Automatic face/detail cropping requires restoring the pre-resize version first.
   Images without tracked history use their current file as the source; same-named older
   archives are never assumed to be their original or overwritten.
   New crop frames default to the closest preset ratio (square images use 1:1);
   reopening an existing crop keeps its saved ratio.
   **Reset frame** selects the original image's closest preset and restores the largest
   centered frame. It changes only the preview until **Apply crop** is clicked.
   **Auto-frame faces** is part of Crop images, with current-image, selected-image, and
   all-image scopes. Select images in the dataset grid before opening the tool to use
   selected-image scope. Face detection uses the preserved original, even after resizing.
   Zoom, padding, minimum face width, face selection, and preset ratio control the suggestions.
   Previous/Next reviews face previews without applying them, retaining your adjustments;
   **Apply crop** applies the current frame, or **Apply pending frames** applies the batch
   after confirmation. No usable face means no change. Stop retains completed suggestions.
   **Keep original as a training image** adds a separate `__face_<ratio>.png` close-up
   with a copied caption and cropped mask, leaving the existing training image untouched.
   Added close-ups have independent reversible crop/resize history; **Remove close-up**
   deletes the added image and its associated caption, mask, and backups without changing
   the source image. Editing an added close-up updates it in place rather than adding
   nested copies. Without this option, face frames use the usual replacement-crop history.
   The Caption, Masks, and Image Resize dialogs show only the current item/status, not a growing
   activity log. Processing dialogs close after successful completion, but remain open after
   errors or cancellation. Stop cancels an active job without closing the dialog; when idle,
   Stop closes it. Face-frame suggestions stay open for review before applying.
   A shared bottom status panel shows full training status on the front page and compact
   activity in datasets, even after dialogs close. Show logs expands the combined application and
   dataset-tool output; drag its resize handle (or use Up/Down keys) to adjust its height.
   Running tools are reconnected after a page refresh.
4. Create one or more jobs from datasets.
5. Configure job-specific training options (steps, optimizer, learning rate, dim/alpha, flags), then save as a preset if desired.
6. Reorder queue, pause/enable jobs, then press START QUEUE.
7. App runs prep/cache/train per runnable job.
8. Resume data and recorded progress determine whether a job is `resume` or `done`.

## Queue Behavior

- `done` jobs are locked from re-enable by checkbox toggle.
- Editing a job re-scans it to determine the correct status.
- If target steps are increased later, a previously completed job can become `resume`.
- `Fix LoRA Names` appears only for `broken` jobs.
- Extra merged files no longer force `broken` when expected job artifacts are present.
- Right-click a job to edit or duplicate it, clear its caches, or reset it for a fresh run.
- Reset removes that job's output, caches, logs, and progress; it keeps its settings. Maintenance actions cannot modify a running job and refuse nonstandard output locations.

## Web training starting points

Qwen3-VL captioning reuses local training text-encoder files when available. Quantized ConvRot
weights are expanded to BF16 (they do not stay INT8 during inference); conversion runs on CUDA
when available, otherwise CPU. An 8B captioner therefore needs substantially more VRAM than its
INT8 file size. The first caption includes model loading; subsequent captions reuse the model.
The backend logs load/preprocessing/generation times and device placement, including warnings
when a downloaded checkpoint is automatically placed partly on CPU/disk. CPU image preprocessing
is normal and does not imply the language model runs on CPU.

Florence-2 large uses the official Transformers-converted `florence-community/Florence-2-large`
checkpoint. The first use downloads it to `Models/Florence-2-large-native` (or the Hugging Face
cache if selected). The older `Models/Florence-2-large` files are left untouched.

Settings → Models shows **Ready** beside a family, even when collapsed, if at least one of its
models has every required component configured and found on disk. Hover over Ready to see which
models qualify. Create Job lists only those fully ready models, not models with just shared VAEs
or text encoders. Editing an existing job retains its current model even if files are unavailable.
Component labels use a compact type-and-name format, such as **Text Encoder - UMT5-XXL**.
Manually entered or browsed paths are checked immediately without saving: any existing filename
is accepted for the selected component; auto-download naming conventions are not required.
A red **!** and red field border identify nonempty paths whose files cannot be found; hover over
the indicator for details. The warning clears when a corrected path validates.
Browse opens the nearest existing parent folder when a saved path is missing, with a notice
explaining the fallback, so an invalid filename or moved folder does not block choosing a replacement.
Z-Image requires its DiT, VAE, and Qwen3 text encoder. Auto-download provides all three.
Because other models also use the filename `ae.safetensors`, scan only finds the Z-Image VAE
in its own Models folder or the registered Hugging Face cache; browse to select other copies.

Built-in profiles are starting points, not universally optimal settings. Existing jobs and user-saved
presets are not migrated. New built-in profiles use the requested **dim 8 / alpha 8** baseline;
increase capacity for complex concepts or styles (Krea 2's authors recommend 32/32).
Create Job starts with **(Default)** as the first preset choice, using the model's recommended
built-in starting profile (including dim/alpha 8/8), regardless of preferred or saved presets.
Saved presets remain available by name; selecting one restores all its saved values.
Selecting or reloading (Default) restores the recommended profile even when a saved preset has the
same name as a built-in profile. Editing a job preserves its settings until a preset is applied.

| Model family | Learning rate (AdamW8bit) | Timestep sampling | Loss weighting / shift |
|---|---|---|---|
| SDXL / Pony / Illustrious | `1e-4` | SDXL diffusion trainer | Not flow matching |
| FLUX.2 dev / Klein variants | `1e-4` | `flux2_shift` | `none`, resolution-dependent |
| Krea 2 | `1e-4` | `krea2_shift` | `none`, resolution-dependent |
| MOSS-Image | `1e-4` | `sigma` | `logit_normal`, shift `1`; launcher supplies logit mean `-1.09`, std `0.95` |
| Wan variants | `2e-4` | `shift` | `none`, shift `3` as an experimental starting point |
| Z-Image | `1e-4` | `shift` | `none`, shift `2` |
| Qwen-Image / Edit / Layered | `5e-5` | `qwen_shift` | `none`, resolution-dependent |
| MiniMax H3 | `1e-4` | `uniform` (required) | `none`, shift `1` (required) |
| LTX 2.3 | Existing profiles retained | Not verified against this checkout | See note below |

These settings follow the installed trainer guides:
[sd-scripts SDXL](Trainers/sd-scripts/docs/sdxl_train_network.md),
[MOSS-Image](Trainers/sd-scripts/docs/moss_image_train_network.md),
[Musubi FLUX.2](Trainers/musubi-main/docs/flux_2.md),
[Krea 2](Trainers/musubi-main/docs/krea2.md),
[Wan](Trainers/musubi-main/docs/wan.md),
[Z-Image](Trainers/musubi-main/docs/zimage.md),
[Qwen-Image](Trainers/musubi-main/docs/qwen_image.md), and
[MiniMax H3](Trainers/musubi-main/docs/minimax_h3.md). The guides exist after installing the trainers.

- Compile is opt-in; SDXL FP8 is also opt-in. Existing memory-saving FP8 profiles for Wan, Qwen,
  and LTX remain available; precision, block swap, and resolution depend on GPU/RAM capacity.
- Gradient checkpointing is enabled for new jobs. Steps, repeats, and resolution remain editable
  profile examples, not model quality guarantees. Wan 2.2 expert selection and training timestep
  ranges require additional care; the Wan 2.1 example is not an expert-specific recommendation.
- Prodigy profiles use learning rate `1`, not the AdamW8bit rates above.
- **Krea2 — Fast Likeness ConvRot** is a 32 GB-oriented starting point for a RAW ConvRot DiT:
  768px, rank/alpha 32, AdamW8bit at `1e-4`, 4,000 steps, and checkpoints every 500 steps.
  Compare checkpoints: the appropriate number of steps depends on dataset size and repeats.
  Select both datasets in one job,
  leave the main dataset at 1 repeat, and set the smaller dataset to 4 repeats individually.
  Their effective contributions are approximately image count × repeats (so 4 repeats
  balances a dataset with one quarter as many images), not four unique images.
  ConvRot is detected from the DiT filename; FP8 must remain off. Use the bf16 Qwen3-VL-4B
  text encoder for caching and sampling: the inspected Musubi Krea2 loader does not support
  ConvRot text encoders, although the application's Qwen3-VL captioner can dequantize them.
  Automatic Krea2 discovery excludes their usual filenames, and manually
  selected filenames containing `convrot` produce an explicit error before caching.
  The preset disables gradient checkpointing, activation CPU offload, and block swapping for
  speed; this combination has not been validated on every 32 GB GPU. If you run out of VRAM,
  enable gradient checkpointing first, then reduce resolution or add block swapping. Compile
  is off to avoid startup overhead; benchmark it on your GPU for longer runs.
- **Experimental Krea2 masked loss** is available through **Use mask** in the browser's
  Create/Edit Job Training section. New Krea2 jobs default to Use mask and Normalize mask
  loss enabled; existing jobs retain their saved choices. Both options can be turned off
  for comparisons. Generate masks for every image in both datasets before saving a masked
  job. Dataset repeats apply to masks automatically.
  Masks must be grayscale PNGs at `masks/<image-stem>.png`, matching image dimensions.
  Normalize EXIF-rotated source images and regenerate their masks first.
  The compatibility launcher uses the installed trainer's exact bucket resize/center crop,
  area-downsamples masks to the VAE latent grid, and weights spatial MSE: white = 1,
  black = 0, gray = partial weight (including any background floor already in the PNG).
  **Normalize mask loss** is a Krea2-only toggle, on by default for new jobs, available when Use mask
  is enabled. Off: loss is averaged over the full grid, so smaller foregrounds reduce loss
  magnitude. On: weights are normalized to mean 1 separately for each image, preserving
  training strength regardless of foreground area (including grayscale/background-floor
  weights). All-black masks still contribute zero loss. The choice is saved per job and
  logged at training startup; duplicate a job with a new output name to compare both modes.
  Existing jobs without this setting keep normalization off.
  Hover or focus the Use mask and Normalize mask loss labels for explanations; only
  coverage and missing-mask warnings remain visible in the form. The toggles and mask
  coverage share one row, wrapping when space is limited.
  Black pixels do not contribute directly to loss,
  but the full image still provides model context. This is not masked attention or inpainting.
  The tracked compatibility launcher leaves the installed Musubi sources untouched and
  refreshes embedded masks on every masked training launch, including resume. Missing,
  invalid, stale, or bucket-incompatible caches fail explicitly: re-cache latents after
  changing source images or resolution. Cache lookup follows the installed trainer's
  Krea2 architecture identifier (`kr2`), not the display name. Plain image-directory
  datasets only are supported.
  Browser-created masked jobs retain their choice when launched from the desktop queue.
  CPU mask/cache/loss tests cover this implementation; GPU training and output quality
  are not yet verified. For a first test, duplicate your job with a new output name,
  use a small fully masked dataset, run 20 steps/save every 10, and check logs for
  `Prepared ... aligned Krea2 loss masks` and finite training loss before a full run.
  Trainer updates that change the batch API require updating this compatibility launcher.
- The inspected Musubi checkout does not contain `ltx2_train_network.py` or its LTX guide.
  Existing LTX profiles are retained, not newly certified; use a compatible LTX trainer checkout.
- Create Job and Edit Job initially expand all sections only when the complete form fits the viewport.
  Otherwise it keeps the compact view with Datasets expanded. Manual section toggles remain available.

## Folder Layout

Expected workspace layout under this repo:

- Datasets/<DatasetName>/... source images, audio or video, and captions
- Jobs/_order.json queue order metadata
- Jobs/<JobName>/settings.json persisted job settings
- Jobs/<JobName>/dataset.toml generated per-job dataset config
- Jobs/<JobName>/progress.json recorded completed steps
- Jobs/<JobName>/cache job cache artifacts
- Jobs/<JobName>/output training outputs
- Jobs/<JobName>/output/merged post-hoc merged outputs

## Requirements

- Python 3.11 required on Windows (`Setup.bat`); Python 3.12 on Linux (`Setup.sh`)
- Unified dependencies from `requirements.txt` (Trainer + Tuner helpers)
- An NVIDIA driver compatible with the selected PyTorch CUDA profile for GPU training.
- `ffmpeg` and `ffprobe` on `PATH` for audio/video tools.
- Kohya trainer checkouts under `Trainers/` (installed only when you choose Auto-Download):
  - `Trainers/musubi-main` → [kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner)
  - `Trainers/sd-scripts` → [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)

## Setup (Single venv)

Set up the shared app/training Python environment:

```bat
Setup.bat
```

On Linux:

```bash
bash Setup.sh
```

`Setup.bat` attempts to auto-download a matching SageAttention wheel from:
https://github.com/sdbds/SageAttention-for-windows/releases

If auto-download fails, download a matching `.whl` manually from that releases page
and run Setup with `--sage-wheel` pointing to the downloaded file.

`Setup.sh` follows the same shared-venv flow for Linux, skips the Windows-only
`triton-windows` dependency, and tries to install the standard `sageattention`
pip package automatically. If that optional install fails, Setup continues and
you can rerun it with `--sage-wheel` pointing to a compatible local wheel.

Run scripts with `bash` from the extracted repository: no executable permission or
`chmod` is required. For example, use `bash Setup.sh --cuda cu128` to select a
different PyTorch profile; `bash Setup.sh --help` lists the options. Rerunning
setup updates the shared environment, including missing dependencies.

On supported Linux architectures, setup installs CUDA 12 cuBLAS for Faster
Whisper alongside the selected PyTorch CUDA profile. CTranslate2 also requires
cuDNN 9 built for CUDA 12. Setup checks whether cuBLAS and cuDNN can load, but
loading alone does not guarantee their compatibility with a particular driver
or GPU. If transcription falls back to CPU, check the terminal warning and
the [Faster Whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).
Do not install CUDA 12 and CUDA 13 cuDNN wheels into the same environment
without checking for file conflicts with PyTorch. On Windows, the NVIDIA
libraries for Faster Whisper must be installed separately on `PATH` as
described in those upstream instructions.

Launch opens a page on this computer, at `http://127.0.0.1:8780/`. No Tk runtime is required.


## Launch

From repository root:

```bat
Launch.bat
```

On Linux:

```bash
bash Launch.sh
```

`Launch.bat` activates the shared virtual environment and starts the web server with `python`.

`Launch.sh` runs the app with `venv/bin/python` and reports if the shared venv has not been created yet.

### Legacy desktop app

The browser UI is the primary interface. The older Tk desktop interface remains available:
run `bash Launch-Desktop.sh` on Linux, or `venv\Scripts\python.exe -m src.app` on Windows
from the repository root. The desktop app needs a working Tk installation and does not
necessarily include newer web features.

The desktop code is not confined to one file: `src/app.py` contains much of its UI and
workflow, with additional windows under `src/ui/windows/`. The web UI and server live
under `src/web/`. Both interfaces also use shared settings, training launchers, and
other modules under `src/`, as well as the same workspace files. Removing the desktop
therefore requires checking these shared dependencies; removing all of `src/` or assuming
that every module imported by the desktop is desktop-only would break the web app.

## First-Time Setup

1. Run `Setup.bat` then `Launch.bat` on Windows, or `bash Setup.sh` then `bash Launch.sh` on Linux.
2. Missing trainers are reported without downloading anything. Open Settings → General to Browse to existing trainer folders and Save, or choose Auto-Download to clone into `Trainers/musubi-main` and `Trainers/sd-scripts`.
3. Open Settings → Models and download or point at the model files you need (for example Klein Model / VAE / Text Encoder).
4. Save Settings.

Settings → General shows **Auto-Download** for missing trainers and **Update** once linked or installed. The legacy `--skip-trainer-bootstrap` option remains accepted for compatibility; launch never downloads trainers.

For MiniMax H3 specifically, you must set all four MiniMax paths in Settings:

- MiniMax H3 FL2VA/T2VA DiT
- MiniMax H3 Video VAE
- MiniMax H3 Audio VAE
- Qwen3-VL 32B MiniMax-H3 Text Encoder

MiniMax audio-only dataset preparation also requires `ffmpeg` and `ffprobe` in PATH.

## MiniMax H3 Notes

MiniMax H3 support is available in the launcher, but it is still a heavier and less-forgiving path than Klein/LTX.

Current launcher behavior:

- Video datasets are used directly.
- Image datasets are trained through MiniMax's image-compatible path.
- Audio-only datasets are converted into synthetic black-frame `.mp4` files inside the job folder so MiniMax can ingest them.
- Before a web job runs, its synthetic videos are synchronized within that job folder: stale ones are removed, new audio clips are converted, and changed clips and captions are refreshed.

Important limits and expectations:

- MiniMax jobs are generated with `batch_size = 1`.
- Audio-only MiniMax jobs currently use `target_frames = [124]` with `frame_extraction = "head"`.
- At 24 fps, that means each training sample uses about the first `5.17s` of audio/video from a clip, not the full source duration.
- Audio clips must be at least 124/24 seconds long. MiniMax's trainer applies both video and audio loss to these black-frame videos; this is not native audio-only training and can influence visual output.
- Put standalone audio clips in an audio dataset. Video datasets may have same-stem audio sidecars, but standalone audio mixed with videos must be moved to a separate dataset.
- Very long clips are therefore not especially useful for MiniMax in the current launcher flow; shorter clips around that range are a better fit.
- MiniMax H3 has a high VRAM footprint. Even on a `32 GB` GPU, `512x512` with LoRA rank `32` may still run out of memory.
- New web jobs default to Musubi's guidance-loss recipe (scale 4, minimum sigma 0.15), 48 transformer blocks swapped, 50 text-encoder blocks swapped during caching, and rank 16. Guidance loss adds a forward pass and can increase memory use. Existing jobs and older presets keep their previous loss settings until changed.
- The web job editor exposes text-encoder swapping, swap ring size, and optional on-the-fly ConvRot INT8 quantization and AdaLN pruning for BF16 transformers. Prequantized and pruned checkpoints are detected automatically; do not enable pruning for a prequantized checkpoint. FP8 transformers are unsupported.
- MiniMax gradient checkpointing is always enabled and batch size is fixed to 1. Torch Compile runs when selected, but can increase peak VRAM during compilation. The deprecated desktop UI does not expose the new MiniMax-specific controls.

If MiniMax H3 OOMs:

- Increase transformer blocks to swap toward 48; this uses more system RAM and can slow training.
- Set swap ring buffers to 1 and enable CPU offload for checkpointing to reduce VRAM further, at a speed cost. Text encoder swapping addresses text caching rather than the training step.
- Lower LoRA `network_dim` / `network_alpha` if needed.
- Keep resolution conservative.
- Use the job context menu option `Force Recache (Clear Cached Latents)` if you changed source clips and want a clean recache.
- If the job still does not fit, use a lighter family for the same dataset.

## Job Workflow

1. Optionally select dataset cards to prefill the job.
2. Press Create Job.
3. Tune job settings, add at least one dataset, and save.
4. Optionally save those settings as a preset and reuse or reload them for future jobs.
5. Repeat to build queue.
6. Press START QUEUE.
7. The app logs each step for each runnable job:
   - Dataset Check
   - Cache Latent
   - Cache Text Encoder
   - Train

When a step is already complete, it is logged as skipped instead of silently omitted.

If one job fails, the queue continues with the next runnable job.

## LoRA merge

Select one or more jobs in the queue and choose **EMA Merge Selected**. Jobs need at least two step checkpoints in their output or configured ComfyUI job folder. Choose the merge mode and preset. Merged files are written to the job's local output folder unless **Send to Comfy** is checked, which writes directly to the configured ComfyUI LoRA folder without keeping a local merged copy. Existing merge filenames receive a numbered suffix.
EMA also finds moved checkpoints in the configured ComfyUI `loras/training/<job name>/`
folder, including in the single-job checkpoint picker. Local files take precedence for
duplicate filenames; checkpoints from both folders are combined in step order. Finished
LoRAs and earlier merges are excluded from automatic selection. Source files remain untouched.
**Send to Comfy** starts checked when any selected source checkpoint comes from ComfyUI.
In the checkpoint picker this default follows selection until you manually change the toggle.

**Send to Comfy** on the queue toolbar sends all `.safetensors` LoRA files from selected jobs'
output folders, including checkpoints and earlier merges. Choose **Copy** to retain originals or
**Move** to remove them from job output (which also removes them from subsequent EMA/resume use).
Both this tool and EMA's Send to Comfy option use `loras/training/<job name>/` under the configured ComfyUI
models folder. Existing destination files are skipped without overwriting them or deleting their
local sources, including during Move; other files still transfer. The notification reports skipped
counts and the activity log lists filenames. Running jobs cannot be transferred.

**Reset Jobs** (before Delete jobs) confirms before clearing selected jobs' LoRAs, checkpoints,
caches, logs, and progress for a fresh run, keeping their settings and source datasets.
The right-click **Reset Job (Fresh Start)** action uses the same confirmation and reset.
Copies already sent to ComfyUI are untouched. Held jobs remain paused; running jobs must be stopped first.

Right-click a job and choose **Duplicate Job** to create a fresh queued copy beside it,
including its settings and dataset references but not its output, caches, or training progress.
Referenced datasets may be missing or archived; they are only required when training starts.
The source can remain running; the copy becomes eligible to run while the queue is active.
Before each training job, all resident caption models (including Qwen) are unloaded.
An active caption call finishes before unloading; new caption model calls are blocked
until the training job ends, including when it fails or is stopped.

Dataset cards, items inside a dataset, and job rows use file-browser selection: click selects one,
or deselects an already-selected item without changing the others.
Ctrl/Cmd-click toggles an item, Shift-click selects a range, and Ctrl/Cmd+Shift-click adds a range.
Drag across cards or rows to extend selection. Select all / Clear selection and an N/total selected
counter are grouped before the tools, with a visual separator. Refresh comes first in all three
toolbars. Inside a dataset, Refresh rescans its folder for externally added or removed files,
reloads previews, and preserves selections for files that still exist.
Open a dataset using Edit or double-click; double-click an image to preview it.
Dataset tool headings show the affected count, such as "Image Resize - 3 images selected"
or "Image Resize - All 32 images". Clearing selection makes tools apply to all dataset items;
the counter tooltip also explains that scope. Jobs still require explicit selection for bulk actions.
Selection-only dialogs retain click-to-toggle and drag-to-select/deselect behavior.
Dataset thumbnails do not start native image dragging. Job controls and reorder handles remain separate.
Multi-selection UI convention: use whole-item selection with click-and-drag painting,
not selection checkboxes. Highlight with a lighter blue fill and frame, without a left accent bar.
In selection dialogs (including Restore and EMA), place Select all/none below the items.
Restore datasets and Restore jobs open with no items selected; select the items to restore.
Keep keyboard activation and clearly distinguish selection from enable/disable controls.

Create/Edit Job groups controls by purpose: Training, Data & batching, Sampling & loss,
and Performance & memory. The Use mask option is in Training for supported models, alongside mask
coverage. Applicable task/conditioning controls have their own sections rather than model-named
headings. Krea2 training preview controls are hidden for now; existing job and preset preview
settings are preserved and may still affect training. Neutral section headers
reserve blue for selected controls and primary actions. A compact estimate shares the footer
with Cancel/Save; hover over it for detailed statistics.
Integer inputs have up/down steppers, including per-dataset repeats. Dataset remove buttons
align with the repeats inputs.
Hover over underlined setting names in Create/Edit Job and Settings for short explanations;
keyboard users can focus the underlined name to show the same help. Training output is always
shown in full in the web app log.

Folders added directly under `Datasets/` appear on rescan or when returning to the browser.
Names may include spaces, Unicode, and punctuation (not path separators or reserved filename characters).
Without `musubi.kind`, image/audio/video type is inferred from the contents; empty folders show
**Empty** and infer their type once media is added. Explicitly saved types remain authoritative.
Create dataset only asks for a name; new datasets automatically infer their type when files are added.
**Delete datasets** permanently removes selected folders after confirmation, including their media,
captions, and masks. It is also available below Open Dataset in the right-click menu.
Right-click opens the app's context menu where one is available; otherwise the browser menu is suppressed.

## Cancel Behavior

- During a run, START QUEUE changes to In Progress (Press to Cancel).
- Clicking it prompts for confirmation.
- Confirming cancels the active process and stops remaining queued jobs.

## Logging and Debugging

- The training step logs the exact command sent to flux_2_train_network.py.
- Cache steps log ready/generated counts.
- End-of-run summary indicates successful and failed job names.
- The web UI provides a loss chart and training log; it no longer offers TensorBoard controls or a TensorBoard launcher. Legacy desktop settings are retained.

## CLI Mode (Optional)

To run the browser server without the launch script:

```bat
venv\Scripts\python.exe -m src.web --open
```

On Linux, use `venv/bin/python -m src.web --open`. The web server accepts `--port`
and `--open`; see `python -m src.web --help` for all options.

The legacy desktop entry point also supports direct training of named datasets:

```bash
venv/bin/python -m src.app DATASET_NAME
```

On Windows, use `venv\Scripts\python.exe` instead. This legacy CLI uses the
FLUX.2 training path and existing settings, not the web job queue. Optional step flags are:

- --prep-dataset
- --cache-latents
- --cache-text
- --train

If names are supplied without step flags, all steps are enabled. Without names,
`src.app` launches the legacy desktop UI.
