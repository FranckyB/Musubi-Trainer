from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path


class _Scripts(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.inline = False
        self.scripts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and not dict(attrs).get("src"):
            self.inline = True
            self.scripts.append("")

    def handle_data(self, data: str) -> None:
        if self.inline:
            self.scripts[-1] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.inline = False


class WebFrontendTests(unittest.TestCase):
    def test_resize_restore_does_not_require_confirmation(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        start = html.index("  restoreButton.onclick = async () =>")
        restore = html[start:html.index("  refreshResizeHistory();", start)]
        self.assertNotIn("nestConfirm", restore)
        self.assertIn('setModalToolProcessing("crops", d.name, true)', restore)
        self.assertIn("/resize/restore", restore)
        self.assertIn("catch (error)", restore)

    def test_crop_restore_only_confirms_close_up_deletion(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        restore = html[html.index('$("ce-restore").onclick ='):html.index('const beforeUnload', html.index('$("ce-restore").onclick ='))]
        self.assertIn('if (copy && !await nestConfirm("Remove close-up"', restore)
        self.assertNotIn('"Restore original"', restore)
        self.assertIn('api(`${endpoint()}/restore`, { method: "POST", body: {} })', restore)
        self.assertIn('if (state.busy || !state.info?.cropped) return;', restore)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify editor arrow navigation")
    def test_editor_arrows_use_navigation_buttons_and_cleanup(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helper = html[html.index("function bindEditorArrowNavigation("):html.index("function openCropEditor(")]
        script = """
const assert = require("node:assert/strict");
let listener, removed, previous=0, next=0;
const card={}, nodes={"modal-card":card,modal:{hidden:false},nest:{hidden:true},picker:{hidden:true},
  prev:{disabled:false,click(){previous++;}},next:{disabled:false,click(){next++;}}};
const $=id=>nodes[id];
const window={addEventListener(type,fn){assert.equal(type,"keydown");listener=fn;},
  removeEventListener(type,fn){assert.equal(type,"keydown");removed=fn;}};
""" + helper + """
const cleanup=bindEditorArrowNavigation(card,"prev","next");
let prevented=0;
const key=(key,extra={})=>listener({key,target:{isContentEditable:false,closest:()=>null},
  preventDefault(){prevented++;},...extra});
key("ArrowLeft");key("ArrowRight");
assert.equal(previous,1);assert.equal(next,1);assert.equal(prevented,2);
for(const flag of ["ctrlKey","metaKey","altKey","shiftKey","defaultPrevented"]) key("ArrowRight",{[flag]:true});
key("ArrowDown");
key("ArrowRight",{target:{isContentEditable:true}});
key("ArrowRight",{target:{closest:()=>({})}});
nodes.nest.hidden=false;key("ArrowRight");nodes.nest.hidden=true;
nodes.picker.hidden=false;key("ArrowRight");nodes.picker.hidden=true;
nodes.modal.hidden=true;key("ArrowRight");nodes.modal.hidden=false;
nodes["modal-card"]={};key("ArrowRight");nodes["modal-card"]=card;
assert.equal(next,1,"ignore form controls, modifiers, overlays and replaced dialogs");
nodes.next.disabled=true;key("ArrowRight");
assert.equal(next,1,"busy or single-image navigation is disabled");
cleanup();assert.equal(removed,listener);
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        for prefix in ("ce", "me"):
            self.assertIn(f'bindEditorArrowNavigation(card, "{prefix}-prev", "{prefix}-next")', html)
        self.assertEqual(html.count("    unbindArrowNavigation();"), 2)

    def test_mask_editor_is_available_from_dialog_and_image_menu(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertRegex(html, r"(?m)^function openMaskEditor\(initialShot = null\)")
        self.assertIn('id="mask-edit"', html)
        self.assertIn('data-menu="edit">Edit mask', html)
        self.assertIn('if (state.dirty && !await save()) return;', html)
        self.assertIn('Discard mask changes', html)
        self.assertIn('maskEditorTool(event, state.selectedTool)', html)
        self.assertIn('button.dataset.maskTool === active', html)
        self.assertIn('data-mask-tool="brush"', html)
        self.assertIn('data-mask-tool="erase"', html)
        self.assertIn('data-mask-tool="blur"', html)
        self.assertIn('id="me-expand-apply"', html)
        self.assertIn('maskEditorExpand(data.data, width, height, radius)', html)
        self.assertIn('ctx.globalCompositeOperation = "lighten"', html)
        self.assertIn('id="me-regenerate"', html)
        self.assertIn('rememberUndo();\n      state.mask.getContext("2d").drawImage(regenerated, 0, 0)', html)
        self.assertNotIn('data-mask-tool="pick"', html)
        self.assertIn('aria-label="Sample brush color from mask"', html)
        self.assertIn('aria-label="Sample eraser color from mask"', html)
        self.assertIn('state.eraseValue = value; eraseColor.value = Math.round(value * 100 / 255)', html)
        self.assertIn('state.pickTarget = null; state.selectedTool = target; showTool(event)', html)
        self.assertIn('window.addEventListener("keydown", adjustSize, true)', html)
        self.assertIn('window.removeEventListener("keydown", adjustSize, true)', html)
        self.assertIn('event.key.toLowerCase() === "z"', html)
        self.assertIn('!state.saving && !state.loading && !state.stroke', html)
        self.assertIn('{ "1": "overlay", "2": "mask", "3": "picture" }[event.key]', html)
        self.assertIn('if (await save() && (initialShot || d.shots.length === 1)) closeModal();', html)
        self.assertIn('id="me-outline"', html)
        self.assertIn('id="me-color" type="range" min="0" max="255"', html)
        self.assertIn('id="me-erase-color" type="range" min="0" max="100" value="0"', html)
        self.assertIn('tool === "erase" ? state.eraseValue : Number(color.value)', html)
        for control in ("size", "soft", "strength"):
            self.assertIn(f'<label class="mask-control" for="me-{control}">', html)
        for control in ("color", "erase-color"):
            self.assertIn(f'<label class="mask-control-head" for="me-{control}">', html)
        self.assertIn('.mask-editor-workspace { display: grid; flex: none;', html)
        self.assertIn('state.mask.getContext("2d").getImageData(x, y, 1, 1)', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required")
    def test_mask_editor_modifier_tools(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helper = html[html.index("function maskEditorTool("):html.index("function openMaskEditor(")]
        checks = """
const assert = require("assert");
assert.equal(maskEditorTool({}, "brush"), "brush");
assert.equal(maskEditorTool({}, "erase"), "erase");
assert.equal(maskEditorTool({ctrlKey: true}, "brush"), "erase");
assert.equal(maskEditorTool({ctrlKey: true}, "erase"), "erase");
assert.equal(maskEditorTool({shiftKey: true}, "erase"), "blur");
assert.equal(maskEditorTool({shiftKey: true, ctrlKey: true}, "brush"), "blur");
assert.equal(maskEditorTool({}, "blur"), "blur");
assert.equal(maskEditorTool({ctrlKey: true}, "blur"), "erase");
assert.equal(maskEditorSize(40, "[", 2, 200), 35);
assert.equal(maskEditorSize(40, "]", 2, 200), 45);
assert.equal(maskEditorSize(2, "[", 2, 200), 2);
assert.equal(maskEditorSize(200, "]", 2, 200), 200);
const pixels = new Uint8ClampedArray(5 * 5 * 4);
pixels[(2 * 5 + 2) * 4] = 200;
const expanded = maskEditorExpand(pixels, 5, 5, 1);
assert.equal(expanded[1 * 5 + 1], 200);
assert.equal(expanded[3 * 5 + 3], 200);
assert.equal(expanded[0], 0);
"""
        subprocess.run(["node"], input=helper + checks, text=True, capture_output=True, check=True)

    def test_ema_export_default_follows_comfy_sources_until_user_override(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        ema = html[html.index("function openEmaDialog("):html.index("async function persistQueueOrder(")]
        self.assertIn('comfyFiles.length ? "checked"', ema)
        self.assertIn('if (!sendChoiceExplicit)', ema)
        self.assertIn('comfyFiles.includes(row.dataset.file)', ema)
        self.assertIn('data.comfy_files || []', ema)
        self.assertIn('sources.some((data) => data.comfy_files?.length)', ema)

    def test_send_to_comfy_reports_skipped_files(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        send = html[html.index("function openSendToComfy("):html.index("function openEmaDialog(")]
        self.assertIn('skipped += (result.skipped || []).length', send)
        self.assertIn('skipped existing files (sources retained)', send)
        self.assertIn('Skipped ${skipped} existing file', send)

    def test_job_context_menu_allows_duplicating_running_jobs(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        menu = html[html.index("function showJobMenu("):html.index("function bindPaintSelection(")]
        button = next(line for line in menu.splitlines() if 'data-job-action="duplicate"' in line)
        self.assertNotIn("disabled", button)
        self.assertIn('if (action === "duplicate")', html)
        self.assertIn('api("/api/jobs/duplicate"', html)

    def test_krea2_mask_defaults_preserve_saved_choices(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn('const supported = SD_SCRIPTS.has(model) || model === "krea2"', html)
        self.assertIn('model === "krea2" || !!(items && !missing.length)', html)
        self.assertIn("Krea2 masked loss is experimental.", html)
        self.assertIn('if (masked && missing.length)', html)
        self.assertIn('let normalizeMaskChoice = model === "krea2"', html)
        self.assertIn('normalizeMaskChoice = model === "krea2"', html)
        self.assertIn('maskedChoice = existingSettings.masked_loss === "1"', html)
        self.assertIn('id="job-normalize-mask"', html)
        self.assertIn('krea2_normalize_mask_loss: model === "krea2" && masked && normalizeMaskChoice', html)
        self.assertIn('normalizeMaskChoice = existingSettings.krea2_normalize_mask_loss === "1"', html)
        help_map = html[html.index("const SETTING_HELP ="):html.index("function attachSettingHelp(")]
        self.assertIn('"Normalize mask loss": "Off: smaller foregrounds contribute less.', help_map)
        job = html[html.index("async function openJob("):html.index("function audioBody(")]
        self.assertNotIn("Off: smaller foregrounds contribute less.", job)
        self.assertNotIn("The background weight is already in the PNG.", job)
        self.assertIn('const scripts = SD_SCRIPTS.has(model)', job)
        self.assertNotIn('const scripts = supported', job)
        self.assertIn('<div class="job-cols job-mask-options">', job)
        self.assertIn('pictures have a mask.`}</p></div>', job)
        self.assertIn('.job-mask-options { display: flex; flex-wrap: wrap;', html)
        self.assertIn('.job-mask-options .setting-help-label { align-self: center; }', html)
        self.assertIn('padding-left: 20px; border-left: 1px solid var(--line)', html)

    def test_integer_job_fields_have_unit_steppers_and_remove_buttons_align(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        job = html[html.index("async function openJob("):html.index("function audioBody(")]
        for label, minimum in (
            ("Training steps", 1), ("Save every N steps", 1), ("LR warmup steps", 0),
            ("LoKr factor", -1), ("Data loader workers", 1), ("Blocks to swap", 0),
            ("Batch size", 1), ("Grad accumulation", 1),
        ):
            with self.subTest(label=label):
                self.assertIn(f'{label}<input type="number" min="{minimum}" step="1"', job)
        self.assertIn('id="repeats" type="number" min="1" step="1"', job)
        self.assertIn('class="ds-repeats" type="number" min="1" step="1"', job)
        self.assertIn('Learning rate<input value=', job)
        self.assertIn('Discrete flow shift<input value=', job)
        self.assertIn('input[type="number"]::-webkit-inner-spin-button { opacity: 1; }', html)
        self.assertIn('.dset-row [data-drop] { align-self: end; height: 28px; }', html)

    def test_restore_pickers_start_with_no_selection(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        picker = html[html.index("function openRestorePicker("):html.index("async function deleteDatasets(")]
        jobs = html[html.index("async function openRestoreJobs("):html.index("function captioner()")]
        self.assertIn('data-name="${esc(entry.name)}" aria-pressed="false"', picker)
        self.assertIn('$("restore-run").disabled = count === 0', picker)
        self.assertIn('openRestorePicker("datasets"', picker)
        self.assertIn('openRestorePicker("jobs"', jobs)
        self.assertNotIn("initiallyChecked", picker)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify split controls")
    def test_minimax_toggle_restores_split_settings_and_submits_mode(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        body = html[html.index("function audioBody("):html.index("async function runAudio(")]
        dialog = html[html.index("function openAutoSplit("):html.index("function audioSelectionHtml(")]
        script = """
const assert = require("node:assert/strict");
const controls = Object.fromEntries(["split-minimax", "split-min", "split-max", "split-silence", "split-discard",
  "split-cleanup", "audio-language", "audio-run", "audio-stop", "modal-close", "modal-card"].map(id => [id, {}]));
Object.assign(controls["modal-card"], {classList:{add(){}}});
for (const [id, value] of Object.entries({"split-min":"4", "split-max":"9", "split-silence":"0.8",
    "split-discard":"2", "audio-language":"English"})) controls[id].value=value;
const $ = id => controls[id];
const editorName = "Voice";
const datasetByName = () => ({name:"Voice",shots:[{stem:"one",file:"one.wav"}]});
const selectedDatasetShots = d => d.shots;
const datasetToolTitle = title => title;
const AUDIO_LANGUAGES = ["English"], esc = value => value, isVideoShot = () => false;
const openModal = () => {}, closeModal = () => {}, toolFeedbackHtml = () => "", toast = () => {};
const stopDatasetTool = () => {};
""" + body + dialog + """
let submitted;
const runAudio = async (task, stems) => {submitted = audioBody(task, stems);};
(async () => {
  openAutoSplit("one");
  controls["split-minimax"].checked = true;
  controls["split-minimax"].onchange();
  assert.equal(controls["split-min"].value, "5.2");
  assert.equal(controls["split-max"].value, "5.2");
  assert.equal(controls["split-discard"].disabled, true);
  await controls["audio-run"].onclick();
  assert.equal(submitted.minimax, true);
  assert.equal(submitted.split_min, 5.2);
  assert.equal(submitted.silence_trim, 1);
  controls["split-minimax"].checked = false;
  controls["split-minimax"].onchange();
  assert.equal(controls["split-min"].value, "4");
  assert.equal(controls["split-max"].value, "9");
  assert.equal(controls["split-discard"].value, "2");
  assert.equal(controls["split-discard"].disabled, false);
  await controls["audio-run"].onclick();
  assert.equal(submitted.minimax, false);
  assert.equal(submitted.split_min, 4);
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
        subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)

    def test_minimax_audio_limit_is_explained(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn("train video and audio together, not a pure audio-only LoRA", html)
        self.assertIn("Clips must be at least 5.17 seconds", html)

    def test_krea2_preview_controls_hidden_but_settings_preserved(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        job = html[html.index("async function openJob("):html.index("function audioBody(")]
        self.assertNotIn('"Preview generation"', job)
        self.assertNotIn('>Turbo sampling<', job)
        self.assertIn('form = draftFromPreset(storedProfile, true)', job)
        self.assertEqual(job.count('krea2_sample_prompts: form.prompts || ""'), 2)
        self.assertEqual(job.count('krea2_turbo_mode: form.turbo || "raw"'), 2)

    def test_job_and_settings_use_readable_form_text(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn(".modal.job .field, .modal.job .hint, .modal.job .note, .modal.job .job-help,", html)
        self.assertIn(".modal.settings .field, .modal.settings .hint, .modal.settings .comp-row { font-size: 13px; }", html)
        self.assertNotIn(".modal.job .job-name-row .multi { font-size: 11px; }", html)

    def test_job_editor_accepts_no_initial_selection_but_requires_dataset_to_save(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        job = html[html.index("async function openJob("):html.index("function audioBody(")]
        self.assertNotIn("Select one or more datasets first.", job)
        self.assertIn("No datasets added yet.", job)
        self.assertIn("No datasets available", job)
        self.assertIn("Add a dataset to estimate epochs.", job)
        self.assertIn("Add at least one dataset before saving.", job)
        self.assertLess(job.index("if (!jobNames.length || missingDatasets.length)"), job.index('toast("LoRA name is required.")'))

    def test_dataset_card_names_truncate_with_full_name_on_hover(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        css = html[html.index("  .card-meta strong {"):html.index("  .card-meta span")]
        self.assertIn("overflow: hidden", css)
        self.assertIn("text-overflow: ellipsis", css)
        self.assertIn("white-space: nowrap", css)
        self.assertIn('<strong title="${esc(d.name)}">${esc(d.name)}</strong>', html)

    def test_dataset_picker_floats_above_frame_and_cleans_up(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        menu_css = html[html.index("  .dset-add-menu {"):html.index("  .dset-add-menu button")]
        self.assertIn("position: fixed", menu_css)
        self.assertIn("max-height: 220px", menu_css)
        self.assertIn("overflow: auto", menu_css)
        self.assertIn('aria-expanded="false" aria-controls="job-add-menu"', html)
        self.assertIn('face.setAttribute("aria-expanded", "true")', html)
        self.assertIn('face.setAttribute("aria-expanded", "false")', html)
        self.assertIn('if ($("modal-card")._datasetPickerCleanup)', html)

    def test_missing_datasets_are_editable_and_context_menus_are_separated(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        job = html[html.index("async function openJob("):html.index("function audioBody(")]
        self.assertNotIn("Restore the missing datasets before editing", job)
        self.assertIn("Missing dataset — remove or restore before saving", job)
        self.assertIn("const missingDatasets = jobNames.filter", job)
        self.assertIn("if (!jobNames.length || missingDatasets.length)", job)
        dataset_menu = html[html.index("function showDatasetMenu("):html.index("function showJobMenu(")]
        self.assertRegex(dataset_menu, r'data-dataset-action="open"[\s\S]*?<hr>[\s\S]*?data-dataset-action="archive"[\s\S]*?<hr>[\s\S]*?data-dataset-action="delete"')
        job_menu = html[html.index("function showJobMenu("):html.index("function bindPaintSelection(")]
        self.assertRegex(job_menu, r'data-job-action="archive"[\s\S]*?<hr>[\s\S]*?data-job-action="delete"')
        self.assertIn('if (action === "archive") await archiveDatasets([name]);', html)

    def test_job_editor_allows_rename_but_multi_job_name_remains_disabled(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn('${multi ? "disabled" : ""} placeholder="${multi ? "Named from each dataset" : ""}', html)
        self.assertNotIn('${multi || editing ? "disabled" : ""}', html)
        self.assertIn('if (!multi && !$("job-name").value.trim())', html)
        self.assertIn('encodeURIComponent(existingName)', html)
    def test_mask_toggle_matches_toolbar_size_and_sits_beside_masks(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn('.mask-toggle { width: 28px; height: 28px; flex: 0 0 28px;', html)
        self.assertRegex(html, r'id="open-masks"[^>]*>Masks</button>\s*<button class="mask-toggle" id="show-all-masks"')
        self.assertIn('.mask-toggle[aria-pressed="true"]', html)

    def test_resize_is_resize_only_and_defaults_to_two_megapixels(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertRegex(html, r'id="open-dupes"[^>]*>Duplicates</button>\s*<button class="tool-btn" id="open-manual-crop"[^>]*>Crop images</button>\s*<button class="tool-btn" id="open-crop"[^>]*>Image Resize</button>')
        self.assertIn('"open-crop"', html[html.index("function syncEditorTools"):html.index("function statusClass")])
        dialog = html[html.index("function openImageResize"):html.index("$(\"open-crop\").onclick")]
        self.assertIn(', "sheet")', dialog)
        self.assertIn('mode: "resize"', dialog)
        self.assertIn('value === "2.0" ? "selected"', dialog)
        self.assertNotIn('name="crop-mode"', dialog)
        self.assertIn("crop-pairs", dialog)
        self.assertIn('data-setting-help="Target megapixels"', dialog)
        self.assertIn("attachSettingHelp", dialog)
        self.assertNotIn("crop-detector", dialog)
        self.assertNotIn("crop-yolo", dialog)
        self.assertNotIn("Anime / furry", dialog)
        self.assertNotIn('id="crop-padding"', dialog)
        self.assertNotIn('id="crop-min"', dialog)
        self.assertNotIn("Face close-ups only", dialog)
        self.assertNotIn("Detail crops", dialog)
        self.assertNotIn("Head and shoulders", dialog)
        self.assertNotIn("Upper body", dialog)
        self.assertNotIn("YOLO", dialog)
        self.assertIn("border-radius: 0", html[html.index("input[type=\"checkbox\"]"):html.index("input[type=\"checkbox\"]:focus-visible")])
        self.assertNotIn("open-crop", html[html.index("id=\"open-captions\""):html.index("id=\"open-masks\"")])

    def test_dataset_selection_is_always_on_with_modifier_ranges(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        handler = html[html.index('$("grid").addEventListener("click", async'):html.index('const videoExpand =')]
        self.assertIn('selectDatasetItem(selectionRow, event)', handler)
        self.assertIn('textarea, input, select, button:not([data-expand])', handler)
        selection = html[html.index("function selectDatasetItem"):html.index('$("clip-select-all").onclick')]
        self.assertIn('event.shiftKey', selection)
        self.assertIn('event.ctrlKey || event.metaKey', selection)
        self.assertNotIn('clipSelectionActive', html)
        self.assertNotIn('id="open-delete-clips"', html)
        self.assertIn('Double-click to view full size.', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify library selection")
    def test_library_selection_matches_editor_and_preserves_open_controls(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        paint = html[html.index("function bindPaintSelection("):html.index("function openSendToComfy(")]
        selection = html[html.index("function refreshDatasetSelection("):html.index('$("cards").addEventListener("contextmenu"')]
        toggle = html[html.index('$("select-all").onclick ='):html.index("async function archiveDatasets(")]
        script = """
const assert = require("node:assert/strict");
const datasets = ["A","B","C","D"].map(name=>({name}));
let selected = new Set(), datasetSelectionAnchor = null, opened = [], target = null;
const handlers = {};
const controls = new Map();
const rows = datasets.map(d=>({
  dataset:{name:d.name}, classList:{toggle(){}}, focus(){}, setPointerCapture(){},
  hit:{setAttribute(key,value){this[key]=value;}},
  querySelector(){return this.hit;},
  closest(selector){return selector === "[data-edit]" ? null : this;}
}));
const host = {contains:row=>rows.includes(row),querySelectorAll:()=>rows,
  addEventListener(type,fn,capture){(handlers[type] ||= []).push({fn,capture});}};
controls.set("cards",host);
const $ = id=>{if(!controls.has(id))controls.set(id,{});return controls.get(id);};
const document = {querySelectorAll:()=>rows, elementFromPoint:()=>target};
const openEditor = name=>opened.push(name);
""" + paint + selection + toggle + """
const click = (i, modifiers={}) => handlers.click.find(h=>!h.capture).fn({target:rows[i],...modifiers});
click(0); click(2);
assert.deepEqual([...selected],["C"]);
click(2);
assert.equal(selected.size,0,"clicking the only selected dataset clears selection");
click(2);
click(0,{ctrlKey:true});
assert.deepEqual([...selected],["C","A"]);
click(0);
assert.deepEqual([...selected],["C"],"deselecting preserves other datasets");
click(0,{ctrlKey:true});
click(2,{metaKey:true});
assert.deepEqual([...selected],["A"]);
click(2,{shiftKey:true});
assert.deepEqual([...selected],["C"],"range anchors follow the last toggled item");
click(0); click(2,{shiftKey:true});
assert.deepEqual([...selected],["A","B","C"]);
click(3,{ctrlKey:true}); click(2,{ctrlKey:true,shiftKey:true});
assert.equal(selected.size,4);
$("select-all").onclick();
assert.equal(selected.size,0);
assert.equal($("select-all").textContent,"Select all");
$("select-all").onclick();
assert.equal(selected.size,4);
assert.equal($("select-all").textContent,"Clear selection");
const keyboard=handlers.keydown[0].fn;
selected.clear();
keyboard({key:"Enter",target:rows[1],preventDefault(){}});
assert.deepEqual([...selected],["B"]);
handlers.dblclick[0].fn({target:rows[1]});
assert.deepEqual(opened,["B"]);
const edit={dataset:{edit:"D"}};
handlers.click.find(h=>!h.capture).fn({target:{closest:()=>edit}});
assert.deepEqual(opened,["B","D"]);
assert.deepEqual([...selected],["B"],"Edit must not change selection");
handlers.pointerdown[0].fn({target:rows[0],pointerType:"mouse",button:0,pointerId:1,preventDefault(){}});
target=rows[2];
handlers.pointermove[0].fn({pointerId:1,clientX:0,clientY:0});
handlers.pointerup[0].fn();
assert.deepEqual([...selected],["A","B","C"],"drag extends a fresh single selection");
let suppressed=false;
handlers.click.find(h=>h.capture).fn({detail:1,preventDefault(){},stopImmediatePropagation(){suppressed=true;}});
assert.equal(suppressed,true,"painted pointer click must not replace the range");
assert.equal(rows[1].hit["aria-pressed"],"true");
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify job selection")
    def test_job_selection_matches_dataset_gestures_and_keeps_controls_separate(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("function queueJobIndex("):html.index("function renderQueue(")]
        select = html[html.index("function selectQueueRow("):html.index("function hideJobMenu(")]
        paint = html[html.index("function bindPaintSelection("):html.index("function openSendToComfy(")]
        binding = html[html.index('bindPaintSelection($("queue-body")'):html.index('$("queue-body").addEventListener("click", async')]
        toggle = html[html.index('$("queue-select-all").onclick ='):html.index('$("queue-hold-selected").onclick =')]
        script = """
const assert = require("node:assert/strict");
const jobs = ["A","B","C","D"].map(name=>({name,status:"queued"}));
let queueSelected = new Set(), queueSelectionAnchor = "", target = null;
const controls = new Map(), handlers = {};
const rows = jobs.map(job=>({dataset:{job:job.name},classList:{toggle(){}},focus(){},setPointerCapture(){},
  matches:()=>true,setAttribute(key,value){this[key]=value;},
  closest(selector){return selector === "button, input, label" ? null : this;}}));
const host = {contains:row=>rows.includes(row),querySelectorAll:()=>rows,
  addEventListener(type,fn,capture){(handlers[type] ||= []).push({fn,capture});}};
controls.set("queue-body",host);
const $ = id=>{if(!controls.has(id))controls.set(id,{});return controls.get(id);};
const document={elementFromPoint:()=>target};
const renderQueue=()=>updateQueueToolbar();
""" + helpers + select + paint + binding + toggle + """
selectQueueRow("A");selectQueueRow("C");
assert.deepEqual([...queueSelected],["C"]);
selectQueueRow("C");
assert.equal(queueSelected.size,0,"ordinary clicking selected row deselects it");
selectQueueRow("C");
selectQueueRow("A",{ctrl:true});
assert.deepEqual([...queueSelected],["C","A"]);
selectQueueRow("A");
assert.deepEqual([...queueSelected],["C"],"other selected jobs stay selected");
selectQueueRow("A",{ctrl:true});
selectQueueRow("C",{ctrl:true});
assert.deepEqual([...queueSelected],["A"]);
selectQueueRow("A");selectQueueRow("C",{shift:true});
assert.deepEqual([...queueSelected],["A","B","C"]);
selectQueueRow("D",{ctrl:true});
selectQueueRow("C",{ctrl:true,shift:true});
assert.equal(queueSelected.size,4);
assert.equal($("queue-selection-count").textContent,"4/4 selected");
assert.equal($("queue-select-all").textContent,"Clear selection");
$("queue-select-all").onclick();
assert.equal(queueSelected.size,0);
assert.equal($("queue-delete-selected").disabled,true,"no job selection never means all");
assert.equal($("queue-selection-count").textContent,"0/4 selected");
$("queue-select-all").onclick();
assert.equal(queueSelected.size,4);
queueSelected.clear();
handlers.keydown[0].fn({key:"Enter",target:rows[1],preventDefault(){}});
assert.deepEqual([...queueSelected],["B"]);
handlers.keydown[0].fn({key:" ",target:rows[3],metaKey:true,preventDefault(){}});
assert.deepEqual([...queueSelected],["B","D"]);
const down=(row,extra={})=>handlers.pointerdown[0].fn({target:row,pointerType:"mouse",button:0,pointerId:1,preventDefault(){},...extra});
down(rows[0]);target=rows[2];
handlers.pointermove[0].fn({pointerId:1,clientX:0,clientY:0});
handlers.pointerup[0].fn();
assert.deepEqual([...queueSelected],["A","B","C"]);
assert.equal(queueSelectionAnchor,"A","drag does not move the range anchor");
let suppressed=false;
handlers.click[0].fn({detail:1,preventDefault(){},stopImmediatePropagation(){suppressed=true;}});
assert.equal(suppressed,true);
down({closest:selector=>selector==="button, input, label"?{}:rows[3]});
assert.deepEqual([...queueSelected],["A","B","C"],"enable/edit/reorder controls do not select");
assert.equal(rows[1]["aria-label"],"B, selected");
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_selection_controls_precede_tools_and_titles_include_scope(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        for refresh in ("refresh", "queue-refresh", "editor-refresh"):
            self.assertRegex(html, r'id="' + refresh + r'"[^>]*>[^<]*</button>\s*<span class="toolbar-separator" role="separator" aria-orientation="vertical"></span>')
        for count, first_tool in [
            ("dataset-selection-count", "archive"),
            ("queue-selection-count", "queue-hold-selected"),
            ("clip-selection-count", "add-files"),
        ]:
            self.assertLess(html.index(f'id="{count}"'), html.index(f'id="{first_tool}"'))
        self.assertEqual(html.count('class="selection-controls" role="group"'), 3)
        for title in ("Captions", "Masks", "Image Resize", "Crop editor", "Mask editor", "Duplicates", "Edit captions"):
            self.assertIn(f'datasetToolTitle("{title}",', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify dataset refresh")
    def test_refresh_is_first_and_editor_rescans_with_preview_invalidation(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        for toolbar, refresh in [
            ('<div class="toolbar">', "refresh"),
            ('<div class="toolbar queue-tools">', "queue-refresh"),
            ('<div class="editor-bar">', "editor-refresh"),
        ]:
            self.assertRegex(html, re.escape(toolbar) + r'\s*<button[^>]*id="' + refresh + '"')
        handler = html[html.index('$("editor-refresh").onclick ='):html.index('$("refresh").onclick =')]
        script = """
const assert = require("node:assert/strict");
let editorName="Demo", calls=0, fail=false;
const button={}, $=()=>button, messages=[], toast=message=>messages.push(message);
const datasetMediaRevisions=new Map();
const reloadEditor=async()=>{
  assert.equal(button.disabled,true);
  calls++;
  if(fail) throw Error("Rescan failed");
};
""" + handler + """
(async()=>{
  await button.onclick();
  assert.equal(calls,1);
  assert.equal(datasetMediaRevisions.get("Demo"),1);
  assert.equal(button.disabled,false);
  assert.equal(messages.pop(),"Dataset folder rescanned.");
  fail=true;
  await button.onclick();
  assert.equal(messages.pop(),"Rescan failed");
  assert.equal(button.disabled,false);
  assert.equal(datasetMediaRevisions.get("Demo"),2);
  editorName=null;
  await button.onclick();
  assert.equal(calls,2);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_resize_dialog_uses_current_status_and_restore(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        dialog = html[html.index("function openImageResize"):html.index('$("open-crop").onclick')]
        self.assertNotIn("crop-log", html)
        self.assertNotIn("showCropResults", html)
        self.assertIn('toolFeedbackHtml("crops", d.name', dialog)
        self.assertIn('.modal.face-crop .crop-face-only[hidden] { display: none; }', html)
        self.assertNotIn("crop-face-only", dialog)
        self.assertIn('$("crop-run").disabled = modalIsProcessing()', dialog)
        self.assertIn('id="crop-restore-resize"', dialog)
        self.assertIn('/resize-history', dialog)
        self.assertIn('/resize/restore', dialog)
        self.assertIn('Aspect ratio and crop are kept', dialog)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify dataset selection")
    def test_selection_gestures_scope_fallback_and_renames(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("function selectedDatasetShots("):html.index('$("clip-delete-selected").onclick')]
        script = """
const assert = require("node:assert/strict");
const editorName = "demo", clipSelected = new Set();
let clipSelectionAnchor = null;
const shots = ["a.jpg","b.jpg","c.jpg","d.jpg"].map((file) => ({file}));
const d = {shots}, datasetByName = () => d, isImageDataset = () => true;
const nodes = new Map(), rows = shots.map((shot, i) => ({dataset:{shot:String(i)},
  classList:{toggle(){}},setAttribute(){}}));
const $ = id => {
  if (!nodes.has(id)) nodes.set(id,{classList:{toggle(){}},addEventListener(){}});
  return nodes.get(id);
};
const document = {querySelectorAll:() => rows};
const bindPaintSelection = () => {};
""" + helpers + """
assert.deepEqual(selectedDatasetShots(), shots, "no selection means all");
selectDatasetItem(rows[0], {});
selectDatasetItem(rows[2], {});
assert.deepEqual([...clipSelected], ["c.jpg"], "ordinary clicks replace selection");
selectDatasetItem(rows[2], {});
assert.equal(clipSelected.size,0,"clicking the only selected image clears selection");
selectDatasetItem(rows[2], {});
selectDatasetItem(rows[0], {ctrlKey:true});
assert.deepEqual(selectedDatasetShots().map(s=>s.file), ["a.jpg","c.jpg"]);
selectDatasetItem(rows[0], {});
assert.deepEqual([...clipSelected],["c.jpg"],"other selected images stay selected");
selectDatasetItem(rows[0], {ctrlKey:true});
selectDatasetItem(rows[2], {metaKey:true});
assert.deepEqual([...clipSelected], ["a.jpg"]);
selectDatasetItem(rows[0], {});
selectDatasetItem(rows[2], {shiftKey:true});
assert.deepEqual([...clipSelected], ["a.jpg","b.jpg","c.jpg"]);
selectDatasetItem(rows[3], {ctrlKey:true});
selectDatasetItem(rows[2], {shiftKey:true,ctrlKey:true});
assert.equal(clipSelected.size,4,"Ctrl+Shift preserves earlier selection");
selectDatasetItem(rows[0], {shiftKey:true});
assert.deepEqual([...clipSelected], ["a.jpg","b.jpg","c.jpg","d.jpg"]);
assert.deepEqual(selectedDatasetShots(d,shots[1]),[shots[1]],"context tools override selection");
$("clip-select-all").onclick();
assert.equal(clipSelected.size,0);
assert.deepEqual(selectedDatasetShots(),shots);
$("clip-select-all").onclick();
assert.equal(clipSelected.size,4);
clipSelected.clear();
selectDatasetItem(rows[0], {});
renameDatasetSelection("a.jpg","a.png");
shots[0].file="a.png";
refreshClipSelection();
assert.deepEqual([...clipSelected],["a.png"]);
assert.equal($("clip-selection-count").textContent,"1/4 selected");
assert.equal($("clip-selection-count").title,"Tools apply to: 1 selected image");
assert.equal($("clip-select-all").textContent,"Clear selection");
assert.equal(clipSelectionAnchor,"a.png");
renameDatasetSelection("a.png",null);
assert.equal(clipSelected.size,0);
assert.equal(clipSelectionAnchor,null);
refreshClipSelection();
assert.equal($("clip-selection-count").textContent,"0/4 selected");
assert.equal($("clip-selection-count").title,"Tools apply to: all 4 images");
assert.equal(datasetToolTitle("Image Resize",d),"Image Resize — All 4 images");
clipSelected.add("b.jpg");
assert.equal(datasetToolTitle("Image Resize",d),"Image Resize — 1 image selected");
assert.equal(datasetToolTitle("Masks",d,shots[3]),"Masks — 1 image selected");
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_manual_crop_editor_has_fixed_ratios_restore_and_navigation(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        editor = html[html.index("function manualCropBox"):html.index("function openMasks")]
        self.assertIn('id="open-manual-crop"', html)
        self.assertIn('data-menu="manual-crop">Crop image', html)
        self.assertIn("openCropEditor(shot)", html)
        for ratio in ("3x4", "4x3", "1x1"):
            self.assertIn(f'data-crop-ratio="{ratio}"', editor)
        self.assertLess(editor.index('data-crop-ratio="3x4"'), editor.index('data-crop-ratio="1x1"'))
        self.assertLess(editor.index('data-crop-ratio="1x1"'), editor.index('data-crop-ratio="4x3"'))
        self.assertIn('id="ce-reset"', editor)
        self.assertIn('state.ratio = state.info.default_ratio', editor)
        self.assertIn('manualCropBox(state.info.width, state.info.height, state.ratio)', editor)
        self.assertNotIn('id="ce-size"', editor)
        self.assertNotIn('id="ce-ratio"', editor)
        self.assertIn('>Apply crop</button>', editor)
        self.assertIn('resizeManualCrop(state.drag.box', editor)
        self.assertIn('Crop applied to dataset (original shown here)', editor)
        self.assertEqual(editor.count('datasetMediaRevisions.set(d.name'), 3)
        self.assertNotIn('value="free"', editor)
        self.assertIn('id="ce-restore"', editor)
        self.assertIn('id="ce-prev"', editor)
        self.assertIn('id="ce-next"', editor)
        self.assertIn('state.dirty && !state.preview && !await save()', editor)
        self.assertIn('id="ce-auto-scope"', editor)
        self.assertIn('value="selected"', editor)
        self.assertIn('value="all"', editor)
        self.assertIn('id="ce-keep-original" type="checkbox"', editor)
        self.assertIn('/face-frames', editor)
        self.assertIn('stashPreview()', editor)
        self.assertIn('id="ce-apply-all"', editor)
        self.assertIn('`${endpoint()}/source?v=', editor)
        self.assertIn('_cropEditorCleanup', editor)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify crop geometry")
    def test_manual_crop_handles_preserve_ratio_and_stay_inside_image(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("function manualCropBox"):html.index("function openCropEditor")]
        checks = """
const assert = require("node:assert/strict");
"""
        checks += helpers + """
for (const ratio of ["3x4", "4x3", "1x1"]) {
  const [rw,rh] = {"3x4":[3,4],"4x3":[4,3],"1x1":[1,1]}[ratio];
  const box = manualCropBox(1200,1000,ratio,0.6);
  for (const handle of ["nw","ne","sw","se","n","s","w","e"]) {
    for (const point of [[-200,-200],[600,500],[2000,2000]]) {
      const [x1,y1,x2,y2] = resizeManualCrop(box,handle,point,[1200,1000],ratio);
      assert.equal((x2-x1)*rh,(y2-y1)*rw);
      assert.ok(x1>=0 && y1>=0 && x2<=1200 && y2<=1000 && x2>x1 && y2>y1);
    }
  }
}
assert.deepEqual(resizeManualCrop([300,100,900,900],"se",[600,500],[1200,1000],"3x4"),[300,100,600,500]);
assert.deepEqual(resizeManualCrop([300,100,900,900],"e",[600,500],[1200,1000],"3x4"),[300,300,600,700]);
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify image refresh URLs")
    def test_crop_revision_refreshes_images_masks_and_thumbnails(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("const datasetMediaRevisions"):html.index("let runTimer")]
        checks = 'const assert = require("node:assert/strict");\n' + helpers + """
assert.equal(mediaUrl("Test","one.png"),"/media/Test/one.png");
datasetMediaRevisions.set("Test",1);
assert.equal(mediaUrl("Test","one.png"),"/media/Test/one.png?v=1");
assert.equal(maskUrl("Test","one"),"/media/Test/mask/one?v=1");
assert.equal(revisedMediaUrl("/media/Test/one.png","Test"),mediaUrl("Test","one.png"));
datasetMediaRevisions.set("Test",2);
assert.equal(mediaUrl("Test","one.png"),"/media/Test/one.png?v=2");
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_image_menu_opens_face_crop_for_that_picture(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        menu = html[html.index("function showImageMenu("):html.index('$("grid").addEventListener("dblclick"')]
        self.assertIn('const menu = $("clip-menu");', menu)
        self.assertRegex(
            menu,
            r'data-menu="crop">Image Resize</button><hr><button type="button" data-menu="edit">Edit mask',
        )
        self.assertIn('if (picked.dataset.menu === "crop") { openImageResize(shot); return; }', menu)
        opener = html[html.index("function openImageResize("):html.index('$("open-crop").onclick')]
        self.assertIn('const target = shot && typeof shot.file === "string" ? shot : null;', opener)
        self.assertIn("${esc(target.file)}", opener)
        self.assertIn("keeping a separate pre-resize backup", opener)
        self.assertIn("if (target) body.file = target.file;", opener)
        self.assertIn(', "sheet")', opener)
        self.assertIn('$("open-crop").onclick = () => openImageResize();', html)
        self.assertRegex(
            html,
            r'id="open-manual-crop"[^>]*>Crop images</button>\s*<button class="tool-btn" id="open-crop"[^>]*>Image Resize</button>',
        )
        self.assertIn(".clip-menu { position: fixed; z-index: 9; min-width: 196px; background: #2b3038;", html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify dialog scroll")
    def test_opening_a_dialog_starts_at_the_top(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        opener = html[html.index("function openModal("):html.index("function closeModal(")]
        checks = """
const assert = require("node:assert/strict");
const card = {
  classList: { add() {}, remove() {} },
  removeAttribute() {},
  innerHTML: "",
  scrollTop: 278,
};
const modal = { hidden: true };
const $ = (id) => id === "modal-card" ? card : id === "modal" ? modal : null;
function closeNest() {}
function attachSettingHelp() {}
""" + opener + """
openModal("<h2>Face crop</h2>", "sheet");
assert.equal(card.scrollTop, 0);
assert.equal(modal.hidden, false);
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify automatic mask display")
    def test_generated_masks_show_single_target_or_entire_batch(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        refresh = html[html.index("async function refreshShotMasks("):html.index("function toolProgressMessage(")]
        make = html[html.index("async function makeMasks("):html.index("history.replaceState(")]
        checks = """
const assert = require("node:assert/strict");
let editorName = "test", requested, polled;
const shots = [{stem:"one",file:"one.png",w:100,h:100},{stem:"two",file:"two.png",w:100,h:100}];
const current = {name:"test",shots,images:2};
const nodes = new Map();
const document = {querySelector(selector) {
  if(!nodes.has(selector)) nodes.set(selector,{});
  return nodes.get(selector);
}};
const controls = {"editor-title":{}, "show-all-masks":{setAttribute(key,value){this[key]=value;}}};
const $ = id => controls[id];
const datasetByName = () => current;
let available = [];
const api = async (path,options) => {
  if(options) { requested = options.body; return {state:"running",dataset:"test"}; }
  return {masks:available.length,shots:shots.map(shot=>({...shot,has_mask:available.includes(shot.stem)}))};
};
const maskUrl = (dataset,stem) => `/mask/${stem}`;
const mediaUrl = (dataset,file) => `/media/${file}`;
const megapixels = () => "0.01";
const setModalToolProcessing = () => {};
const updateModalToolStatus = () => {};
const pollTool = (...args) => { polled=args; };
"""
        scope = html[html.index("function selectedDatasetShots("):html.index("function datasetToolScope(")]
        checks += "const clipSelected = new Set();\n" + scope + refresh + make + """
(async () => {
  await makeMasks(current,shots[0]);
  assert.equal(requested.file,"one.png");
  assert.deepEqual(polled[4],["one"]);
  await refreshShotMasks("test",polled[4]);
  assert.ok(!shots[0].show,"not displayed before its mask exists");
  available=["one","two"];
  await refreshShotMasks("test",polled[4]);
  assert.equal(shots[0].show,true);
  assert.ok(!shots[1].show,"single generation must not change other images");
  assert.ok(nodes.get('#grid .pic[data-shot="0"] .pic-face img').src.startsWith("/mask/one?v="));
  assert.equal(nodes.get('#grid .pic[data-shot="0"] [data-mask]').textContent,"Show picture");
  await makeMasks(current);
  assert.ok(!requested.file);
  assert.deepEqual(polled[4],["one","two"]);
  await refreshShotMasks("test",polled[4]);
  assert.ok(shots.every(shot=>shot.show));
  assert.equal(controls["show-all-masks"]["aria-pressed"],"true");
  clipSelected.add("two.png");
  await makeMasks(current);
  assert.deepEqual(requested.files,["two.png"]);
  assert.deepEqual(polled[4],["two"]);
  shots.forEach(shot=>{shot.show=false;});
  await refreshShotMasks("test");
  assert.ok(shots.every(shot=>!shot.show),"ordinary refresh preserves user display choices");
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('await refreshShotMasks(status.dataset, showMasks)', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify completion lifecycle")
    def test_tool_completion_closes_only_its_successful_unstopped_dialog(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("async function stopDatasetTool("):html.index("async function restoreToolActivity(")]
        checks = """
const assert = require("node:assert/strict");
const feedback = {dataset:{tool:"audio",dataset:"Test"},textContent:""};
let current = feedback, closed = 0, timer, toolTimer = null, editorName = "Other";
let status = {state:"running",dataset:"Test",message:"Working",done:0,total:1};
const card = {dataset:{}};
const $ = id => id === "modal-card" ? card : id === "modal-tool-status" ? current : null;
const api = async path => path.endsWith("/cancel") ? {...status,message:"Stopping"} : status;
const setModalToolProcessing = () => {}, updateModalToolStatus = () => {};
const toolProgressMessage = s => s.message, toolKindLabel = () => "Audio";
const setToolStatus = () => {}, toast = () => {}, log = () => {};
const refreshShotCaptions = async () => {}, refreshShotMasks = async () => {};
const loadShelf = async () => {}, reloadEditor = async () => {};
const closeModal = () => closed++;
const setInterval = fn => (timer=fn,1), clearInterval = () => {};
"""
        checks += helpers + """
(async () => {
  const settle = () => new Promise(resolve => setImmediate(resolve));
  pollTool("audio",status,"Test"); await settle();
  status = {...status,state:"done"}; await timer();
  assert.equal(closed,1,"success closes");
  closed=0; status={...status,state:"running"};
  pollTool("audio",status,"Test"); await settle();
  await stopDatasetTool("audio");
  assert.equal(closed,0,"active Stop stays open");
  status={...status,state:"done"}; await timer();
  assert.equal(closed,0,"cancelled completion stays open");
  await stopDatasetTool("audio");
  assert.equal(closed,1,"idle Stop closes");
  closed=0; status={...status,state:"error"};
  pollTool("audio",status,"Test"); await settle();
  assert.equal(closed,0,"errors stay open");
  status={...status,state:"running"};
  pollTool("audio",status,"Test"); await settle();
  current={dataset:{tool:"audio",dataset:"Test"}};
  status={...status,state:"done"}; await timer();
  assert.equal(closed,0,"replacement dialog stays open");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify processing dismissal")
    def test_processing_dialog_stop_cancels_without_closing_until_idle(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helpers = html[html.index("function toolFeedbackHtml("):html.index("function pollTool(")]
        close = html[html.index("function closeModal("):html.index("function renderSettings(")]
        checks = """
const assert = require("node:assert/strict");
const card = {dataset:{},innerHTML:"dialog",querySelectorAll:()=>[],classList:{remove(){}},removeAttribute(){}};
const feedback = {dataset:{tool:"audio",dataset:"test"},textContent:"Ready"};
const modal = {hidden:false};
const cancel = {disabled:false};
const $ = id => ({"modal-card":card,"audio-status":feedback,modal,"modal-close":cancel})[id] || null;
const esc = value => value;
const closeNest = () => {};
let fail = true, running = true, requests = [], errors = [];
const api = async (path,options) => {
  requests.push([path,options.body]);
  if(fail) throw Error("Cannot stop");
  return {state:running ? "running" : "done",dataset:"test",message:"Stopping"};
};
const toast = message => errors.push(message);
"""
        checks += helpers + close + """
(async () => {
  setModalToolProcessing("audio","test",true);
  closeModal();
  assert.equal(modal.hidden,false,"outside click/Escape must not close");
  assert.equal(cancel.disabled,true);
  setModalToolProcessing("masks","test",false);
  assert.equal(modalIsProcessing(),true);
  await stopDatasetTool("audio");
  assert.equal(modal.hidden,false,"failed cancellation must keep progress visible");
  assert.deepEqual(errors,["Cannot stop"]);
  assert.equal(feedback.textContent,"Cannot stop");
  fail = false;
  await stopDatasetTool("audio");
  assert.equal(modal.hidden,false,"active cancellation must keep the window open");
  assert.equal(feedback.dataset.stopRequested,"true");
  running = false;
  setModalToolProcessing("audio","test",false);
  await stopDatasetTool("audio");
  assert.equal(modal.hidden,true);
  assert.equal(modalIsProcessing(),false);
  assert.deepEqual(requests[1],["/api/datasets/jobs/audio/cancel",{allow_idle:true}]);
  modal.hidden = false;
  setModalToolProcessing("audio","test",true);
  setModalToolProcessing("audio","test",false);
  closeModal();
  assert.equal(modal.hidden,true,"finished jobs can be dismissed normally");
  modal.hidden = false; card.dataset.busy = "true";
  closeModal();
  assert.equal(modal.hidden,false,"clip editor's synchronous busy guard remains");
})().catch(error => {console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        for kind in ("audio", "captions", "masks"):
            self.assertIn(f'setModalToolProcessing("{kind}", d.name, true)', html)
            self.assertIn(f'setModalToolProcessing("{kind}", d.name, false)', html)
        self.assertIn('setModalToolProcessing(kind, status.dataset, status.state === "running")', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify browser navigation")
    def test_dataset_browser_back_forward_and_processing_guard(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        navigation = html[html.index('history.replaceState({ dataset: null }'):html.index("function closeImageLightbox(")]
        open_editor = html[html.index("async function openEditor("):html.index("async function loadShelf(")]
        checks = """
const assert = require("node:assert/strict");
let editorName = null, processing = false, notices = [];
const clipSelected = new Set();
let clipSelectionActive = false;
const elements = Object.fromEntries(["status-panel","view-editor","view-library","editor-title","grid"].map(id =>
  [id,{hidden:false,classList:{add(){},remove(){}}}]));
const $ = id => elements[id];
const modalIsProcessing = () => processing;
const closeModal = () => {};
const closeImageLightbox = () => {};
const renderCards = () => {};
const reloadEditor = async () => {};
const toast = text => notices.push(text);
let pop;
const window = {addEventListener:(type,handler) => { assert.equal(type,"popstate"); pop = handler; }};
let stack = [{}], index = 0;
const history = {
  get state(){return stack[index];},
  replaceState(state){stack[index]=state;},
  pushState(state){stack=stack.slice(0,index+1);stack.push(state);index++;},
  back(){if(index>0){index--;pop({state:stack[index]});}},
  forward(){if(index+1<stack.length){index++;pop({state:stack[index]});}}
};
"""
        checks += navigation + open_editor + """
(async () => {
  await openEditor("Audio");
  assert.equal(editorName,"Audio");
  assert.equal(stack.length,2);
  history.back();
  assert.equal(editorName,null);
  assert.equal($("view-library").hidden,false);
  history.forward();
  assert.equal(editorName,"Audio");
  assert.equal(stack.length,2);
  processing = true;
  history.back();
  assert.equal(editorName,"Audio");
  assert.equal(history.state.dataset,"Audio");
  assert.equal(notices.length,1);
  showLibrary();
  assert.equal(editorName,"Audio");
  processing = false;
  showLibrary();
  assert.equal(editorName,null);
  await openEditor("Audio");
  await openEditor("Audio");
  assert.equal(stack.length,2,"repeated opens do not add history entries");
})().catch(error => {console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify audio completion")
    def test_batch_fix_audio_closes_on_success_but_not_error_or_replacement(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        dialog = html[html.index("function openFixAudio("):html.index("function refreshClipSelection(")]
        poll = html[html.index("function pollTool("):html.index("async function restoreToolActivity(")]
        labels = html[html.index("function toolKindLabel("):html.index("function toolProgressMessage(")]
        run = html[html.index("async function runAudio("):html.index("function openTranscribe(")]
        checks = """
const assert = require("node:assert/strict");
let elements = {}, closed = 0, completion, toolTimer, editorName = "test";
let status = {state:"running",dataset:"test",done:0};
const $ = id => elements[id] || null;
const datasetByName = () => ({name:"test",shots:[]});
const isImageDataset = () => false;
const esc = value => value;
const openModal = () => {
  elements = Object.fromEntries(["modal-card","modal-close","audio-stop","audio-run","modal-tool-status","fix-review","fix-review-audio","fix-review-clip","fix-review-revert"].map(id =>
    [id,{dataset:{},classList:{add(){}}}]));
  elements["modal-tool-status"].dataset = {tool:"audio",dataset:"test"};
  elements["fix-review-audio"].pause = () => {};
  elements["fix-review-audio"].load = () => {};
  elements["fix-review-audio"].removeAttribute = () => {};
  elements["fix-review-clip"].value = "other";
};
const closeModal = () => { closed++; elements = {}; };
let task, backup = true;
const audioSelectionHtml = () => "";
const bindAudioSelection = () => () => ["clip","other"];
const audioBody = (value,stems) => ({task:value,stems});
const isVideoShot = () => false;
const mediaUrl = (dataset,file) => `/media/${dataset}/${file}`;
const api = async (path,options) => {
  if(path === "/api/datasets/test") return {shots:[
    {stem:"clip",file:"clip.wav",has_backup:true,can_revert:true},
    {stem:"other",file:backup?"other.wav":"other.mp3",has_backup:true,can_revert:backup}
  ]};
  if(path.endsWith("/audio") && !path.includes("/jobs/")) {
    task = options.body;
    return {state:"running",dataset:"test"};
  }
  return status;
};
const toolProgressMessage = () => "progress";
const setToolStatus = () => {};
const refreshShotCaptions = async () => {};
const loadShelf = async () => {};
const reloadEditor = async () => {};
const log = () => {};
const toast = () => {};
const setInterval = fn => { completion = fn; return 1; };
const clearInterval = () => {};
"""
        helpers = html[html.index("function toolFeedbackHtml("):html.index("function pollTool(")]
        checks += labels + helpers + poll + run + dialog + """
(async () => {
  openFixAudio();
  await $("audio-run").onclick();
  assert.equal($("audio-run").disabled,true);
  assert.equal($("modal-card").dataset.processing,"true");
  assert.equal($("modal-close").disabled,true);
  assert.equal($("modal-tool-status").textContent,"progress");
  assert.deepEqual(task,{task:"fix",stems:["clip","other"]});
  await completion();
  assert.equal(closed,0);
  status.state = "done";
  await completion();
  assert.equal(closed,1);
  status.state = "running";
  openFixAudio();
  await $("audio-run").onclick();
  openModal();
  status.state = "done";
  await completion();
  assert.equal(closed,1, "must not close a replacement dialog");
  status.state = "running";
  openFixAudio();
  await $("audio-run").onclick();
  status.state = "error";
  await completion();
  assert.equal(closed,1, "errors must stay visible");
  assert.equal($("audio-run").disabled,false);
  assert.equal($("modal-card").dataset.processing,undefined);
  assert.equal($("modal-tool-status").textContent,"progress");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify clip cleanup completion")
    def test_clip_fix_refreshes_working_copy_for_review_and_keeps_failures_open(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        edit = html[html.index("  const edit = async (tool, label) =>"):html.index("  const at = (event) =>")]
        checks = """
const assert = require("node:assert/strict");
const session = {id:"test"}, d = {name:"test"}, shot = {stem:"clip"};
const start = 0, end = 1;
let events = [], fail = "", message = "", applied;
const busy = async (label, work) => {
  events.push("busy");
  try { return await work(); } finally { events.push("ready"); }
};
const api = async path => {
  const action = path.split("/").pop();
  events.push(action);
  if (action === fail) throw Error("failed");
  return {media:"/cleaned.wav",peaks:[0.2],duration:1};
};
const waveCache = {delete(){ events.push("invalidate"); }};
const closeModal = () => events.push("close");
const reloadEditor = async () => events.push("reload");
const applySession = next => { applied=next; events.push("apply"); };
const toast = () => events.push("error");
const updateModalToolStatus = (_kind,_dataset,text) => { message=text; };
"""
        checks += edit + """
(async () => {
  await edit("fix","Fixing");
  assert.deepEqual(events,["busy","edit","ready","apply"]);
  assert.equal(applied.media,"/cleaned.wav");
  assert.deepEqual(applied.peaks,[0.2]);
  assert.match(message,/Audio cleanup complete.*Play to review.*OK to save.*Cancel to discard/);
  for (fail of ["edit"]) {
    events = [];
    await edit("fix","Fixing");
    assert.ok(!events.includes("close"));
    assert.equal(events.at(-1),"error");
  }
  fail = ""; events = [];
  await edit("trim","Trimming");
  assert.deepEqual(events,["busy","edit","ready","apply"]);
  assert.match(message,/Trim complete/);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify bulk clip deletion")
    def test_bulk_clip_delete_uses_shared_selection_and_one_confirmation(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        dialog = html[html.index("function datasetToolScope("):html.index('$("open-fix-audio").onclick')]
        click = html[html.index('$("grid").addEventListener("click", async (event) =>'):html.index("function readCaptionForm(")]
        script = r"""
const assert=require("node:assert/strict");
let elements={}, confirmation=true, confirmed=[], requests=[], messages=[], failed="", painted;
let playbackTimer, played=0, clipPlayStem="";
const listeners={};
const setTimeout=callback=>{playbackTimer=callback;return 1;}, clearTimeout=()=>{};
let shelf=0,reloaded=0,closed=0;
const editorName="Voice & audio";
let clipSelectionAnchor=null,clipPlayTimer=0;
const clipSelected=new Set();
const dataset={name:editorName,media:"audio",shots:[
  {stem:"one & two",file:"one & two.wav"},{stem:"three",file:"three.wav"},{stem:"keep",file:"keep.wav"},
]};
const $=id=>elements[id]||null, datasetByName=()=>dataset, isImageDataset=d=>d.media==="image";
const esc=String, captionTimers=new Map(), waveCache=new Map();
const makeNode=()=>({disabled:false,dataset:{},textContent:"",classList:{toggle(){}},setAttribute(){},
  addEventListener(type,handler){listeners[type]=handler;}});
elements=Object.fromEntries(["grid","open-transcribe","clip-selection-tools","clip-select-all",
  "clip-selection-count","clip-delete-selected","modal-card","modal-close"].map(id=>[id,makeNode()]));
const rows=dataset.shots.map((shot,index)=>Object.assign(makeNode(),{dataset:{shot:String(index)}}));
const document={querySelectorAll:()=>rows,querySelector:()=>({})};
const playClip=()=>{played++;};
const openModal=html=>{
  for(const match of html.matchAll(/id="([^"]+)"/g)) elements[match[1]]=makeNode();
};
const bindPaintSelection=(host,selector,isSelected,select,refresh)=>{painted={isSelected,select,refresh};};
const closeModal=()=>{closed++;}, stopClipPreview=()=>{};
const confirmAction=async(title,message)=>{confirmed.push(message);return confirmation;};
const api=async(path,options)=>{
  requests.push({path,options});
  if(decodeURIComponent(path.split("/").pop())===failed) throw Error("permission denied");
};
const loadShelf=async()=>{shelf++;}, reloadEditor=async()=>{reloaded++;};
const toast=message=>messages.push(message), log=message=>messages.push(message);
""" + dialog + click + r"""
(async()=>{
  refreshClipSelection();
  assert.equal($("clip-selection-tools").hidden,true);
  assert.equal($("clip-delete-selected").disabled,true);
  await listeners.click({preventDefault(){},target:{closest:selector=>selector===".pic[data-shot]" ? rows[0] : null}});
  assert.equal(clipSelected.has("one & two.wav"),true);
  await listeners.click({target:{closest:selector=>{
    if(selector===".pic[data-shot]" || selector===".clip") return rows[0];
    if(selector===".frame") return {};
    return null;
  }}});
  assert.equal(clipSelected.size,1,"playback must not alter selection");
  playbackTimer();
  assert.equal(played,1,"waveform still plays while selecting");
  painted.select(rows[1],true); painted.refresh();
  assert.equal($("clip-selection-count").textContent,"2/3 selected");
  confirmation=false;
  await $("clip-delete-selected").onclick();
  assert.equal(confirmed.length,1);
  assert.equal(requests.length,0);
  confirmation=true; confirmed=[];
  await $("clip-delete-selected").onclick();
  assert.equal(confirmed.length,1);
  assert.match(confirmed[0],/2 selected items.*captions, masks and saved originals/);
  assert.deepEqual(requests.map(({path})=>decodeURIComponent(path.split("/").pop())),["one & two","three"]);
  assert.ok(requests.every(({options})=>options.method==="DELETE"));
  assert.equal(shelf,1); assert.equal(reloaded,1); assert.equal(closed,1);
  assert.equal(clipSelected.size,0);
  assert.equal($("modal-card").dataset.busy,undefined);
  for (const media of ["image","video"]) {
    dataset.media=media; failed=""; requests=[];confirmed=[];
    clipSelected.clear();refreshClipSelection();
    assert.equal($("clip-selection-tools").hidden,true);
    await listeners.click({preventDefault(){},target:{closest:selector=>selector===".pic[data-shot]" ? rows[0] : null}});
    assert.equal(clipSelected.size,1);
    await $("clip-delete-selected").onclick();
    assert.equal(confirmed.length,1);
    assert.equal(requests.length,1);
    assert.equal(clipSelected.size,0);
  }
  requests=[];confirmed=[];failed="three";closed=1;
  $("clip-select-all").onclick();
  assert.equal($("clip-selection-count").textContent,"3/3 selected");
  $("clip-select-all").onclick();
  assert.equal($("clip-selection-count").textContent,"0/3 selected");
  $("clip-select-all").onclick();
  await $("clip-delete-selected").onclick();
  assert.equal(confirmed.length,1);assert.equal(requests.length,3);
  assert.equal(closed,1);
  assert.match($("clip-delete-status").textContent,/Deleted 2 of 3.*three.wav: permission denied/);
  assert.deepEqual([...clipSelected],["three.wav"]);
  assert.equal($("clip-delete-selected").disabled,false);
  assert.equal($("modal-close").disabled,false);
  assert.equal($("modal-card").dataset.busy,undefined);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('id="open-delete-clips"', html)
        self.assertIn('.clip-selection-tools[hidden] { display: none; }', html)
        self.assertNotIn('$("open-delete-clips").hidden = image;', html)
        self.assertIn('.pic.selected { background: #213750; border-color: #3c608b; }', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify popup progress")
    def test_dataset_tools_share_scoped_progress_footers(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        for name, end, kind in [
            ("openCaptions", "function showTextPreview", "captions"),
            ("openMasks", '$("open-audio").onclick', "masks"),
            ("openTranscribe", "function openAutoSplit", "audio"),
            ("openAutoSplit", "function audioSelectionHtml", "audio"),
            ("openVideo", "let benchToken", "audio"),
            ("openClipBench", "function datasetNameInvalid", "clip"),
        ]:
            dialog = html[html.index(f"function {name}("):html.index(end)]
            self.assertIn(f'toolFeedbackHtml("{kind}", d.name,', dialog)
            self.assertLess(dialog.index('class="modal-actions"' if name != "openClipBench" else 'id="bench-cancel"'), dialog.index("toolFeedbackHtml("))
        helpers = html[html.index("function toolFeedbackHtml("):html.index("function pollTool(")]
        checks = """
const assert = require("node:assert/strict");
const feedback = {dataset:{tool:"captions",dataset:"test"},textContent:"Ready"};
const $ = () => feedback;
const esc = value => value;
"""
        checks += helpers + """
updateModalToolStatus("audio","test","Wrong tool");
updateModalToolStatus("captions","other","Wrong dataset");
assert.equal(feedback.textContent,"Ready");
updateModalToolStatus("captions","test","Loading caption model…");
assert.equal(feedback.textContent,"Loading caption model…");
const markup = toolFeedbackHtml("audio","test","Ready");
assert.ok(markup.includes('role="status" aria-live="polite"'));
assert.ok(markup.includes('data-tool="audio"'));
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify video fitting")
    def test_video_preview_fits_large_landscape_and_portrait_clips(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        helper = html[html.index("function fitVideoPreview("):html.index('$("pic-lightbox-video").onloadedmetadata')]
        checks = """
const assert = require("node:assert/strict");
const video = {hidden:false,videoWidth:3840,videoHeight:2160,style:{}};
const $ = () => video;
const window = {innerWidth:1920,innerHeight:1080};
"""
        checks += helper + """
fitVideoPreview();
assert.ok(parseFloat(video.style.width) <= 1398);
assert.ok(parseFloat(video.style.height) < 972);
video.videoWidth = 1080; video.videoHeight = 3840;
fitVideoPreview();
assert.ok(parseFloat(video.style.height) <= 970);
assert.ok(parseFloat(video.style.width) < 1920);
window.innerWidth = 400; window.innerHeight = 600;
fitVideoPreview();
assert.ok(parseFloat(video.style.width) <= 350);
assert.ok(parseFloat(video.style.height) <= 538);
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_clip_editor_blocks_dismissal_while_busy_and_stops_playback(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        self.assertIn('if ($("modal-card").dataset.busy === "true") return;', html)
        self.assertIn('playing.onpause = null;', html)
        self.assertIn('card.dataset.busy = "true"', html)
        self.assertIn('delete card.dataset.busy', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify playback cleanup")
    def test_clip_playback_callbacks_stop_when_modal_closes_or_is_replaced(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        modal = html[html.index("function openModal("):html.index("function renderSettings(")]
        bench = html[html.index("let benchToken ="):html.index("function datasetNameInvalid(")]
        script = r"""
const assert = require("node:assert/strict");
const nodes = new Map(), frames = new Map();
let frameId = 0, paints = 0, pendingPlay = null;
const requests = [];
const $ = id => nodes.get(id) || null;
const context = {fillRect(){},strokeRect(){}};
const makeNode = () => ({
  dataset:{}, classList:{add(){},remove(){}}, textContent:"", value:"", disabled:false,
  setAttribute(){},removeAttribute(){},querySelectorAll(){return []},addEventListener(){},
  width:900,height:140,getContext:()=>context,
});
const card = makeNode();
let childIds = [];
Object.defineProperty(card,"innerHTML",{set(html){
  childIds.forEach(id=>nodes.delete(id));
  childIds = [...html.matchAll(/id="([^"]+)"/g)].map(match=>match[1]);
  childIds.forEach(id=>nodes.set(id,makeNode()));
  const audio = $("bench-audio");
  if (audio) Object.assign(audio,{
    paused:true,ended:false,currentTime:0,load(){},
    pause(){this.paused=true; if(this.onpause)this.onpause();},
    play(){this.paused=false; if(this.onplay)this.onplay(); return pendingPlay || Promise.resolve();},
  });
}});
nodes.set("modal-card",card); nodes.set("modal",{hidden:true});
const document = {activeElement:null};
const editorName="Voice", datasetByName=()=>({name:"Voice"}), isVideoShot=()=>false;
const esc=String, clock=value=>String(value), closeNest=()=>{}, attachSettingHelp=()=>{};
const toolFeedbackHtml=()=>"", updateModalToolStatus=()=>{}, drawWave=()=>{paints++;};
const waveCache=new Map(), reloadEditor=async()=>{};
const toast=message=>{throw Error(message);};
const api=async(path,options)=>{
  requests.push({path,options});
  return path.endsWith("/edit")
    ? {id:"session",duration:4,peaks:[0.2],media:"/cleaned.wav",can_revert:true}
    : {id:"session",duration:5,peaks:[0.5],media:"/audio.wav",can_revert:false};
};
const requestAnimationFrame=callback=>{const id=++frameId;frames.set(id,callback);return id;};
const cancelAnimationFrame=id=>frames.delete(id);
const performance={now:()=>1000};
""" + modal + bench + r"""
(async()=>{
  for (const keep of [false,true]) {
    requests.length=0;
    await openClipBench({stem:"one",file:"one.wav"});
    const audio=$("bench-audio");
    const before=paints;
    await $("bench-fix").onclick();
    assert.equal($("bench-audio"),audio);
    assert.equal($("modal").hidden,false);
    assert.equal(audio.src,"/cleaned.wav");
    assert.equal($("bench-duration").textContent,"Duration: 4");
    assert.equal($("bench-revert").disabled,false);
    assert.ok(paints>before);
    assert.ok(!requests.some(({path})=>path.endsWith("/commit")));
    await $("bench-play").onclick();
    assert.equal(audio.paused,false);
    await $(keep ? "bench-ok" : "bench-cancel").onclick();
    assert.ok(requests.at(-1).path.endsWith(keep ? "/commit" : "/discard"));
    assert.equal($("modal").hidden,true);
    assert.equal(frames.size,0);
  }
  for (const replace of [false,true]) {
    await openClipBench({stem:"one",file:"one.wav"});
    const audio=$("bench-audio");
    await $("bench-play").onclick();
    assert.ok(frames.size);
    const queued=[...frames.values()][0], latePause=audio.onpause;
    if(replace) openModal('<h2>Auto-Split</h2><span id="new-dialog">Ready</span>',"sheet");
    else closeModal();
    assert.equal(frames.size,0);
    assert.equal(audio.onplay,null);
    assert.equal(audio.onpause,null);
    assert.equal(audio.paused,true);
    assert.equal(card._clipBenchCleanup,undefined);
    const before=paints;
    queued(); latePause();
    assert.equal(paints,before);
    assert.equal(frames.size,0);
  }
  let resolvePlay;
  pendingPlay=new Promise(resolve=>{resolvePlay=resolve;});
  await openClipBench({stem:"two",file:"two.wav"});
  const play=$("bench-play").onclick();
  closeModal();
  const before=paints;
  resolvePlay(); await play;
  assert.equal(paints,before);
  assert.equal(frames.size,0);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_audio_toolbar_and_split_use_shared_dialog_and_selection(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        for name in ("open-fix-audio", "open-split", "open-transcribe"):
            self.assertIn(f'id="{name}"', html)
        self.assertIn('$("open-transcribe").textContent = "Transcribe all"', html)
        self.assertIn('body.archive_sources = true', html)
        self.assertIn('id="split-minimax"', html)
        self.assertIn('body.minimax = Boolean($("split-minimax")?.checked)', html)
        self.assertIn('"split-min": "5.2", "split-max": "5.2"', html)
        self.assertIn('splitSettingsBeforeMinimax[id]', html)
        self.assertIn('Keeps complete words, preferring sentence and pause boundaries.', html)
        self.assertNotIn('Uses fixed overlapping windows', html)
        self.assertIn('bindPaintSelection(host, "[data-audio-stem]"', html)
        self.assertIn('id="bench-fix"', html)
        self.assertNotIn('id="bench-denoise"', html)
        dialog = html[html.index("function openFixAudio("):html.index('$("open-fix-audio").onclick')]
        self.assertIn('toolFeedbackHtml("audio", d.name,', dialog)
        self.assertLess(dialog.index('class="modal-actions"'), dialog.index('toolFeedbackHtml('))
        self.assertNotIn('openFixAudio(shot.stem)', html)
        self.assertNotIn('command("Fix audio...", "fix")', html)
        self.assertIn('id="fix-review-audio" controls', html)
        self.assertIn('id="fix-review-revert"', html)
        self.assertIn('reviewPlayer.pause();', html)
        self.assertIn('command("Revert To Original", "revert", !shot.can_revert)', html)
        self.assertIn('$("bench-revert").disabled = !session.can_revert;', html)
        self.assertIn('command("Edit", "trim")', html)
        self.assertNotIn('command("Trim...", "trim")', html)
        self.assertIn('.tool-feedback { border-top: 1px solid var(--line);', html)

    def test_audio_and_video_thumbnails_use_widescreen_frames(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('.pic.clip .frame { height: auto; aspect-ratio: 16 / 9; }', html)
        self.assertNotIn('media-thumb', html)
        self.assertIn('width="448" height="252"', html)
        self.assertIn('d.preview_video', html)
        self.assertIn('videoThumbnailUrl(d.name, shot.file)', html)
        self.assertIn('data-video-expand', html)
        self.assertIn('id="pic-lightbox-video" controls', html)
        self.assertIn('data-extract="${i}">Extract audio</button>', html)
        self.assertIn('await runAudio("extract", [shot.stem]);', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate menu dismissal")
    def test_outside_menu_dismissal_runs_before_selection_handlers(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        handler = html[html.index("function dismissOutsideMenus("):html.index("function placeMenu(")]
        checks = """
const assert = require("node:assert/strict");
const hidden = [];
const hideDatasetMenu = () => hidden.push("dataset");
const hideJobMenu = () => hidden.push("job");
const hideClipMenu = () => hidden.push("clip");
const listeners = [];
const document = {addEventListener(type, fn, capture) { listeners.push({type, fn, capture}); }};
"""
        checks += handler + """
assert.deepEqual(listeners.map(({type, capture}) => [type, capture]), [["pointerdown", true], ["click", true]]);
for (const listener of listeners) {
  hidden.length = 0;
  listener.fn({target:{closest: () => null}});
  assert.deepEqual(hidden, ["dataset", "job", "clip"]);
  for (const menu of ["dataset", "job", "clip"]) {
    hidden.length = 0;
    listener.fn({target:{closest: selector => selector === `#${menu}-menu`}});
    assert.ok(!hidden.includes(menu));
  }
}
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_duplicates_use_compact_grid_and_nonselectable_keep_cards(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        dialog = html[html.index("async function openDuplicates("):html.index('$("open-dupes").onclick')]
        self.assertIn('<div class="dupe-card dupe-keep">${image(group.keep.file)}</div>', dialog)
        self.assertIn('class="dupe-copies"', dialog)
        self.assertIn('bindPaintSelection(host, "[data-dupe]"', dialog)
        self.assertLess(dialog.index('id="dupe-list"'), dialog.index('id="dupe-select-all"'))
        self.assertIn('group.copies.forEach((copy) => picked.add(copy.file))', dialog)
        self.assertIn('button.setAttribute("aria-pressed", String(value))', dialog)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate caption previews")
    def test_text_preview_renders_only_new_caption_with_safe_highlights(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        helper = html[html.index("function showTextPreview("):html.index("async function previewText(")]
        checks = r"""
const assert = require("node:assert/strict");
const host = {};
const $ = () => host;
const esc = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
"""
        checks += helper + r"""
showTextPreview({changed:1,samples:[{file:"test.txt",before:"original phrase",after:"The photo",
  segments:[{text:"The ",changed:false},{text:"photo <script>",changed:true}]}]});
assert.ok(host.innerHTML.includes('The <strong>photo &lt;script&gt;</strong>'));
assert.ok(!host.innerHTML.includes("original phrase"));
assert.equal((host.innerHTML.match(/caption-preview/g) || []).length, 1);
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate context menu handling")
    def test_context_menu_default_is_suppressed_without_stopping_app_handlers(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        handler = 'document.addEventListener("contextmenu", (event) => event.preventDefault());'
        self.assertIn(handler, html)
        checks = """
const assert = require("node:assert/strict");
let listener;
const document = {addEventListener(type, fn) { assert.equal(type, "contextmenu"); listener = fn; }};
"""
        checks += handler + """
let prevented = false;
let stopped = false;
listener({preventDefault() { prevented = true; }, stopPropagation() { stopped = true; }});
assert.equal(prevented, true);
assert.equal(stopped, false);
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_job_mask_and_settings_help_are_in_the_shared_template(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        training = html[html.index('${disclosure("training", "Training"'):html.index('${sampling || family')]
        self.assertIn('id="job-masked"', training)
        self.assertIn("> Use mask</label>", training)
        self.assertNotIn('${disclosure("masks"', html)
        self.assertIn('if (kind === "job" || kind === "settings") attachSettingHelp', html)
        self.assertIn('trigger.setAttribute("aria-describedby", popup.id)', html)
        self.assertIn('trigger.addEventListener("focus", showHelp)', html)
        self.assertNotIn('input.addEventListener("focus", showHelp)', html)
        self.assertIn("align-self: flex-start; justify-self: start", html)
        self.assertNotIn('id="caption-keyword"', html)
        self.assertNotIn('id="tb-tracker"', html)
        self.assertNotIn('id="tb-stream"', html)
        self.assertIn('Updates Musubi using git pull.', html)
        self.assertIn('Updates sd-scripts using git pull.', html)
        self.assertIn('Downloads the musubi-tuner trainer.', html)
        self.assertIn('Downloads the sd-scripts trainer.', html)
        self.assertIn('Musubi not found. Browse to an existing trainer and Save, or choose Auto-Download.', html)
        self.assertIn('sd-scripts not found. Browse to an existing trainer and Save, or choose Auto-Download.', html)
        self.assertIn('if (missingTrainers.length) setToolStatus(', html)
        self.assertNotIn('First launch clones this', html)
        self.assertIn('el.closest("label.field")?.childNodes[0]?.textContent', html)

    def test_mask_dialog_and_image_context_menu_support_single_and_batch(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Mask areas that should be the focus of training.", html)
        mask_dialog = html[html.index("function openMasks(shot = null)"):html.index('$("open-audio").onclick')]
        self.assertIn('datasetToolTitle("Masks", d, shot)', mask_dialog)
        self.assertIn('function openMasks(shot = null)', html)
        self.assertIn('overwrite: shot ? true : Boolean(d.overwrite)', html)
        self.assertIn('files: targets.map((item) => item.file)', html)
        self.assertIn('shot ? "" : `<button class="tool-btn" id="mask-clear-all"', html)
        self.assertIn('await nestConfirm("Clear masks"', html)
        self.assertIn('function showImageMenu(event, shot)', html)
        self.assertIn('>Clear mask</button>', html)
        self.assertIn('>Create mask</button>', html)

    def test_single_caption_requires_start_and_ignores_batch_overwrite_preference(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        recap = html[html.index("    if (recap) {"):html.index('    const editClip =', html.index("    if (recap) {"))]
        self.assertIn("openCaptions(shot.stem);", recap)
        self.assertNotIn("runCaptions(", recap)
        self.assertIn('${shot ? "" : `<label class="check"><input id="cap-overwrite"', html)
        self.assertIn('overwrite: $("cap-overwrite") ? $("cap-overwrite").checked : captionSettings.overwrite', html)
        self.assertIn("runCaptions(shot ? false : !captionSettings.overwrite", html)
        self.assertIn("only_missing: shot ? false : !captionSettings.overwrite", html)

    def test_caption_dialog_keeps_help_compact(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("Leave this off to caption only the pictures without one", html)
        self.assertNotIn("caption-model-hint", html)
        self.assertIn("if (previous && previous !== captionerId)", html)
        self.assertGreaterEqual(html.count('"/api/captioners/unload"'), 2)
        self.assertIn('Max tokens <span class="field-help">(How long a caption may be.)</span>', html)
        self.assertNotIn('<p class="hint">How long a caption may be.</p>', html)
        self.assertEqual(html.count('$("modal-card").classList.add("dataset-tool");'), 5)
        self.assertIn('Background weight<strong class="field-value" id="mask-floor-label">', html)
        self.assertIn('.modal.dataset-tool .field-help { color: var(--muted); font-size: 11px; font-weight: 400; }', html)

    def test_caption_and_mask_dialogs_keep_global_status_and_explicit_stop(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="cap-status"', html)
        self.assertNotIn('id="mask-status"', html)
        for kind, prefix in (("captions", "cap"), ("masks", "mask")):
            self.assertIn(f'$("{prefix}-stop").onclick = () => stopDatasetTool("{kind}")', html)
        self.assertIn('setToolStatus(activity, "running")', html)
        self.assertIn('setToolStatus(activity, "error")', html)
        self.assertIn('class="activity-bar"', html)
        self.assertIn("async function restoreToolActivity()", html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate activity reporting")
    def test_activity_survives_navigation_and_reconnects_running_tools(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        status = html[html.index("function setToolStatus("):html.index("async function refreshShotCaptions(")]
        poll = html[html.index("function toolKindLabel("):html.index("async function runCaptions(")]
        checks = r"""
const assert = require("node:assert/strict");
const elements = {
  "tool-status": {textContent: "Ready"},
  "activity-bar": {dataset: {}},
  "activity-toggle": {setAttribute(name, value) { this[name] = value; }},
  "log-grip": {},
  "log": {scrollHeight: 1},
  "activity-history": {hidden: true, children: [], scrollHeight: 1,
    appendChild(entry) { this.children.push(entry); },
    get firstElementChild() { return {remove: () => this.children.shift()}; }},
};
const $ = id => elements[id] || null;
const document = {createElement: () => ({})};
let toolTimer = null, timer, editorName = "Other", refreshed = 0;
const setInterval = fn => { timer = fn; return 1; };
const clearInterval = () => {};
const refreshShotCaptions = async () => { refreshed++; };
const refreshShotMasks = async () => { refreshed++; };
const reloadEditor = async () => { refreshed++; };
const loadShelf = async () => {};
const toast = () => {};
const messages = [];
const log = message => messages.push(message);
const running = {state: "running", dataset: "Ada", message: "Preparing Florence", done: 0, total: 2};
let caption = running;
const api = async path => path.endsWith("captions") ? caption : {state: "idle"};
"""
        checks += status + poll + r"""
(async () => {
  await restoreToolActivity();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(elements["activity-bar"].dataset.state, "running");
  assert.equal(elements["tool-status"].textContent, "Ada · Captions · Preparing Florence (0 of 2)");
  assert.equal(refreshed, 0);
  const count = messages.length;
  await timer();
  assert.equal(messages.length, count);
  caption = {state: "done", dataset: "Ada", message: "Captioned 2 pictures with Florence."};
  await timer();
  assert.match(elements["tool-status"].textContent, /Captioned 2 pictures/);
  assert.equal(elements["activity-bar"].dataset.state, "idle");
  assert.equal(refreshed, 0);
  elements["activity-toggle"].onclick();
  assert.equal(elements["activity-history"].hidden, false);
  assert.equal(elements["activity-toggle"]["aria-expanded"], "true");
  caption = {state: "error", dataset: "Ada", message: "Model failed"};
  pollTool("captions", caption, "Ada");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(elements["activity-bar"].dataset.state, "error");
  assert.match(messages.at(-1), /ERROR · .*Model failed/);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_status_panel_combines_run_status_and_foldable_logs(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        panel = html[html.index('<footer class="status-panel"'):html.index("</footer>")]
        self.assertIn('id="run-card"', panel)
        self.assertIn('id="log"', panel)
        self.assertIn('id="log-grip"', panel)
        self.assertIn('.activity-toggle[aria-expanded="true"]::after', html)
        self.assertEqual(html.count('id="log"'), 1)
        self.assertIn('$("status-panel").classList.add("compact")', html)
        self.assertIn('$("status-panel").classList.remove("compact")', html)
        self.assertIn('.status-panel.compact .run-card { display: none; }', html)
        self.assertIn('inset: 0 0 var(--status-panel-height, 34px)', html)
        self.assertIn('statusPanelObserver.observe($("status-panel"))', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate setting help")
    def test_setting_help_covers_visible_setting_names(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        help_map = html[html.index("const SETTING_HELP ="):html.index("function attachSettingHelp(")]
        checks = """
const assert = require("node:assert/strict");
for (const name of ["Model", "Network", "Network dim", "Network alpha", "Optimizer", "Training steps",
  "Learning rate", "Use mask", "Timestep sampling", "Weighting scheme", "Discrete flow shift",
  "Resolution", "Batch size", "Grad accumulation", "Data loader workers", "Blocks to swap",
  "LTX mode", "Sample prompts", "Trainers root", "Musubi", "sd-scripts", "Hugging Face token",
  "ComfyUI models path", "Preferred preset", "Quantize BF16 transformer to ConvRot INT8",
  "Prune BF16 transformer AdaLN", "MiniMax guidance loss (recommended)",
  "Text encoder blocks to swap", "Swap ring buffers"]) {
  assert.ok(SETTING_HELP[name], `Missing help for ${name}`);
  assert.ok(SETTING_HELP[name].length <= 220, `Help is too long for ${name}`);
}
"""
        result = subprocess.run(["node"], input=help_map + checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate dataset labels")
    def test_imported_dataset_names_and_empty_labels(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        script = html.read_text(encoding="utf-8")
        helpers = "\n".join(
            script[script.index(f"function {name}("):script.index(f"function {following}(")]
            for name, following in (
                ("datasetNameInvalid", "openCreateDataset"),
                ("datasetJobName", "syncEditorTools"),
            )
        )
        checks = r"""
const assert = require("node:assert/strict");
const SUFFIX = {sdxl: "SDXL"};
const familyOf = () => "SDXL";
assert.equal(datasetNameInvalid("Images été (v2)", true), false);
for (const name of ["../escape", ".hidden", "a/b", "a\\\\b", "bad\\nname"]) {
  assert.equal(datasetNameInvalid(name, true), true);
}
assert.equal(countLabel({empty: true, media: "image"}), "Empty");
assert.equal(countLabel({empty: false, media: "audio", audio: 2}), "2 clips");
assert.match(datasetJobName("Images été (v2)", "sdxl"), /^[A-Za-z0-9_-]+$/);
assert.equal(datasetJobName("Ada", "sdxl"), "Ada_SDXL");
"""
        result = subprocess.run(
            ["node"], input=helpers + checks, text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate checkpoint selection")
    def test_ema_row_selection_and_merge_payload(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        script = html.read_text(encoding="utf-8")
        dialog = (
            script[script.index("function bindPaintSelection("):script.index("function openSendToComfy(")]
            + script[script.index("function openEmaDialog("):script.index("async function openEmaMergeSelected(")]
        )
        checks = """
const assert = require("node:assert/strict");
const files = ["run-step100.safetensors", "run-step200.safetensors", "run-step300.safetensors", "run-step400.safetensors"];
const rows = files.map(file => ({
  dataset: {file}, selected: "true",
  getAttribute() { return this.selected; },
  setAttribute(_name, value) { this.selected = value; },
  focus() {},
  setPointerCapture() {},
  closest() { return this; },
}));
const handlers = {};
const list = {querySelectorAll: () => rows, setPointerCapture() {}, contains: row => rows.includes(row),
  addEventListener(name, callback) { handlers[name] = callback; }};
const card = {
  querySelector: () => list,
  querySelectorAll: () => rows.filter(row => row.selected === "true"),
};
const elements = {"modal-card": card, "merge-run": {}, "ema-cancel": {},
  "ema-comfy": {checked: false}, "ema-select-all": {}, "ema-file-count": {}};
const $ = id => elements[id];
const esc = value => String(value);
let markup = "", target = null, closed = false;
const messages = [], requests = [];
const openModal = html => { markup = html; };
const closeModal = () => { closed = true; };
const toast = message => messages.push(message);
const log = message => messages.push(message);
const document = {
  elementFromPoint: () => target && {closest: () => target},
  querySelectorAll: selector => [{value: selector.includes("ema-mode") ? "beta" : "balanced"}],
};
const api = async (_url, options) => { requests.push(options.body); return {file: "merged.safetensors"}; };
const count = () => rows.filter(row => row.selected === "true").length;
const down = index => handlers.pointerdown({target: rows[index], pointerType: "mouse", button: 0, pointerId: 1, preventDefault() {}});
const move = index => { target = rows[index]; handlers.pointermove({pointerId: 1, clientX: 0, clientY: 0}); };
(async () => {
  openEmaDialog(["run"], files);
  assert.ok(!markup.includes('name="ema-file"'));
  assert.equal(count(), 4);
  down(0); move(2); move(0); handlers.pointerup();
  assert.equal(count(), 1, "drag deselect paints skipped rows without toggling on retrace");
  let suppressed = false;
  handlers.click({detail: 1, preventDefault() {}, stopImmediatePropagation() { suppressed = true; }});
  assert.equal(suppressed, true);
  assert.equal(count(), 1, "pointer click does not double-toggle");
  move(3);
  assert.equal(count(), 1, "release ends painting");
  rows[0].onclick({detail: 0});
  assert.equal(count(), 2, "keyboard activation toggles");
  elements["ema-select-all"].onclick();
  assert.equal(count(), 4);
  elements["ema-select-all"].onclick();
  await elements["merge-run"].onclick();
  assert.equal(requests.length, 0, "empty selection cannot merge");
  down(1); move(2); handlers.pointercancel();
  assert.equal(count(), 2);
  await elements["merge-run"].onclick();
  assert.deepEqual(requests[0].files, files.slice(1, 3));
  assert.equal(closed, true);
  openEmaDialog(["run", "other"]);
  await elements["merge-run"].onclick();
  assert.equal(requests.length, 3);
  assert.ok(requests.slice(1).every(body => !("files" in body)), "batch payload remains unchanged");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node"], input=dialog + checks, text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate JavaScript readiness")
    def test_only_complete_verified_models_are_available_for_new_jobs(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        script = html.read_text(encoding="utf-8")
        helpers = "\n".join(
            script[script.index(f"function {name}("):script.index(f"function {following}(")]
            for name, following in (
                ("enabledModelIds", "modelPicker"),
                ("modelPicker", "datasetThumbHtml"),
                ("modelState", "refreshModelStatuses"),
            )
        )
        checks = """
const assert = require("node:assert/strict");
const NAMES = {ready: "Ready model", partial: "Partial model", missing: "Missing model", unknown: "Unknown model"};
const modelCatalog = Object.fromEntries(["ready", "partial", "missing"].map(id =>
  [id, [{key: "dit"}, {key: "vae"}, {key: "text_encoder"}]]));
const modelPaths = Object.fromEntries(Object.keys(NAMES).map(id =>
  [id, {dit: "/model", vae: "/vae", text_encoder: "/encoder"}]));
const pathFound = {
  ready: {dit: true, vae: true, text_encoder: true},
  partial: {vae: true, text_encoder: true},
  missing: {dit: false, vae: false, text_encoder: false},
  unknown: {dit: true, vae: true, text_encoder: true},
};
const esc = value => String(value);
assert.deepEqual(enabledModelIds(), ["ready"]);
assert.equal(modelState("partial"), "Partial (2/3)");
assert.equal(modelState("missing"), "Not configured");
assert.equal(modelState("unknown"), "Not configured");
assert.ok(!modelPicker("ready").includes('value="partial"'));
assert.ok(modelPicker("partial", true).includes('value="partial"'));
assert.ok(modelPicker("partial", true, true).includes("disabled"));
modelPaths.ready.dit = "";
assert.deepEqual(enabledModelIds(), []);
assert.ok(modelPicker("").includes("No ready models"));
"""
        result = subprocess.run(
            ["node"], input=helpers + checks, text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate JavaScript defaults")
    def test_builtin_model_defaults(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        parser = _Scripts()
        parser.feed(html.read_text(encoding="utf-8"))
        declarations = parser.scripts[0].split("let modelCatalog =", 1)[0]
        checks = """
const assert = require("node:assert/strict");
for (const [family, profiles] of Object.entries(PRESETS)) {
  for (const profile of profiles) {
    assert.equal(profile.dim, family === "MiniMax" ? 16 : 8);
    assert.equal(profile.alpha, family === "MiniMax" ? 16 : 8);
    assert.equal(profile.compile, false);
  }
}
for (const profile of PRESETS["FLUX.2"]) assert.equal(profile.sampling, "flux2_shift");
for (const profile of PRESETS.Krea2) assert.equal(profile.sampling, "krea2_shift");
assert.equal(PRESETS.MiniMax[0].sampling, "uniform");
assert.equal(PRESETS.MiniMax[0].shift, 1);
assert.equal(PRESETS.MiniMax[0].blocks, 48);
assert.equal(PRESETS.MiniMax[0].minimaxGuidance, true);
assert.equal(PRESETS.MiniMax[0].minimaxTextSwap, 50);
assert.equal(PRESETS.Wan[0].sampling, "shift");
assert.equal(PRESETS.Wan[0].shift, 3);
assert.equal(PRESETS["Z-Image"][0].shift, 2);
assert.equal(PRESETS["Qwen-Image"][0].lr, "5e-5");
assert.equal(PRESETS["Qwen-Image"][0].sampling, "qwen_shift");
assert.equal(PRESETS.SDXL[0].lr, "1e-4");
assert.equal(PRESETS.SDXL[0].fp8, false);
assert.equal(PRESETS["MOSS-Image"][0].sampling, "sigma");
assert.equal(PRESETS["MOSS-Image"][0].weighting, "logit_normal");
assert.equal(PRESETS["MOSS-Image"][0].shift, 1);
"""
        result = subprocess.run(
            ["node"], input=declarations + checks, text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate JavaScript presets")
    def test_minimax_saved_options_and_legacy_defaults(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text(encoding="utf-8")
        preset = html[html.index("function preset("):html.index('const KLEIN =')]
        reader = html[html.index("function presetFromSaved("):html.index("function bindDatasetPicker(")]
        checks = """
const assert = require("node:assert/strict");
const legacy = presetFromSaved({name: "old", values: {}});
assert.equal(legacy.minimaxGuidance, false);
assert.equal(legacy.minimaxTextSwap, 0);
assert.equal(legacy.minimaxRing, 2);
const saved = presetFromSaved({name: "new", values: {
  minimax_guidance_loss: "1", minimax_text_encoder_blocks_to_swap: "50",
  minimax_block_swap_ring_size: "1", minimax_convrot_int8: "1", minimax_prune_adaln: "1",
}});
assert.equal(saved.minimaxGuidance, true);
assert.equal(saved.minimaxTextSwap, 50);
assert.equal(saved.minimaxRing, 1);
assert.equal(saved.minimaxInt8, true);
assert.equal(saved.minimaxPrune, true);
"""
        result = subprocess.run(["node"], input=preset + reader + checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_ui_does_not_use_native_browser_dialogs(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        parser = _Scripts()
        parser.feed(html.read_text(encoding="utf-8"))
        self.assertTrue(parser.scripts)
        for script in parser.scripts:
            self.assertIsNone(re.search(r"\b(?:window\.)?(?:alert|confirm|prompt)\s*\(", script))

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to check JavaScript syntax")
    def test_inline_scripts_parse(self) -> None:
        html = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html"
        parser = _Scripts()
        parser.feed(html.read_text(encoding="utf-8"))
        self.assertTrue(parser.scripts)
        for script in parser.scripts:
            result = subprocess.run(
                ["node", "--check"], input=script, text=True, capture_output=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
