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
        self.assertNotIn('First launch clones this', html)
        self.assertIn('el.closest("label.field")?.childNodes[0]?.textContent', html)

    def test_mask_dialog_and_image_context_menu_support_single_and_batch(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Mask areas that should be the focus of training.", html)
        mask_dialog = html[html.index("function openMasks(shot = null)"):html.index('$("open-audio").onclick')]
        self.assertIn('<p class="note">Mask areas that should be the focus of training.</p>', mask_dialog)
        self.assertIn('function openMasks(shot = null)', html)
        self.assertIn('overwrite: shot ? true : Boolean(d.overwrite)', html)
        self.assertIn('...(shot ? { file: shot.file } : {})', html)
        self.assertIn('shot ? "" : `<button class="tool-btn" id="mask-clear-all"', html)
        self.assertIn('await nestConfirm("Clear all masks"', html)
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
        self.assertIn('Max tokens <span class="field-help">(How long a caption may be.)</span>', html)
        self.assertNotIn('<p class="hint">How long a caption may be.</p>', html)
        self.assertEqual(html.count('$("modal-card").classList.add("dataset-tool");'), 2)
        self.assertIn('Background weight<strong class="field-value" id="mask-floor-label">', html)
        self.assertIn('.modal.dataset-tool .field-help { color: var(--muted); font-size: 11px; font-weight: 400; }', html)

    def test_caption_and_mask_dialogs_keep_status_outside_and_stop_closes(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="cap-status"', html)
        self.assertNotIn('id="mask-status"', html)
        for kind, prefix in (("captions", "cap"), ("masks", "mask")):
            start = html.index(f'$("{prefix}-stop").onclick = async () => {{')
            handler = html[start:html.index("\n  };", start)]
            self.assertIn("closeModal();", handler)
            self.assertIn(f"/api/datasets/jobs/{kind}/cancel", handler)
            self.assertIn("allow_idle: true", handler)
        self.assertIn('setToolStatus(activity, "running")', html)
        self.assertIn('setToolStatus(activity, "error")', html)
        self.assertIn('class="activity-bar"', html)
        self.assertIn("async function restoreToolActivity()", html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to evaluate activity reporting")
    def test_activity_survives_navigation_and_reconnects_running_tools(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        status = html[html.index("function setToolStatus("):html.index("async function refreshShotCaptions(")]
        poll = html[html.index("function toolProgressMessage("):html.index("async function runCaptions(")]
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
  "ComfyUI models path", "Preferred preset"]) {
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
for (const profiles of Object.values(PRESETS)) {
  for (const profile of profiles) {
    assert.equal(profile.dim, 8);
    assert.equal(profile.alpha, 8);
    assert.equal(profile.compile, false);
  }
}
for (const profile of PRESETS["FLUX.2"]) assert.equal(profile.sampling, "flux2_shift");
for (const profile of PRESETS.Krea2) assert.equal(profile.sampling, "krea2_shift");
assert.equal(PRESETS.MiniMax[0].sampling, "uniform");
assert.equal(PRESETS.MiniMax[0].shift, 1);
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
