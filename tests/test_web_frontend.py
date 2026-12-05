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
        checks += refresh + make + """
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
  shots.forEach(shot=>{shot.show=false;});
  await refreshShotMasks("test");
  assert.ok(shots.every(shot=>!shot.show),"ordinary refresh preserves user display choices");
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('await refreshShotMasks(status.dataset, showMasks)', html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify processing dismissal")
    def test_processing_dialog_requires_successful_stop_to_close(self) -> None:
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
let fail = true, requests = [], errors = [];
const api = async (path,options) => {
  requests.push([path,options.body]);
  if(fail) throw Error("Cannot stop");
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
    def test_batch_fix_audio_stays_open_for_playback_and_selected_revert(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        dialog = html[html.index("function openFixAudio("):html.index('$("open-fix-audio").onclick')]
        poll = html[html.index("function pollTool("):html.index("async function restoreToolActivity(")]
        run = html[html.index("async function runAudio("):html.index("function openTranscribe(")]
        checks = """
const assert = require("node:assert/strict");
let elements = {}, closed = 0, completion, toolTimer, editorName = "test";
let status = {state:"running",dataset:"test",done:0};
const $ = id => elements[id] || null;
const datasetByName = () => ({name:"test",shots:[]});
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
        checks += helpers + poll + run + dialog + """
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
  assert.equal(closed,0);
  assert.equal($("fix-review").hidden,false);
  assert.ok($("fix-review-audio").src.startsWith("/media/test/other.wav?review="));
  assert.equal($("fix-review-revert").disabled,false);
  status.state = "running";
  await $("fix-review-revert").onclick();
  assert.deepEqual(task,{task:"revert",stems:["other"]});
  assert.equal($("fix-review-revert").disabled,true);
  backup = false; status.state = "done";
  await completion();
  assert.equal($("fix-review-revert").disabled,true);
  assert.ok($("fix-review-audio").src.startsWith("/media/test/other.mp3?review="));
  status.state = "running";
  openFixAudio();
  await $("audio-run").onclick();
  openModal();
  status.state = "done";
  await completion();
  assert.equal(closed,0, "must not close a replacement dialog");
  status.state = "running";
  openFixAudio();
  await $("audio-run").onclick();
  status.state = "error";
  await completion();
  assert.equal(closed,0, "errors must stay visible");
  assert.equal($("audio-run").disabled,false);
  assert.equal($("modal-card").dataset.processing,undefined);
  assert.equal($("modal-tool-status").textContent,"progress");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to verify clip cleanup completion")
    def test_clip_fix_saves_before_closing_and_keeps_failures_open(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        edit = html[html.index("  const edit = async (tool, label) =>"):html.index("  const at = (event) =>")]
        checks = """
const assert = require("node:assert/strict");
const session = {id:"test"}, d = {name:"test"}, shot = {stem:"clip"};
const start = 0, end = 1;
let events = [], fail = "";
const busy = async (label, work) => {
  events.push("busy");
  try { return await work(); } finally { events.push("ready"); }
};
const api = async path => {
  const action = path.split("/").pop();
  events.push(action);
  if (action === fail) throw Error("failed");
  return {};
};
const waveCache = {delete(){ events.push("invalidate"); }};
const closeModal = () => events.push("close");
const reloadEditor = async () => events.push("reload");
const applySession = () => events.push("apply");
const toast = () => events.push("error");
const updateModalToolStatus = () => {};
"""
        checks += edit + """
(async () => {
  await edit("fix","Fixing");
  assert.deepEqual(events,["busy","edit","commit","ready","invalidate","close","reload"]);
  for (fail of ["edit","commit"]) {
    events = [];
    await edit("fix","Fixing");
    assert.ok(!events.includes("close"));
    assert.equal(events.at(-1),"error");
  }
  fail = ""; events = [];
  await edit("trim","Trimming");
  assert.deepEqual(events,["busy","edit","ready","apply"]);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(["node"], input=checks, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_audio_toolbar_and_split_use_shared_dialog_and_selection(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "src/web/static/index.html").read_text()
        for name in ("open-fix-audio", "open-split", "open-transcribe"):
            self.assertIn(f'id="{name}"', html)
        self.assertIn('$("open-transcribe").textContent = "Transcribe all"', html)
        self.assertIn('body.archive_sources = true', html)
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
