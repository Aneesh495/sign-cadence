"use strict";
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="session"]').content;
const video = $("video");
const audio = $("audio");
let current = null, stream = null, capturing = false, paused = false;
let sourceUrl = "", pictureUrl = "", audioUrl = "", pending = null;
let busy = false, dirty = false, available = false, sampleTimer = null;
let selected = "", clockStart = 0, next = null;
const time = ms => new Date(ms).toISOString().slice(14, 23);
const label = (id, text) => { $(id).textContent = text; };
const hide = (id, hidden) => { $(id).hidden = hidden; };
const enable = (id, enabled) => { $(id).disabled = !enabled; };

async function call(name, options = {}, data = null) {
  const headers = {"X-Cadence": token};
  if (data) headers["X-Options"] = JSON.stringify(options);
  const response = await fetch("/api/" + name, {
    method: "POST", headers, body: data || JSON.stringify(options), cache: "no-store"
  });
  if (!response.ok) {
    const problem = await response.json();
    throw Error(problem.detail || problem.error);
  }
  return response.headers.get("Content-Type").startsWith("application/json")
    ? response.json() : response.blob();
}

function error(e) {
  label($("vaultDialog").open ? "stored" : "notice", e.message);
}

async function act(task) {
  if (busy) return;
  busy = true;
  label("notice", "");
  controls();
  try { await task(); }
  catch (e) { error(e); }
  finally { busy = false; controls(); }
}

function controls() {
  const empty = !current && !capturing && !busy;
  for (const key of ["sample","locale"]) enable(key,empty);
  for (const key of ["file","camera"]) enable(key,empty && available);
  hide("clear", !current && !capturing);
  hide("pause", !capturing);
  hide("finish", !capturing);
  for (const key of ["clear","pause","finish"]) enable(key,!busy);
  const ready = current && !busy;
  const confirmed = ready && !dirty && current.digest === current.confirmed;
  enable("add",ready);
  enable("edit",ready && dirty);
  enable("confirm",ready && !dirty && !confirmed && current.cues.length > 0);
  enable("speak",confirmed && current.consent.speech);
  enable("export",confirmed && current.consent.export);
  enable("retain",ready && !dirty && current.consent.retain);
  enable("play",ready && selected !== "camera");
  enable("seek",ready && selected !== "camera");
  $("cues").inert = busy;
  label("audioStatus",confirmed ? (current.consent.speech ? (audio.hidden ? "Ready" : "Generated") : "Permission withheld") : "Locked");
}

function silence() {
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  URL.revokeObjectURL(audioUrl);
  hide("audio",true);
}

function changed() {
  dirty = true;
  silence();
  label("revision","Unsaved changes");
  label("status","Editing");
  $("status").dataset.state = "editing";
  controls();
}

function addCue(cue) {
  const node = $("cue").content.firstElementChild.cloneNode(true);
  node.querySelector("textarea").value = cue.text;
  for (const field of ["start","end","locale"]) node.querySelector("." + field).value = cue[field];
  node.querySelector("button").onclick = () => { node.remove(); changed(); };
  node.oninput = changed;
  $("cues").append(node);
}

function cues() {
  return [...$("cues").children].map(node => ({
    start: Number(node.querySelector(".start").value),
    end: Number(node.querySelector(".end").value),
    locale: node.querySelector(".locale").value,
    text: node.querySelector("textarea").value
  }));
}

function timedButton(ms, title) {
  const button = document.createElement("button");
  button.textContent = title;
  button.onclick = () => seek(ms);
  return button;
}

function observe(result) {
  const uncertain = result.reasons.length > 0;
  label("status",uncertain ? "Uncertain" : "Provisional");
  $("status").dataset.state = result.status;
  const reading = result.isolated;
  const gloss = reading?.label?.replace("thankyou","thank you");
  const hypothesis = result.research_model && result.text ? "Unreviewed words · " + result.text : result.text;
  label("output",gloss ? "Possible sign · " + gloss + " (" + Math.round(reading.score*100) + "% model score)" : hypothesis || "No supported reading");
  label("reason",result.reasons.map(x => x.replaceAll("-"," ")).join(" · "));
  label("counts",result.frames + " frames · " + (result.sampled_frames ? result.sampled_frames + " sampled" : result.history.length + " updates"));
  label("duration",time(result.end));
  $("seek").max = result.end - 1;
  const position = capturing ? result.end - 1 : Number($("seek").value);
  const issue = result.issues.find(x => x.start <= position && x.end > position);
  label("quality",issue ? issue.reason : "Visible");
  $("spans").replaceChildren();
  $("timeline").replaceChildren();
  $("history").replaceChildren();
  for (const span of result.spans) {
    const button = timedButton(span.start,span.label + "  " + time(span.start) + " – " + time(span.end));
    button.title = "Frame score " + Math.round(span.confidence*100) + "%";
    $("spans").append(button);
  }
  for (const span of [...result.spans,...result.issues]) {
    const item = timedButton(span.start,"");
    item.setAttribute("aria-label",(span.reason || span.label) + " from " + time(span.start) + " to " + time(span.end));
    item.title = item.getAttribute("aria-label");
    item.className = span.reason ? "issue" : "span";
    item.style.left = 100*span.start/result.end + "%";
    item.style.width = 100*(span.end-span.start)/result.end + "%";
    $("timeline").append(item);
  }
  for (const row of result.history) {
    const item = document.createElement("li");
    item.append(timedButton(row.at,time(row.at)),document.createTextNode(row.symbols.join(" · ") || "Waiting"));
    $("history").append(item);
  }
}

function display(state) {
  current = state;
  dirty = false;
  observe(state.observation);
  $("cues").replaceChildren();
  if (state.cues.length) state.cues.forEach(addCue);
  else addCue({text:"",start:0,end:state.observation.end,locale:state.observation.locale});
  label("revision","Revision " + state.revision);
  if (state.confirmed) {
    label("status","Confirmed");
    $("status").dataset.state = "confirmed";
  }
  controls();
}

async function seek(ms) {
  if (!current || selected === "camera") return;
  const at = Math.min(ms,current.observation.end-1);
  $("seek").value = at;
  label("clock",time(at));
  if (selected === "file") {
    const issue = current.observation.issues.find(x => x.start <= at && x.end > at);
    label("quality",issue ? issue.reason : "Visible");
    video.currentTime = at / 1000;
    return;
  }
  try {
    const frame = await call("preview",{at});
    if (!current || Number($("seek").value) !== at) return;
    URL.revokeObjectURL(pictureUrl);
    pictureUrl = URL.createObjectURL(frame);
    $("preview").src = pictureUrl;
    const issue = current.observation.issues.find(x => x.start <= at && x.end > at);
    label("quality",issue ? issue.reason : "Visible");
  } catch (e) { error(e); }
}

function stopPlay() {
  clearInterval(sampleTimer);
  sampleTimer = null;
  video.pause();
  label("play","Play");
}

$("play").onclick = () => {
  if (sampleTimer || !video.paused) return stopPlay();
  label("play","Pause");
  if (selected === "file") {
    video.play().catch(error);
    return;
  }
  const begin = performance.now() - Number($("seek").value);
  sampleTimer = setInterval(() => {
    const t = Math.round(performance.now()-begin);
    if (t >= current.observation.end) {
      stopPlay();
      seek(0);
    } else seek(t);
  },100);
};
video.ontimeupdate = () => {
  if (selected === "file") {
    $("seek").value = Math.round(video.currentTime*1000);
    const at = Number($("seek").value);
    label("clock",time(at));
    const issue = current?.observation.issues.find(x => x.start <= at && x.end > at);
    label("quality",issue ? issue.reason : "Visible");
  }
};
video.onended = stopPlay;
$("seek").oninput = () => { stopPlay(); seek(Number($("seek").value)); };

function permission(kind) {
  next = kind;
  $("singleSign").checked = false;
  for (const id of ["review","speech","retain","export"]) $(id+"Permission").checked = false;
  enable("start",false);
  $("consentDialog").showModal();
}
$("reviewPermission").onchange = () => enable("start",$("reviewPermission").checked);
$("cancelConsent").onclick = () => $("consentDialog").close();
$("file").onclick = () => $("picker").click();
$("picker").onchange = () => { if ($("picker").files.length) permission("file"); };
$("camera").onclick = () => permission("camera");
$("start").onclick = () => {
  $("consentDialog").close();
  const consent = {};
  for (const key of ["review","speech","retain","export"]) consent[key] = $(key+"Permission").checked;
  act(() => begin(next,consent));
};
$("sample").onclick = () => act(() => begin("demo",{review:true,speech:true,export:true,retain:true}));

async function begin(kind,consent) {
  const options = {version:1,consent,locale:$("locale").value,isolated:kind !== "demo" && $("singleSign").checked};
  selected = kind;
  let file = null;
  if (kind === "file") {
    file = $("picker").files[0];
    if (file.size > 64*1024*1024) throw Error("Use a file up to 64 MiB.");
  }
  if (kind === "camera") {
    stream = await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{max:1280},height:{max:720}}});
  }
  try {
    const state = await call(kind,options,file);
    label("sourceLabel",kind === "demo" ? "Synthetic probe" : kind === "camera" ? "Camera" : "Local file");
    hide("video",kind === "demo");
    hide("preview",kind !== "demo");
    if (kind === "camera") {
      video.srcObject = stream;
      await video.play();
      capturing = true;
      paused = false;
      clockStart = performance.now();
      label("status","Capturing");
      loop();
      return;
    }
    if (file) {
      sourceUrl = URL.createObjectURL(file);
      video.src = sourceUrl;
    }
    display(state);
    await seek(0);
  } catch (e) {
    stopCamera();
    await call("clear");
    throw e;
  }
}

function stopCamera() {
  capturing = false;
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
}

async function loop() {
  if (!capturing || paused) return;
  const canvas = $("canvas");
  const stamp = Math.round(performance.now()-clockStart);
  if (stamp>=119900) {
    $("finish").click();
    return;
  }
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video,0,0);
  pending = new Promise(resolve => canvas.toBlob(resolve,"image/jpeg",0.82))
    .then(blob => call("frame",{stamp},blob));
  try {
    const result = await pending;
    if (!capturing) return;
    label("clock",time(stamp));
    if (result.frames) observe(result);
    setTimeout(loop,80);
  } catch (e) {
    stopCamera();
    await call("clear");
    error(e);
    controls();
  }
}

$("pause").onclick = () => act(async () => {
  paused = !paused;
  await pending;
  await call(paused ? "pause" : "resume");
  label("pause",paused ? "Resume" : "Pause");
  if (paused) video.pause();
  else { await video.play(); loop(); }
});
$("finish").onclick = () => act(async () => {
  paused = true;
  await pending;
  const state = await call("finish");
  stopCamera();
  label("quality","Capture complete");
  display(state);
});

function reset() {
  stopPlay();
  silence();
  stopCamera();
  current = null;
  dirty = false;
  video.removeAttribute("src");
  URL.revokeObjectURL(sourceUrl);
  URL.revokeObjectURL(pictureUrl);
  $("picker").value = "";
  $("preview").src = "/poster.png";
  hide("video",true);
  hide("preview",false);
  for (const key of ["cues","spans","timeline","history","reason"]) $(key).replaceChildren();
  label("status","Waiting for video");
  delete $("status").dataset.state;
  label("output","Start with the sample or open a clip.");
  label("sourceLabel","Synthetic probe");
  label("clock",time(0));
  label("duration",time(0));
  label("quality","Ready");
  label("revision","No revision");
  label("counts","No frames");
}
$("clear").onclick = () => act(async () => {
  reset();
  await call("clear");
});

$("add").onclick = () => {
  const last = cues().at(-1);
  addCue({start:last?.end || 0,end:current.observation.end,text:"",locale:$("locale").value});
  changed();
};
$("edit").onclick = () => act(async () => display(await call("edit",{digest:current.digest,cues:cues()})));
$("confirm").onclick = () => act(async () => display(await call("confirm",{digest:current.digest})));
$("speak").onclick = () => act(async () => {
  silence();
  audioUrl = URL.createObjectURL(await call("speech",{digest:current.digest}));
  audio.src = audioUrl;
  hide("audio",false);
});
$("export").onclick = () => act(async () => {
  const url = URL.createObjectURL(await call("export",{digest:current.digest}));
  const anchor = document.createElement("a");
  anchor.download = "cadence-review.zip";
  anchor.href = url;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
});

function vault(save) {
  hide("save",!save);
  hide("expiry",!save);
  hide("open",save);
  hide("delete",save);
  label("stored","");
  $("password").value = "";
  $("vaultDialog").showModal();
}
$("vaultBtn").onclick = () => vault(false);
$("retain").onclick = () => vault(true);
$("closeVault").onclick = () => $("vaultDialog").close();
$("vaultDialog").onclose = () => { $("password").value = ""; label("stored",""); };
for (const key of ["save","open","delete"]) {
  $(key).onclick = () => act(async () => {
    const record = $("record").value;
    const response = await call(key === "save" ? "retain" : key,
      {record,password:$("password").value,hours:Number($("hours").value)});
    if (key === "save") {
      $("record").value = response.record;
      label("stored","Saved. Copy the record ID before closing.");
    } else if (key === "delete") {
      label("stored","Deleted");
      if (response.cleared) reset();
    } else label("stored",JSON.stringify(response.cues,null,2));
  });
}
window.addEventListener("pagehide",() => {
  stopCamera();
  fetch("/api/clear",{method:"POST",headers:{"X-Cadence":token},body:"{}",keepalive:true}).catch(()=>{});
});
$("preview").src = "/poster.png";
controls();
call("status").then(status => {
  available = status.models;
  if (available) label("hint",status.research ? "Research model active. English word guesses need review. Choose single-sign recognition for one supported sign." : status.checkpoint ? "Private checkpoint active. Check every caption." : "Choose single-sign recognition when opening a short clip. For other videos, enter your own caption.");
  controls();
}).catch(error);
