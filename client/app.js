const $ = (id) => document.getElementById(id);
const TTS_SR = 24000;
const OTHER = { de: "en", en: "de" };
const BADGE_LABELS = {
  de: {
    default: "Stimmklon · 8s sprechen",
    offline: "Standardstimme (offline)",
    guest: "Geklont · Gast (RAM)",
    owner: "Geklont · Besitzer",
  },
  en: {
    default: "Voice clone · speak 8s",
    offline: "Built-in voice (offline)",
    guest: "Cloned · guest (RAM)",
    owner: "Cloned · owner saved",
  },
};

let ws, micCtx, playCtx, micStream, wakeLock, speakTimer, nextPlayTime = 0;
let ownerLang = "en", ownerSaved = false, lastSpeaker = "en", voiceCloningAvailable = true;
let tabletop = window.matchMedia?.("(pointer: coarse)").matches ?? false;
const badgeMode = { de: "default", en: "default" };
const pendingLine = { de: null, en: null }; // "heard" bubble being built for the current utterance
const defaultBadgeMode = () => (voiceCloningAvailable ? "default" : "offline");

function syncLayout() {
  const guestLang = OTHER[ownerLang];
  const topEl = $(`panel-${guestLang}`);
  const botEl = $(`panel-${ownerLang}`);
  topEl.classList.add("slot-top");
  topEl.classList.remove("slot-bottom");
  topEl.classList.toggle("flip", tabletop);
  botEl.classList.add("slot-bottom");
  botEl.classList.remove("slot-top", "flip");
  $("tabletop").classList.toggle("active", tabletop);
  $("tabletop").setAttribute("aria-pressed", String(tabletop));
}

function setVoiceBadge(lang, mode, detail, pct = 0) {
  badgeMode[lang] = mode;
  const el = $(`voice-${lang}`);
  el.querySelector(".badge-text").textContent = detail || BADGE_LABELS[lang][mode] || BADGE_LABELS[lang].default;
  el.style.setProperty("--pct", `${pct}%`);
  el.classList.toggle("cloning", mode === "cloning");
  el.classList.toggle("on", mode === "guest");
  el.classList.toggle("owner", mode === "owner");
}

function setStatus(text, stage = "idle", isError = false) {
  $("status").textContent = text;
  const pill = $("status-pill");
  pill.dataset.stage = stage;
  pill.classList.toggle("error", isError);
}

function addLine(lang, cls, text) {
  const log = $(`log-${lang}`);
  const el = document.createElement("div");
  el.className = `line ${cls}`;
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

// While the phone is talking, don't feed its own voice back into the mic.
function speaking() {
  return playCtx && playCtx.currentTime < nextPlayTime + 0.15;
}

function playPcm(buf) {
  if (playCtx.state === "suspended") playCtx.resume().catch(() => {});
  const i16 = new Int16Array(buf);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const b = playCtx.createBuffer(1, f32.length, TTS_SR);
  b.copyToChannel(f32, 0);
  const src = playCtx.createBufferSource();
  src.buffer = b;
  src.connect(playCtx.destination);
  const t = Math.max(playCtx.currentTime + 0.02, nextPlayTime);
  src.start(t);
  nextPlayTime = t + b.duration;

  const cloned = badgeMode[lastSpeaker] === "owner" || badgeMode[lastSpeaker] === "guest";
  setStatus(cloned ? "Speaking · cloned voice" : "Speaking", "speaking");
  clearTimeout(speakTimer);
  const remainMs = Math.max(180, (nextPlayTime - playCtx.currentTime + 0.16) * 1000);
  speakTimer = setTimeout(() => { if (ws) setStatus("Listening", "listening"); }, remainMs);
}

function onEvent(ev) {
  switch (ev.type) {
    case "asr": {
      const l = pendingLine[ev.lang];
      if (l) l.textContent += " " + ev.text;
      else pendingLine[ev.lang] = addLine(ev.lang, "heard", ev.text);
      if (!speaking()) setStatus("Translating…", "working");
      break;
    }
    case "wait":
      pendingLine[ev.lang]?.classList.add("waiting");
      if (!speaking()) setStatus("Holding for context…", "waiting");
      break;
    case "mt":
      lastSpeaker = ev.src;
      pendingLine[ev.src]?.classList.remove("waiting");
      addLine(ev.tgt, "said", ev.text);
      if (!speaking()) setStatus("Synthesizing…", "working");
      break;
    case "utterance_end":
      pendingLine.de = pendingLine.en = null;
      if (!speaking() && ws) setStatus("Listening", "listening");
      break;
    case "owner":
      if (ev.lang !== ownerLang) {
        setVoiceBadge("de", defaultBadgeMode());
        setVoiceBadge("en", defaultBadgeMode());
      }
      ownerLang = ev.lang;
      ownerSaved = Boolean(ev.saved);
      $("owner").value = ownerLang;
      $("forget").disabled = !ownerSaved;
      syncLayout();
      if (ownerSaved) setVoiceBadge(ownerLang, "owner");
      else if (badgeMode[ownerLang] === "owner") setVoiceBadge(ownerLang, defaultBadgeMode());
      break;
    case "enrolling": {
      const lbl = ev.pct >= 100
        ? (ev.lang === "de" ? "Stimme wird geklont…" : "Cloning voice…")
        : (ev.lang === "de" ? `Stimme erfassen · ${ev.pct}%` : `Sampling voice · ${ev.pct}%`);
      setVoiceBadge(ev.lang, "cloning", lbl, ev.pct);
      break;
    }
    case "enroll_unavailable":
      setVoiceBadge(ev.lang, "offline");
      break;
    case "enrolled":
      setVoiceBadge(ev.lang, ev.saved ? "owner" : "guest");
      if (ev.owner && ev.saved) {
        ownerSaved = true;
        $("forget").disabled = false;
      }
      break;
    case "metrics":
      $("lag").textContent = `${ev.lag_ms} ms (ASR ${ev.asr_ms} · MT ${ev.mt_ms})`;
      break;
    case "reset":
      pendingLine.de = pendingLine.en = null;
      setVoiceBadge("de", defaultBadgeMode());
      setVoiceBadge("en", defaultBadgeMode());
      if (ws) setStatus("Listening", "listening");
      break;
    case "error":
      console.error(ev.message);
      setStatus(ev.message, "idle", true);
      break;
  }
}

function cleanup(statusText, isError = false) {
  ws = null;
  clearTimeout(speakTimer);
  wakeLock?.release().catch(() => {});
  wakeLock = null;
  micStream?.getTracks().forEach((t) => t.stop());
  micStream = null;
  micCtx?.close().catch(() => {});
  playCtx?.close().catch(() => {});
  micCtx = playCtx = null;
  nextPlayTime = 0;
  pendingLine.de = pendingLine.en = null;
  $("start-label").textContent = "Start";
  $("start").classList.remove("live");
  $("start").disabled = false;
  $("reset").disabled = true;
  $("owner").disabled = true;
  $("forget").disabled = true;
  setStatus(statusText, "idle", isError);
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Mic requires HTTPS on phone (open https://...)");
  }
  $("start").disabled = true;
  setStatus("Connecting…", "working");
  playCtx = new AudioContext({ sampleRate: TTS_SR });
  micCtx = new AudioContext();
  navigator.wakeLock?.request("screen").then((l) => { wakeLock = l; }).catch(() => {});

  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  await micCtx.audioWorklet.addModule("worklet.js");
  const node = new AudioWorkletNode(micCtx, "pcm16k");
  micCtx.createMediaStreamSource(micStream).connect(node);

  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    setStatus("Listening", "listening");
    $("start-label").textContent = "Stop";
    $("start").classList.add("live");
    $("start").disabled = false;
    $("reset").disabled = false;
    $("owner").disabled = false;
  };
  ws.onclose = () => { if (ws) cleanup("Disconnected"); };
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : playPcm(m.data));

  node.port.onmessage = (e) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    // Send silence while muted so server VAD closes the utterance cleanly during TTS playback.
    if ($("halfduplex").checked && speaking()) {
      ws.send(new ArrayBuffer(e.data.byteLength));
      return;
    }
    ws.send(e.data);
  };
}

syncLayout();
fetch("/health").then((r) => r.json()).then((h) => {
  if (h && h.tts && h.voice_cloning === false) {
    voiceCloningAvailable = false;
    if (badgeMode.de === "default") setVoiceBadge("de", "offline");
    if (badgeMode.en === "default") setVoiceBadge("en", "offline");
  }
}).catch(() => {});

$("start").onclick = () => {
  if (ws) {
    const sock = ws;
    cleanup("Ready");
    sock.close();
    return;
  }
  start().catch((e) => cleanup(e.message, true));
};
$("tabletop").onclick = () => { tabletop = !tabletop; syncLayout(); };
$("reset").onclick = () => ws?.send(JSON.stringify({ type: "reset" }));
$("owner").onchange = (e) => ws?.send(JSON.stringify({ type: "owner", lang: e.target.value }));
$("forget").onclick = () => ws?.send(JSON.stringify({ type: "forget_owner" }));
