const $ = (id) => document.getElementById(id);
const OTHER = { de: "en", en: "de" };
const TTS_SR = 24000;

let ws, micCtx, playCtx, nextPlayTime = 0;
const pendingLine = { de: null, en: null }; // "heard" bubble being built for the current utterance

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
}

function onEvent(ev) {
  switch (ev.type) {
    case "asr": {
      // What the speaker said, shown small on their own side.
      const l = pendingLine[ev.lang];
      if (l) l.textContent += " " + ev.text;
      else pendingLine[ev.lang] = addLine(ev.lang, "heard", ev.text);
      break;
    }
    case "wait":
      pendingLine[ev.lang]?.classList.add("waiting");
      break;
    case "mt":
      // The translation, shown big on the listener's side.
      pendingLine[ev.src]?.classList.remove("waiting");
      addLine(ev.tgt, "said", ev.text);
      break;
    case "utterance_end":
      pendingLine.de = pendingLine.en = null;
      break;
    case "enrolled":
      $(`voice-${ev.lang}`).textContent = ev.lang === "de" ? "Stimme: geklont ✓" : "voice: cloned ✓";
      $(`voice-${ev.lang}`).classList.add("on");
      break;
    case "metrics":
      $("lag").textContent = `lag ${ev.lag_ms} ms · asr ${ev.asr_ms} · mt ${ev.mt_ms}`;
      break;
    case "reset":
      for (const l of ["de", "en"]) {
        $(`voice-${l}`).classList.remove("on");
        $(`voice-${l}`).textContent = l === "de" ? "Stimme: Standard" : "voice: default";
      }
      break;
    case "error":
      console.error(ev.message);
      $("status").textContent = "error: " + ev.message;
      break;
  }
}

async function start() {
  $("start").disabled = true;
  $("status").textContent = "connecting…";
  playCtx = new AudioContext({ sampleRate: TTS_SR });
  micCtx = new AudioContext();

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  await micCtx.audioWorklet.addModule("worklet.js");
  const node = new AudioWorkletNode(micCtx, "pcm16k");
  micCtx.createMediaStreamSource(stream).connect(node);

  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { $("status").textContent = "listening"; $("reset").disabled = false; };
  ws.onclose = () => { $("status").textContent = "disconnected"; $("start").disabled = false; };
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : playPcm(m.data));

  node.port.onmessage = (e) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    if ($("halfduplex").checked && speaking()) return;
    ws.send(e.data);
  };
}

$("start").onclick = () => start().catch((e) => { $("status").textContent = e.message; $("start").disabled = false; });
$("reset").onclick = () => ws?.send(JSON.stringify({ type: "reset" }));
