// Captures mic audio, resamples to 16 kHz mono and posts Int16 frames (~32 ms each).
class Pcm16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;
    this.out = [];
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (; this.pos < ch.length; this.pos += this.ratio) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = ch[i], b = i + 1 < ch.length ? ch[i + 1] : a;
      this.out.push(a + (b - a) * f);
    }
    this.pos -= ch.length;
    if (this.out.length >= 512) {
      const s = new Int16Array(this.out.length);
      for (let k = 0; k < s.length; k++) s[k] = Math.max(-1, Math.min(1, this.out[k])) * 32767;
      this.port.postMessage(s.buffer, [s.buffer]);
      this.out = [];
    }
    return true;
  }
}
registerProcessor("pcm16k", Pcm16k);
