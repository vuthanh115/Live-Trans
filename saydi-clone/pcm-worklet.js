class ResamplingPCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.prevSample = 0;
    this.hasPrev = false;
    this.buffer = [];
    this.chunkSize = 1600; // 100ms at 16kHz
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const channel = input[0];

    if (Math.abs(this.ratio - 1) < 0.01) {
      for (let i = 0; i < channel.length; i++) {
        this.buffer.push(channel[i]);
      }
    } else {
      let pos = this.phase;
      while (pos < channel.length) {
        const idx0 = Math.floor(pos);
        const frac = pos - idx0;
        let s0;
        if (idx0 < 0) {
          s0 = this.hasPrev ? this.prevSample : channel[0];
        } else {
          s0 = channel[idx0];
        }
        const idx1 = idx0 + 1;
        const s1 = idx1 < channel.length ? channel[idx1] : channel[channel.length - 1];
        this.buffer.push(s0 + (s1 - s0) * frac);
        pos += this.ratio;
      }
      this.phase = pos - channel.length;
      this.prevSample = channel[channel.length - 1];
      this.hasPrev = true;
    }

    while (this.buffer.length >= this.chunkSize) {
      const chunk = this.buffer.splice(0, this.chunkSize);
      const int16Data = new Int16Array(chunk.length);
      let sumSq = 0;
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        sumSq += s * s;
        int16Data[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
      }
      const rms = Math.sqrt(sumSq / chunk.length);
      this.port.postMessage({ buffer: int16Data.buffer, rms }, [int16Data.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-processor", ResamplingPCMProcessor);
