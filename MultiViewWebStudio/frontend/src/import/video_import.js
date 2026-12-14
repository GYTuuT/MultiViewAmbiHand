// MediaInfo seeks within the original File. The budget limits work on containers
// that need substantial media data to report a track duration or frame rate.
const MAX_METADATA_BYTES = 32 * 1024 * 1024;

async function makeInspector() {
  const base = `${window.path_prefix || ""}/studio-assets/mediainfo/`;
  const { default: mediaInfo } = await import(`${base}index.js`);
  return mediaInfo({ locateFile: () => `${base}MediaInfoModule.wasm` });
}

async function inspectFile(inspector, file) {
  let bytesRead = 0;
  const result = await inspector.analyzeData(file.size, async (size, offset) => {
    const length = Math.min(size, MAX_METADATA_BYTES - bytesRead);
    if (length === 0) throw new Error("Video metadata read limit exceeded");
    const buffer = await file.slice(offset, offset + length).arrayBuffer();
    bytesRead += buffer.byteLength;
    return new Uint8Array(buffer);
  });
  const track = result.media?.track.find(item => item["@type"] === "Video");
  if (!track) return { filename: file.name };

  // Variable-rate MP4s may have a frame count and duration but no rate rational.
  const { FrameRate_Num, FrameRate_Den, FrameCount, Duration, Width, Height } = track;
  const hasRate = FrameRate_Num > 0 && FrameRate_Den > 0;
  const numerator = hasRate ? FrameRate_Num : FrameCount;
  const denominator = hasRate ? FrameRate_Den : Duration;
  if (!(numerator > 0 && denominator > 0 && Duration > 0 && Width > 0 && Height > 0)) {
    return { filename: file.name };
  }
  return {
    filename: file.name,
    rate_estimated: !hasRate,
    rate_num: String(numerator),
    rate_den: String(denominator),
    duration: String(Duration),
    width: Width,
    height: Height,
  };
}

export default {
  template: `<input ref="picker" type="file" accept="video/*,.mp4,.mov,.webm,.m4v" @change="selected" />`,
  emits: ["preflightProgress", "preflightReady", "uploadProgress", "uploadFailed"],
  data() {
    return { index: null, checking: false, entries: [null, null], request: null, closed: false };
  },
  beforeUnmount() {
    this.closed = true;
    this.request?.abort();
  },
  methods: {
    pick(index) {
      if (this.checking || this.request) return;
      this.index = index;
      const picker = this.$refs.picker;
      picker.multiple = index === null;
      picker.value = "";
      picker.click();
    },
    async selected(event) {
      const files = Array.from(event.target.files);
      if (files.length === 0 || this.checking || this.request) return;
      const index = this.index;
      const entries = files.map(file => ({ file, info: { filename: file.name } }));
      this.checking = true;
      this.$emit("preflightProgress", { done: 0, total: entries.length });
      let inspector;
      try {
        inspector = await makeInspector();
        for (const [position, entry] of entries.entries()) {
          if (this.closed) return;
          try {
            entry.info = await inspectFile(inspector, entry.file);
          } catch (error) {
            console.debug("Video metadata could not be read", entry.file.name, error);
          }
          this.$emit("preflightProgress", { done: position + 1, total: entries.length });
        }
      } catch (error) {
        console.debug("Video metadata reader could not be opened", error);
      } finally {
        inspector?.close();
        this.checking = false;
        if (!this.closed) {
          if (index === null) {
            this.entries = entries.length === 1 ? [...entries, null] : entries;
          } else {
            this.entries[index] = entries[0];
          }
          this.$emit("preflightReady", { index, videos: this.entries.map(entry => entry?.info ?? null) });
        }
      }
    },
    send(url) {
      if (this.checking || this.request) return;
      const data = new FormData();
      this.entries.forEach(({ file }, position) => data.append(String(position), file));
      const request = new XMLHttpRequest();
      this.request = request;
      const fail = () => {
        if (!this.closed) this.$emit("uploadFailed");
      };
      request.upload.addEventListener("progress", event => {
        if (event.lengthComputable && !this.closed) {
          this.$emit("uploadProgress", Math.floor(100 * event.loaded / event.total));
        }
      });
      request.addEventListener("load", () => {
        if (request.status < 200 || request.status >= 300) fail();
      });
      request.addEventListener("error", fail);
      request.addEventListener("loadend", () => { this.request = null; });
      request.open("POST", `${window.path_prefix || ""}${url}`);
      request.send(data);
    },
  },
};
