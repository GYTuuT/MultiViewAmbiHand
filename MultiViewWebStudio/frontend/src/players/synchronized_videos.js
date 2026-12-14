export default {
  template: `
    <div class="studio-player">
      <div class="studio-grid">
        <figure class="studio-camera" v-for="source in sources" :key="source.url">
          <video :src="windowPrefix + source.url" preload="auto" muted playsinline
                 :aria-label="labels.video_label.replace('{name}', source.name)"
                 @loadeddata="initialize" @error="mediaError(source.name)"></video>
          <figcaption :title="source.name">{{ source.name }}</figcaption>
        </figure>
      </div>
      <div v-if="sources.length" class="studio-transport">
        <div class="studio-playback-buttons">
          <button type="button" class="studio-button studio-primary" :disabled="!ready || failed"
                  @click="toggle">{{ playing ? labels.pause : labels.play }}</button>
          <button type="button" class="studio-button studio-quiet" :disabled="!ready || failed"
                  @click="replay">{{ labels.replay }}</button>
        </div>
        <div class="studio-seek">
          <input type="range" :aria-label="labels.seek" :min="start" :max="end" step="any"
                 :value="time" :disabled="!ready || failed" @input="seek($event.target.valueAsNumber)" />
          <output>{{ time.toFixed(2) }} / {{ end.toFixed(2) }} s</output>
        </div>
      </div>
      <div v-if="failed" class="studio-error" role="alert">{{ error }}</div>
    </div>`,
  props: {
    sources: Array,
    start: Number,
    end: Number,
    tolerance: Number,
    labels: Object,
    reset: Boolean,
    revision: Number,
  },
  data() {
    return {
      time: this.start,
      ready: false,
      playing: false,
      frameRequest: 0,
      playbackAttempt: 0,
      offsets: [],
      failed: false,
      failedCamera: '',
      windowPrefix: window.path_prefix || '',
    };
  },
  computed: {
    error() {
      return this.failedCamera ? this.labels.video_error.replace('{name}', this.failedCamera)
                               : this.labels.video_group_error;
    },
  },
  watch: {
    revision() {
      this.pause();
      this.ready = this.failed = false;
      this.failedCamera = '';
      if (this.reset || this.time < this.start || this.time >= this.end) this.time = this.start;
    },
  },
  beforeUnmount() {
    this.pause();
  },
  methods: {
    videos() {
      return Array.from(this.$el.querySelectorAll('video'));
    },
    initialize() {
      const videos = this.videos();
      if (this.ready || videos.some(video => video.readyState < 2)) return;
      // An MP4 edit list can put the first decoded frame after seekable.start(0).
      this.offsets = videos.map((video, i) => this.sources[i].pts - video.currentTime);
      this.ready = true;
      this.seek(this.time);
    },
    mediaPosition(video, i, time) {
      return Math.max(0, Math.min(video.duration, time - this.offsets[i]));
    },
    seek(time) {
      this.pause();
      this.time = time;
      this.videos().forEach((video, i) => {
        video.currentTime = this.mediaPosition(video, i, time);
      });
    },
    pause() {
      ++this.playbackAttempt;
      cancelAnimationFrame(this.frameRequest);
      this.playing = false;
      this.videos().forEach(video => video.pause());
    },
    async play() {
      const attempt = ++this.playbackAttempt;
      this.playing = true;
      try {
        await Promise.all(this.videos().map(video => video.play()));
        if (this.playbackAttempt === attempt) this.sync();
      } catch (error) {
        if (this.playbackAttempt === attempt) this.mediaError();
      }
    },
    toggle() {
      if (this.playing) {
        this.seek(this.time);
        return;
      }
      if (this.time >= this.end) this.seek(this.start);
      this.play();
    },
    replay() {
      this.seek(this.start);
      this.play();
    },
    sync() {
      const [leader, ...followers] = this.videos();
      const time = leader.currentTime + this.offsets[0];
      if (time >= this.end || leader.ended) {
        this.seek(this.end);
        return;
      }
      this.time = time;
      followers.forEach((video, j) => {
        const target = this.mediaPosition(video, j + 1, time);
        if (!video.seeking && Math.abs(video.currentTime - target) > this.tolerance) {
          video.currentTime = target;
        }
      });
      this.frameRequest = requestAnimationFrame(() => this.sync());
    },
    mediaError(name = '') {
      this.pause();
      this.failed = true;
      this.failedCamera = name;
    },
  },
};
