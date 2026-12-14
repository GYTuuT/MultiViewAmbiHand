export default {
  template: `
    <div class="studio-toggle" role="group" :aria-label="label">
      <button v-for="option in ['light', 'dark']" :key="option" type="button"
              :aria-label="labels[option]" :title="labels[option]" :aria-pressed="theme === option"
              @click="select(option)">
        <i class="material-icons" aria-hidden="true">{{ option === 'light' ? 'light_mode' : 'dark_mode' }}</i>
      </button>
    </div>`,
  props: { label: String, labels: Object },
  data() { return { theme: localStorage.getItem('studio-theme') === 'dark' ? 'dark' : 'light' }; },
  mounted() { this.apply(); },
  methods: {
    apply() {
      document.documentElement.style.colorScheme = this.theme;
      this.$q.dark.set(this.theme === 'dark');
    },
    select(theme) {
      this.theme = theme;
      this.apply();
      localStorage.setItem('studio-theme', theme);
    },
  },
};
