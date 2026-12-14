import { createApp } from 'vue';
import {
  Quasar,
  Notify,
  LoadingBar,
  QBtn,
  QCard,
  QDialog,
  QIcon,
  QInput,
  QItem,
  QItemSection,
  QMenu,
} from 'quasar';
import App from './App.vue';
import './styles/foundation.css';

createApp(App)
  .use(Quasar, {
    components: { QBtn, QCard, QDialog, QIcon, QInput, QItem, QItemSection, QMenu },
    plugins: { Notify, LoadingBar },
    config: {
      brand: { primary: 'var(--studio-text)' },
      loadingBar: { color: 'primary' },
      ripple: false,
    },
  })
  .mount('#app');
