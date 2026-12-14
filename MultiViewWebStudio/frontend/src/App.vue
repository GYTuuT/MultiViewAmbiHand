<script setup>
import { computed, defineAsyncComponent, onMounted, onBeforeUnmount, ref, watch } from 'vue';
import { Notify } from 'quasar';
import strings from '../content/strings.json';
import { connectTab, request } from './api/client.js';
import ImportCapture from './import/ImportCapture.vue';
import StudioHeader from './workspace/StudioHeader.vue';
import SourceBar from './workspace/SourceBar.vue';
import ViewerPane from './workspace/ViewerPane.vue';
import WorkflowPane from './workspace/WorkflowPane.vue';

const MeshPlayer = defineAsyncComponent(() => import('./players/mesh_player.js'));
const presentation = __STUDIO_PRESENTATION__;
const panels = presentation.panels;
const stages = ['source', 'sampled', 'detection', 'pose', 'heatmap', 'selection'];
const state = ref(null),
  activity = ref({}),
  draft = ref({}),
  view = ref('source'),
  panel = ref('input');
const locale = ref('zh-CN');
const modal = ref(''),
  dialogOpen = ref(false),
  error = ref(''),
  connection = ref(''),
  pending = ref(false);
const importProgress = ref(null),
  readingClip = ref(false);
const mesh = ref(null),
  preparingMesh = ref(false),
  clips = ref([]),
  paths = ref({}),
  exported = ref('');
const base = computed(() => `/api/sessions/${state.value?.sid}`);
const words = computed(() => strings[locale.value]);
function t(key, args = {}) {
  return (words.value[key] ?? key).replace(/\{(\w+)\}/g, (all, k) => args[k] ?? all);
}
const text = (zh, en) => (locale.value === 'en' ? en : zh);
const media = computed(() => state.value?.views[view.value]);
const revision = ref(0);
watch(
  () => media.value?.key,
  () => revision.value++,
);
const busy = computed(() => pending.value || activity.value.busy);
function number(value) {
  const p = String(value).trim().split('/');
  return p.length <= 2 && p.every((v) => v.trim() !== '')
    ? Number(p[0]) / (p.length === 2 ? Number(p[1]) : 1)
    : NaN;
}
const dirty = computed(
  () =>
    state.value?.sample_settings &&
    Object.entries(state.value.sample_settings).some(
      ([k, v]) => number(draft.value[k]) !== number(v),
    ),
);
const canExport = computed(
  () =>
    state.value &&
    !state.value.demo &&
    ['sampled', 'detection', 'pose', 'heatmap', 'selection'].every((k) => state.value.views[k]),
);
const exportGroups = {
  sampled_videos: ['sampled'],
  export_detection: ['detection'],
  export_estimate: ['pose', 'heatmap'],
  export_selection: ['selection'],
};
let events;
function applySnapshot(next) {
  const before = state.value?.views;
  const sourceChanged = before?.source.key !== next.views.source.key;
  if (sourceChanged) {
    draft.value = {
      ...next.draft,
      ...JSON.parse(sessionStorage.getItem(`draft-${next.views.source.key}`) || '{}'),
    };
    if (before) sessionStorage.removeItem(`draft-${before.source.key}`);
    view.value = 'source';
    panel.value = 'input';
  } else if (!next.demo && next.views.sampled && next.views.sampled.key !== before?.sampled?.key)
    view.value = 'sampled';
  else if (!next.views[view.value])
    view.value =
      stages.find((k) => next.views[k] && next.views[k].key !== before?.[k]?.key) || 'source';
  if (before?.selection?.key !== next.views.selection?.key) {
    mesh.value = null;
    if (modal.value === 'mesh') closeModal();
  }
  state.value = next;
  activity.value = next.activity;
}
watch(
  draft,
  (v) => {
    if (state.value)
      sessionStorage.setItem(`draft-${state.value.views.source.key}`, JSON.stringify(v));
  },
  { deep: true },
);
watch(locale, (v) => (document.documentElement.lang = v), { immediate: true });
onMounted(async () => {
  try {
    applySnapshot(await connectTab());
    events = new EventSource(`${base.value}/events`);
    events.addEventListener('snapshot', (e) => {
      applySnapshot(JSON.parse(e.data));
      connection.value = '';
    });
    events.addEventListener('activity', (e) => {
      activity.value = JSON.parse(e.data);
    });
    events.onerror = () => {
      connection.value = events.readyState === EventSource.CLOSED ? 'closed' : 'reconnecting';
    };
    const available = await request('/api/clips');
    clips.value = presentation.clips.filter((name) => available.includes(name));
  } catch (e) {
    error.value = e.message;
  }
});
onBeforeUnmount(() => events?.close());
function reloadPage() {
  window.location.reload();
}
async function run(action) {
  if (pending.value) return;
  error.value = '';
  pending.value = true;
  try {
    await action();
  } catch (e) {
    error.value = e.message;
  } finally {
    pending.value = false;
  }
}
function submit(stage) {
  run(async () => {
    await request(`${base.value}/jobs`, 'POST', { stage, ...draft.value });
  });
}
function openModal(name) {
  error.value = '';
  exported.value = '';
  paths.value = { ...state.value.storage };
  modal.value = name;
  dialogOpen.value = true;
}
function closeModal() {
  dialogOpen.value = false;
}
async function openMesh() {
  const key = state.value.views.selection.key;
  preparingMesh.value = true;
  error.value = '';
  try {
    const data = await request(`${base.value}/mesh/${key}`, 'POST');
    if (state.value.views.selection?.key === key) {
      mesh.value = data;
      openModal('mesh');
    }
  } catch (e) {
    if (state.value.views.selection?.key === key) error.value = e.message;
  } finally {
    preparingMesh.value = false;
  }
}
function saveSettings() {
  run(async () => {
    await request(`${base.value}/settings`, 'PUT', {
      intermediate: paths.value.intermediate,
      result: paths.value.result,
    });
    closeModal();
    Notify.create({ message: t('storage_saved'), type: 'positive', position: 'bottom' });
  });
}
function exportResults() {
  run(async () => {
    const directory = paths.value.export.trim();
    if (!directory.startsWith('/')) throw new Error(t('export_directory_error'));
    try {
      const data = await request(`${base.value}/export`, 'POST', { directory });
      exported.value = data.directory;
    } catch (e) {
      throw new Error(`${t('export_failed')} · ${e.message}`);
    }
  });
}

const formatRate = (rate) => Number(number(rate).toPrecision(6));
const commonFormat = computed(() => {
  const first = state.value.cameras[0];
  return state.value.cameras.every(
    (c) => c.width === first.width && c.height === first.height && c.rate === first.rate,
  )
    ? `${first.width} × ${first.height} · ${formatRate(first.rate)} fps`
    : '';
});
function scanProgress() {
  if (!activity.value.scan) return null;
  const [view, total, scanned, frames] = activity.value.scan;
  return frames
    ? {
        message: t('import_scanning', { view: view + 1, total }),
        percent: Math.floor((100 * (view + Math.min(scanned / frames, 0.99))) / total),
      }
    : { message: t('import_views_read', { count: view, total }) };
}
const sourceProgress = computed(
  () =>
    scanProgress() || (readingClip.value ? { message: t('import_reading') } : importProgress.value),
);
async function openClip(name) {
  closeModal();
  readingClip.value = true;
  try {
    await request(`${base.value}/clips/${encodeURIComponent(name)}`, 'POST');
  } catch (e) {
    Notify.create({ message: `${t('import_failed')} · ${e.message}`, type: 'negative' });
  } finally {
    readingClip.value = false;
  }
}
</script>
<template>
  <div class="nicegui-content">
    <p v-if="!state" role="status">{{ error || text('正在打开工作台…', 'Opening workspace…') }}</p>
    <div v-else class="studio-window" :lang="locale">
      <StudioHeader
        :title="presentation.title"
        :locale="locale"
        :busy="busy"
        :words="words"
        :t="t"
        @help="openModal('help')"
        @settings="openModal('settings')"
        @update:locale="locale = $event"
      />
      <SourceBar
        :state="state"
        :common-format="commonFormat"
        :source-progress="sourceProgress"
        :busy="busy"
        :t="t"
        @import="openModal('import')"
        @export="openModal('export')"
      />
      <div v-if="error && !dialogOpen" class="studio-error" role="alert">{{ error }}</div>
      <main class="studio-main">
        <ViewerPane
          :stages="stages"
          :views="state.views"
          :view="view"
          :media="media"
          :revision="revision"
          :words="words"
          :t="t"
          @update:view="view = $event"
        />
        <WorkflowPane
          :panels="panels"
          :panel="panel"
          :state="state"
          :activity="activity"
          :draft="draft"
          :dirty="dirty"
          :busy="busy"
          :locale="locale"
          :preparing-mesh="preparingMesh"
          :format-rate="formatRate"
          :t="t"
          @update:panel="panel = $event"
          @update-draft="(key, value) => (draft[key] = value)"
          @submit="submit"
          @open-mesh="openMesh"
        />
      </main>
      <q-dialog
        v-model="dialogOpen"
        :persistent="modal === 'export'"
        :aria-label="modal === 'mesh' ? t('mesh_title') : t(modal)"
        @hide="
          if (!dialogOpen) {
            modal = '';
            importProgress = null;
          }
        "
      >
        <q-card
          class="nicegui-card studio-dialog"
          :class="{
            'studio-help': modal === 'help',
            'studio-import': modal === 'import',
            'studio-mesh-dialog': modal === 'mesh',
          }"
          :lang="locale"
        >
          <ImportCapture
            v-if="modal === 'import'"
            :base="base"
            :t="t"
            :locale="locale"
            :scan="scanProgress()"
            :clips="clips"
            @progress="importProgress = $event"
            @clip="openClip"
            @close="closeModal"
          />
          <template v-else-if="modal === 'settings'"
            ><div class="studio-dialog-title">{{ t('settings_title') }}</div>
            <div class="studio-note">{{ t('storage_help') }}</div>
            <q-input
              v-for="[key, label] in [
                ['intermediate', 'intermediate_dir'],
                ['result', 'result_dir'],
              ]"
              :key="key"
              v-model="paths[key]"
              outlined
              class="w-full"
              :label="t(label)" />
            <div class="studio-error" role="alert">{{ error }}</div>
            <div class="nicegui-row row w-full justify-end">
              <q-btn flat no-caps color="primary" :label="t('cancel')" @click="closeModal" /><q-btn
                unelevated
                no-caps
                color="primary"
                :label="t('save')"
                :disable="pending"
                @click="saveSettings"
              /></div
          ></template>
          <template v-else-if="modal === 'export'"
            ><div class="studio-dialog-title">{{ t('export') }}</div>
            <q-input
              v-model="paths.export"
              outlined
              class="w-full"
              :label="t('export_directory')"
              :disable="pending || !!exported" />
            <ul class="studio-export-list">
              <li v-for="(items, key) in exportGroups" :key="key">
                <div class="studio-export-group">{{ t(key) }}</div>
                <div :class="{ 'studio-ready': items.every((k) => state.views[k]) }">
                  {{ t(items.every((k) => state.views[k]) ? 'export_ready' : 'export_waiting') }}
                </div>
                <div class="studio-export-detail">
                  {{ t(key === 'sampled_videos' ? 'export_sampled_detail' : key + '_detail') }}
                </div>
              </li>
            </ul>
            <div v-if="state.demo" class="studio-note">{{ t('export_demo') }}</div>
            <div class="studio-note studio-export-path" role="status">
              {{
                error ||
                (exported
                  ? t('export_done') + ' · ' + exported
                  : pending
                    ? t('export_running')
                    : '')
              }}
            </div>
            <div class="nicegui-row row w-full justify-end">
              <q-btn
                flat
                no-caps
                color="primary"
                :disable="pending"
                :label="t(exported ? 'close' : 'cancel')"
                @click="closeModal"
              /><q-btn
                unelevated
                no-caps
                color="primary"
                :disable="!canExport || pending || !!exported"
                :label="t('export_confirm')"
                @click="exportResults"
              /></div
          ></template>
          <template v-else-if="modal === 'help'"
            ><header class="studio-help-header">
              <h2 class="studio-dialog-title">{{ t('help') }}</h2>
              <q-btn flat no-caps color="primary" icon="close" :label="t('close')" @click="closeModal" />
            </header>
            <div class="studio-help-content" tabindex="0">
              <section v-for="topic in ['workflow', 'input', 'output']" :key="topic">
                <h3>{{ t(`help.${topic}.title`) }}</h3>
                <div class="nicegui-markdown" v-html="presentation.help[locale][topic]"></div>
                <pre v-if="topic === 'input'"><code>{{presentation.calibration}}</code></pre>
              </section>
            </div></template
          >
          <MeshPlayer
            v-else-if="modal === 'mesh' && mesh"
            class="studio-mesh-player"
            v-bind="mesh"
            :labels="words"
            @dismiss="closeModal"
          />
        </q-card>
      </q-dialog>
    </div>
  </div>
  <div id="popup" class="nicegui-error-popup" :aria-hidden="!connection" role="status">
    <span>Connection lost.</span><span v-if="connection !== 'closed'">Trying to reconnect...</span
    ><button v-else type="button" style="pointer-events: auto" @click="reloadPage">
      {{ text('重新打开', 'Reopen') }}
    </button>
  </div>
</template>
