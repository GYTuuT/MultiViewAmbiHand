<script setup>
import { ref, computed, watch, onScopeDispose } from 'vue';
import { LoadingBar } from 'quasar';
import VideoPicker from './video_import.js';
import ProgressBar from '../ui/ProgressBar.vue';
import { request, upload } from '../api/client.js';
const props = defineProps(['base', 't', 'locale', 'scan', 'clips']);
const emit = defineEmits(['close', 'progress', 'clip']);
const picker = ref(null),
  calibrationPicker = ref(null),
  videos = ref([null, null]),
  names = ref(['', '']);
const calibration = ref(null),
  calibrationText = ref(null),
  checking = ref(null),
  transfer = ref(null),
  reading = ref(false);
const rejectedGroup = ref(false);
const calibrationLoading = ref(false);
const ready = ref(false),
  feedback = ref(props.t('missing_video', { number: 1 })),
  error = ref(''),
  warning = ref(false),
  errors = ref([]),
  summaries = ref([]);
const controller = new AbortController();
onScopeDispose(() => controller.abort());
const progress = computed(
  () =>
    props.scan ||
    checking.value ||
    (calibrationLoading.value && { message: props.t('import_uploading'), percent: 0 }) ||
    (reading.value
      ? { message: props.t('import_saving') }
      : transfer.value === null
        ? null
        : { message: props.t('import_uploading'), percent: transfer.value }),
);
watch(progress, (v) => emit('progress', v), { flush: 'sync' });
function selected({ index, videos: headers }) {
  checking.value = null;
  error.value = '';
  rejectedGroup.value = false;
  if (index === null) names.value = headers.map((h) => h?.filename.replace(/\.[^.]+$/, '') || '');
  else names.value[index] = headers[index].filename.replace(/\.[^.]+$/, '');
  videos.value = headers;
}
async function readCalibration(file) {
  if (!file) return;
  calibrationLoading.value = true;
  LoadingBar.start();
  calibration.value = file;
  calibrationText.value = null;
  try {
    const content = await file.text();
    if (calibration.value === file) calibrationText.value = content;
  } catch (e) {
    error.value = e.message;
  } finally {
    calibrationLoading.value = false;
    LoadingBar.stop();
  }
}
function summary(v) {
  if (!v.rate_num) return props.t('import_preflight_unknown');
  const rate = Number((v.rate_num / v.rate_den).toPrecision(6));
  return `${v.rate_estimated ? '≈ ' : ''}${rate} fps${!v.rate_estimated && Number(v.rate_den) !== 1 ? ` (${v.rate_num}/${v.rate_den})` : ''} · ${Number(v.duration).toFixed(3)} s`;
}
watch(
  [videos, names, calibrationText, () => props.locale],
  ([headers], previous, cleanup) => {
    ready.value = false;
    error.value = '';
    let current = true;
    const timer = setTimeout(async () => {
      try {
        const result = await request(`${props.base}/preflight`, 'POST', {
          videos: headers,
          names: names.value.map((n) => n.trim()),
          calibration: calibrationText.value,
          locale: props.locale,
        });
        if (!current) return;
        ready.value = result.ready && !rejectedGroup.value;
        feedback.value = rejectedGroup.value ? props.t('import_input_invalid') : result.message;
        if (headers !== previous[0] && result.errors?.length) {
          errors.value = result.errors;
          summaries.value = headers
            .filter((v) => v?.rate_num)
            .map((v) => `${v.filename} · ${summary(v)}`);
          warning.value = true;
        }
      } catch (e) {
        if (current) error.value = e.message;
      }
    }, 100);
    cleanup(() => {
      current = false;
      clearTimeout(timer);
    });
  },
  { deep: true, flush: 'sync' },
);
async function apply() {
  const form = new FormData();
  for (const [i, entry] of picker.value.entries.entries()) {
    form.append('videos', entry.file);
    form.append('names', names.value[i].trim());
  }
  form.append('calibration', calibration.value);
  form.append('locale', props.locale);
  transfer.value = 0;
  error.value = '';
  try {
    await upload(
      `${props.base}/imports`,
      form,
      (n) => (transfer.value = n),
      controller.signal,
      () => (reading.value = true),
    );
    emit('close');
  } catch (e) {
    if (!controller.signal.aborted) {
      if (Array.isArray(e.detail?.errors)) {
        rejectedGroup.value = true;
        ready.value = false;
        feedback.value = props.t('import_input_invalid');
        errors.value = e.detail.errors;
        summaries.value = e.detail.summaries;
        warning.value = true;
      } else error.value = e.message;
    }
  } finally {
    transfer.value = null;
    reading.value = false;
  }
}
</script>
<template>
  <div class="studio-dialog-title">{{ t('import') }}</div>
  <VideoPicker
    ref="picker"
    class="studio-file-picker"
    @preflight-progress="
      ({ done, total }) =>
        (checking = {
          message: t('import_preflight', { count: done, total }),
          percent: Math.floor((100 * done) / total),
        })
    "
    @preflight-ready="selected"
  />
  <div class="studio-import-grid">
    <section v-if="clips.length" class="studio-import-pane">
      <div class="studio-pane-title">{{ t('clips') }}</div>
      <q-btn
        v-for="clip in clips"
        :key="clip"
        class="studio-clip"
        flat
        no-caps
        align="left"
        icon="video_library"
        :disable="!!progress"
        :label="t('clip.' + clip)"
        @click="emit('clip', clip)"
      />
    </section>
    <section class="studio-import-pane studio-local">
      <div class="studio-pane-title">{{ t('local_videos') }}</div>
      <div class="studio-note">{{ t('import_help') }}</div>
      <fieldset class="studio-import-fields" :disabled="!!progress">
        <q-btn
          outline
          no-caps
          color="primary"
          :label="t('choose_local')"
          @click="picker.pick(null)"
        />
        <div class="studio-bindings">
          <template v-for="(v, i) in videos" :key="i"
            ><div class="studio-file-slot">
              <div>{{ t('video_slot', { number: i + 1 }) }} *</div>
              <q-btn
                outline
                no-caps
                color="primary"
                :aria-label="t('video_slot', { number: i + 1 })"
                :label="v?.filename || t('choose_file')"
                @click="picker.pick(i)"
              />
              <div v-if="v" class="studio-note">{{ summary(v) }}</div>
            </div>
            <q-input v-model="names[i]" dense outlined :disable="!v" :label="t('camera')"
          /></template>
        </div>
        <input
          ref="calibrationPicker"
          class="studio-file-picker"
          type="file"
          accept=".json,application/json"
          @change="
            readCalibration($event.target.files[0]);
            $event.target.value = '';
          "
        />
        <div class="studio-file-slot">
          <div>{{ t('link_calibration') }} *</div>
          <q-btn
            outline
            no-caps
            color="primary"
            :aria-label="t('link_calibration')"
            :label="calibration?.name || t('choose_file')"
            @click="calibrationPicker.click()"
          />
        </div>
      </fieldset>
      <ProgressBar v-if="progress" class="studio-import-progress" v-bind="progress" />
      <div class="studio-note studio-import-status" role="status">
        {{ progress ? '' : error || feedback }}
      </div>
    </section>
  </div>
  <footer class="studio-import-footer">
    <q-btn
      flat
      no-caps
      color="primary"
      :label="t('cancel')"
      @click="
        controller.abort();
        emit('close');
      "
    /><q-btn
      unelevated
      no-caps
      color="primary"
      :disable="!ready || !!progress"
      :label="t('use_videos')"
      @click="apply"
    />
  </footer>
  <q-dialog v-model="warning"
    ><q-card class="nicegui-card studio-dialog studio-import-warning"
      ><div class="studio-dialog-title">{{ t('import_input_invalid') }}</div>
      <div v-for="msg in errors" :key="msg" class="studio-error">{{ msg }}</div>
      <div v-for="item in summaries" :key="item" class="studio-note">{{ item }}</div>
      <q-btn flat no-caps color="primary" :label="t('close')" @click="warning = false" /></q-card
  ></q-dialog>
</template>
