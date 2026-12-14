<script setup>
import { computed } from 'vue';
import ProgressBar from '../ui/ProgressBar.vue';
import StageSummary from './StageSummary.vue';

const props = defineProps([
  'panels',
  'panel',
  'state',
  'activity',
  'draft',
  'dirty',
  'busy',
  'locale',
  'preparingMesh',
  'formatRate',
  't',
]);
defineEmits(['update:panel', 'update-draft', 'submit', 'open-mesh']);

const publishedName = (stage) => (stage === 'input' ? 'sampled' : stage);
const percentage = computed(() => Math.floor((props.activity.fraction || 0) * 100));

function panelKind(group) {
  if (group.includes(props.activity.stage)) return 'running';
  if (group.includes(props.activity.failed)) return 'error';
  return group.some((stage) => props.state.views[publishedName(stage)]) ? 'ready' : '';
}

function panelStatus(group) {
  if (group.includes(props.activity.stage)) return `${percentage.value}%`;
  if (group.includes(props.activity.failed)) return props.t('retry');
  const n = group.filter((k) => props.state.views[publishedName(k)]).length;
  return n === group.length
    ? props.t('published')
    : n
      ? props.t('part_published', { count: n, total: group.length })
      : '';
}
</script>

<template>
  <aside class="studio-console" :aria-label="t('console')">
    <h2 class="studio-region-title">{{ t('console') }}</h2>
    <section
      v-for="([icon, group], name) in panels"
      :key="name"
      class="studio-section"
      :class="{ 'studio-section-open': panel === name }"
    >
      <h3>
        <q-btn
          flat
          no-caps
          align="left"
          :icon="icon"
          class="studio-section-toggle"
          :data-panel="name"
          :aria-expanded="panel === name"
          :aria-controls="panel === name ? 'studio-panel-body' : undefined"
          @click="$emit('update:panel', name)"
        >
          <div class="studio-panel-title">{{ t('panel.' + name) }}</div>
          <div class="studio-section-status" :data-status="panelKind(group)">
            {{ panelStatus(group) }}
          </div>
          <span class="studio-chevron" aria-hidden="true"></span>
        </q-btn>
      </h3>
      <div v-if="panel === name" id="studio-panel-body" class="studio-section-body">
        <div v-if="name !== 'input' && dirty" class="studio-note">
          {{ t('resample_settings') }}
        </div>
        <template v-if="name === 'input'">
          <h4>{{ t('sampling_settings') }}</h4>
          <div class="studio-fields">
            <q-input
              v-for="key in ['start', 'end', 'fps']"
              :key="key"
              :model-value="draft[key]"
              @update:model-value="$emit('update-draft', key, $event)"
              outlined
              dense
              stack-label
              :name="key"
              :label="t(key)"
              :aria-label="t(key)"
              :disable="busy"
            />
          </div>
          <template v-if="state.ds">
            <h4>{{ t('rectification_settings') }}</h4>
            <div class="studio-fields">
              <q-input
                v-for="key in ['ds_fov_deg', 'ds_pitch_deg']"
                :key="key"
                :model-value="draft[key]"
                @update:model-value="$emit('update-draft', key, $event)"
                outlined
                dense
                stack-label
                inputmode="decimal"
                :name="key"
                :label="t(key)"
                :disable="busy"
              />
            </div>
          </template>
        </template>
        <template v-for="stage in group" :key="stage">
          <ProgressBar
            v-if="activity.stage === stage"
            :message="locale === 'en' ? activity.message_en : activity.message"
            :percent="percentage"
            :label="t('task.' + publishedName(stage))"
          />
          <q-btn
            v-else
            unelevated
            no-caps
            color="primary"
            class="studio-task"
            :data-job="stage"
            :disable="busy || !state.ready.includes(stage) || (stage !== 'input' && dirty)"
            :label="t('task.' + publishedName(stage))"
            @click="$emit('submit', stage)"
          />
          <div v-if="activity.failed === stage" class="studio-error" role="alert">
            {{ t('progress_failed') }} · {{ activity.message }}
          </div>
        </template>
        <div v-if="name === 'input' && dirty" class="studio-note">
          {{ t('resample_settings') }}
        </div>
        <div v-if="!state.ready.includes(group[0])" class="studio-note">
          {{
            t(
              {
                detection: 'require_sampling',
                estimate: 'require_detection',
                selection: 'require_estimation',
              }[name],
            )
          }}
        </div>
        <StageSummary
          v-for="stage in group.map(publishedName).filter((k) => state.views[k])"
          :key="stage"
          :stage="stage"
          :item="state.views[stage]"
          :state="state"
          :t="t"
        />
        <section v-if="name === 'input'" class="studio-stats">
          <h4>{{ t('camera') }}</h4>
          <table class="studio-result-table">
            <thead>
              <tr>
                <th v-for="k in ['camera', 'resolution', 'sample_rate']" :key="k" scope="col">
                  {{ t(k) }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="cam in state.cameras" :key="cam.name">
                <th scope="row">{{ cam.name }}</th>
                <td>{{ cam.width }} × {{ cam.height }}</td>
                <td>{{ formatRate(cam.rate) }} fps</td>
              </tr>
            </tbody>
          </table>
        </section>
        <template v-if="name === 'selection'">
          <ProgressBar
            v-if="activity.mesh_done != null"
            :label="t('open_3d')"
            :message="t('mesh_decoding', { done: activity.mesh_done, total: state.samples })"
            :percent="Math.floor((100 * activity.mesh_done) / state.samples)"
          />
          <q-btn
            v-else
            outline
            no-caps
            color="primary"
            class="studio-task"
            aria-haspopup="dialog"
            :label="t('open_3d')"
            :disable="!state.views.selection || preparingMesh"
            @click="$emit('open-mesh')"
          />
        </template>
      </div>
    </section>
  </aside>
</template>
