<script setup>
import { computed, ref } from 'vue';
const props = defineProps(['stage', 'item', 'state', 't']);
const menu = ref(false);
const coverage = computed(() => props.item.coverage);
const percentage = (n) => `${((100 * n) / coverage.value.frames).toFixed(1)}%`;
const columns = computed(() =>
  props.stage === 'sampled'
    ? []
    : props.stage === 'selection'
      ? ['hand', 'valid_times', 'coverage']
      : ['camera', 'left_hand', 'right_hand'],
);
const rows = computed(() => {
  const { stage, t, state, item } = props;
  if (stage === 'sampled')
    return [
      [t('sample_range'), state.sample_range.map((n) => n.toFixed(2)).join('–') + ' s'],
      [t('sample_rate'), Number(item.rate.toPrecision(6)) + ' fps'],
      [t('sample_count'), state.samples],
    ];
  const c = coverage.value;
  if (stage === 'selection')
    return [
      ['left_hand', c.hands.left],
      ['right_hand', c.hands.right],
      ['both_hands', c.both_valid],
    ].map(([key, n]) => [t(key), `${n}/${c.frames}`, percentage(n)]);
  return c.views.map((row, i) => [
    state.cameras[i].name,
    ...['left', 'right'].map((k) => `${row[k]}/${c.frames} · ${percentage(row[k])}`),
  ]);
});
function download(url, name) {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  menu.value = false;
}
const downloads = computed(() =>
  Object.entries(props.item.downloads).sort(
    ([a], [b]) => Number(b === 'report.mp4') - Number(a === 'report.mp4'),
  ),
);
</script>
<template>
  <section class="studio-stats">
    <h4>{{ t(stage === 'sampled' ? 'sampling_results' : stage + '_stats') }}</h4>
    <table class="studio-result-table">
      <thead v-if="columns.length">
        <tr>
          <th v-for="key in columns" scope="col" :key="key">{{ t(key) }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="[label, ...values] in rows" :key="label">
          <th scope="row">{{ label }}</th>
          <td v-for="(value, i) in values" :key="i">{{ value }}</td>
        </tr>
      </tbody>
    </table>
    <div v-if="stage === 'detection'" class="studio-note">{{ t('filled_boxes') }}</div>
    <div v-if="stage === 'pose'" class="studio-note">
      {{ t('motion_count', { count: coverage.motion_edges }) }}
    </div>
    <div v-if="stage === 'sampled' || downloads.length" class="studio-downloads">
      <q-btn
        v-if="stage === 'sampled'"
        flat
        dense
        no-caps
        color="primary"
        icon="download"
        :label="t('sampled_videos')"
        ><q-menu v-model="menu" class="studio-menu"
          ><q-item
            v-for="v in item.sources"
            :key="v.url"
            clickable
            @click="download(v.url, v.name + '.mp4')"
            ><q-item-section>{{ v.name }}</q-item-section></q-item
          ></q-menu
        ></q-btn
      >
      <q-btn
        v-for="[name, url] in downloads"
        :key="name"
        flat
        dense
        no-caps
        color="primary"
        icon="download"
        :label="
          t(
            name === 'samples.json'
              ? 'download_mapping'
              : name === 'report.mp4'
                ? 'download_report'
                : 'download_' + stage,
          )
        "
        @click="download(url, name)"
      />
    </div>
  </section>
</template>
