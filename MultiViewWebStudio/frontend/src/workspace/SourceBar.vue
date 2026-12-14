<script setup>
import ProgressBar from '../ui/ProgressBar.vue';

defineProps(['state', 'commonFormat', 'sourceProgress', 'busy', 't']);
defineEmits(['import', 'export']);
</script>

<template>
  <section class="studio-source">
    <div class="studio-source-copy">
      <h2>{{ t(state.title) }}</h2>
      <div class="studio-source-meta">
        <div>{{ t('camera_count', { count: state.cameras.length }) }}</div>
        <div v-if="commonFormat">{{ commonFormat }}</div>
        <div>
          {{
            t('range', {
              start: state.views.source.start.toFixed(2),
              end: state.views.source.end.toFixed(2),
            })
          }}
        </div>
        <div class="studio-calibrated">{{ t('calibrated') }}</div>
      </div>
    </div>
    <div class="studio-source-actions">
      <ProgressBar
        v-if="sourceProgress"
        v-bind="sourceProgress"
        class="studio-import-progress"
      />
      <q-btn
        v-else
        unelevated
        no-caps
        color="primary"
        :label="t('import_button')"
        :disable="busy"
        @click="$emit('import')"
      />
      <q-btn
        outline
        no-caps
        color="primary"
        :label="t('export')"
        @click="$emit('export')"
      />
    </div>
  </section>
</template>
