<script setup>
import Videos from '../players/synchronized_videos.js';

defineProps(['stages', 'views', 'view', 'media', 'revision', 'words', 't']);
defineEmits(['update:view']);
</script>

<template>
  <section class="studio-viewer" :aria-label="t('viewer')">
    <h2 class="studio-region-title">{{ t('viewer') }}</h2>
    <nav class="studio-stages" :aria-label="t('stages')">
      <q-btn
        v-for="name in stages"
        :key="name"
        flat
        no-caps
        class="studio-stage"
        :disable="!views[name]"
        :aria-label="t('view.' + name) + ' · ' + t(views[name] ? 'ready' : 'unpublished')"
        :aria-pressed="view === name"
        @click="$emit('update:view', name)"
      >
        <span class="studio-light" aria-hidden="true"></span>
        <div>{{ t('view.' + name) }}</div>
      </q-btn>
    </nav>
    <div class="studio-canvas">
      <Videos
        v-if="media"
        :key="views.source.key"
        :sources="media.sources"
        :start="media.start"
        :end="media.end"
        :tolerance="1 / media.rate"
        :revision="revision"
        :reset="false"
        :labels="words"
      />
    </div>
  </section>
</template>
