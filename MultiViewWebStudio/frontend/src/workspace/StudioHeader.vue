<script setup>
import ThemeToggle from '../ui/theme_toggle.js';

defineProps(['title', 'locale', 'busy', 'words', 't']);
defineEmits(['help', 'settings', 'update:locale']);
</script>

<template>
  <header class="studio-header">
    <div class="studio-brand">
      <q-icon name="view_in_ar" class="studio-symbol" />
      <h1>{{ title }}</h1>
    </div>
    <div class="studio-header-actions">
      <div class="studio-header-group">
        <q-btn
          flat
          icon="help_outline"
          class="studio-help-button"
          aria-haspopup="dialog"
          :title="t('help')"
          :aria-label="t('help')"
          @click="$emit('help')"
        />
        <ThemeToggle :label="t('theme')" :labels="words" />
      </div>
      <div class="studio-header-group">
        <div class="studio-toggle" role="group" :aria-label="t('language')">
          <q-btn
            v-for="[key, label] in [
              ['zh-CN', 'CN'],
              ['en', 'EN'],
            ]"
            :key="key"
            flat
            no-caps
            :label="label"
            :aria-pressed="locale === key"
            @click="$emit('update:locale', key)"
          />
        </div>
        <q-btn
          flat
          no-caps
          color="primary"
          class="studio-settings"
          :disable="busy"
          :label="t('settings')"
          @click="$emit('settings')"
        />
      </div>
    </div>
  </header>
</template>
