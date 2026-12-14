<script setup>
defineProps(['label', 'message', 'percent']);
</script>
<template>
  <div
    class="studio-progress"
    :class="{ 'studio-progress-indeterminate': percent == null }"
    role="progressbar"
    :aria-label="label || message"
    :aria-valuenow="percent"
    :style="percent == null ? undefined : { '--studio-progress': percent + '%' }"
  >
    <div class="studio-progress-label" :title="message">{{ message }}</div>
    <div class="studio-progress-value">{{ percent == null ? '' : percent + '%' }}</div>
  </div>
</template>
