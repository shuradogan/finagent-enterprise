<script setup>
defineProps({ action: { type: Object, required: true }, busy: Boolean });
const emit = defineEmits(["decide"]);
</script>

<template>
  <div class="confirm">
    <strong>Onayınız gerekiyor</strong>
    <p>{{ action.summary }}</p>
    <small>Bu işlem siz onaylamadan gerçekleştirilmez. Onay süresi: {{ new Date(action.expires_at).toLocaleTimeString("tr-TR") }}</small>
    <div class="actions">
      <button class="primary" :disabled="busy" @click="emit('decide', true)">Onayla</button>
      <button :disabled="busy" @click="emit('decide', false)">Vazgeç</button>
    </div>
  </div>
</template>
