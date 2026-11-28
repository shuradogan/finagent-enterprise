<script setup>
defineProps({ message: { type: Object, required: true } });
</script>

<template>
  <div :class="['msg', message.role]">
    <div class="bubble">
      <p>{{ message.text }}</p>
      <template v-if="message.role === 'assistant' && message.meta">
        <ul v-if="message.meta.answer.citations.length" class="citations">
          <li v-for="c in message.meta.answer.citations" :key="c.chunk_id" :title="c.snippet">
            📄 {{ c.chunk_id }}
          </li>
        </ul>
        <div class="meta">
          <span class="tag">{{ message.meta.intent || "—" }}</span>
          <span v-for="t in message.meta.tools" :key="t.name + t.status" class="tag tool">
            🔧 {{ t.name }} · {{ t.status }}
          </span>
          <span v-for="f in message.meta.answer.guardrail_flags" :key="f" class="tag flag">🛡️ {{ f }}</span>
          <span class="muted">{{ Math.round(message.meta.usage.latency_ms) }} ms</span>
        </div>
      </template>
    </div>
  </div>
</template>
