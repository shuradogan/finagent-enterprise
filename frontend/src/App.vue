<script setup>
import { nextTick, ref } from "vue";
import ChatMessage from "./components/ChatMessage.vue";
import ConfirmCard from "./components/ConfirmCard.vue";
import { confirmAction, sendMessage } from "./api.js";

const customers = { C001: "Ayşe Yılmaz", C002: "Mehmet Demir", C003: "Zeynep Kaya" };
const customerId = ref("C001");
const sessionId = ref(crypto.randomUUID().slice(0, 12));
const messages = ref([
  { role: "assistant", text: "Merhaba! Ürünler, ücretler, kart işlemleri, işlem itirazı ve sipariş/iade konularında yardımcı olabilirim." },
]);
const input = ref("");
const busy = ref(false);
const pending = ref(null);
const error = ref("");
const scroller = ref(null);

function push(role, text, meta = null) {
  messages.value.push({ role, text, meta });
  nextTick(() => scroller.value?.scrollTo({ top: scroller.value.scrollHeight, behavior: "smooth" }));
}

function handle(body) {
  push("assistant", body.answer.answer, body);
  pending.value = body.answer.pending_action;
}

async function send() {
  const text = input.value.trim();
  if (!text || busy.value) return;
  input.value = "";
  push("user", text);
  busy.value = true;
  error.value = "";
  try {
    handle(await sendMessage(customerId.value, sessionId.value, text));
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = false;
  }
}

async function decide(approve) {
  busy.value = true;
  try {
    handle(await confirmAction(customerId.value, sessionId.value, pending.value.id, approve));
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = false;
  }
}

function resetSession() {
  sessionId.value = crypto.randomUUID().slice(0, 12);
  messages.value = messages.value.slice(0, 1);
  pending.value = null;
}
</script>

<template>
  <div class="app">
    <header>
      <h1>DemoBank Asistan</h1>
      <div class="controls">
        <select v-model="customerId" @change="resetSession">
          <option v-for="(name, id) in customers" :key="id" :value="id">{{ id }} · {{ name }}</option>
        </select>
        <button @click="resetSession">Yeni oturum</button>
      </div>
    </header>

    <main ref="scroller">
      <ChatMessage v-for="(m, i) in messages" :key="i" :message="m" />
      <ConfirmCard v-if="pending" :action="pending" :busy="busy" @decide="decide" />
      <p v-if="busy" class="muted typing">Asistan yazıyor…</p>
      <p v-if="error" class="error">{{ error }}</p>
    </main>

    <footer>
      <input v-model="input" placeholder="Mesajınızı yazın…" :disabled="busy" @keyup.enter="send" />
      <button class="primary" :disabled="busy || !input.trim()" @click="send">Gönder</button>
    </footer>
  </div>
</template>
