import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      "/v1": process.env.FINAGENT_API_URL || "http://localhost:8000",
      "/health": process.env.FINAGENT_API_URL || "http://localhost:8000",
    },
  },
});
