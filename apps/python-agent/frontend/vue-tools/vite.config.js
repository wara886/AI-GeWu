import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const sourceRoot = fileURLToPath(new URL('.', import.meta.url))

export default defineConfig({
  base: '/assets/vue-tools/',
  plugins: [vue()],
  build: {
    outDir: fileURLToPath(new URL('../assets/vue-tools', import.meta.url)),
    emptyOutDir: true,
    cssCodeSplit: false,
    rollupOptions: {
      input: fileURLToPath(new URL('./src/main.js', import.meta.url)),
      output: {
        entryFileNames: 'app.js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: assetInfo => assetInfo.name?.endsWith('.css') ? 'app.css' : '[name][extname]',
      },
    },
  },
  resolve: {
    alias: {
      '@': `${sourceRoot}src`,
    },
  },
})
