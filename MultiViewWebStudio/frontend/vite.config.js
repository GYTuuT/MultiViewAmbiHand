import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';

const local = (path) => fileURLToPath(new URL(path, import.meta.url));
const assets = JSON.parse(
  execFileSync(process.env.STUDIO_PYTHON || 'python', [local('./scripts/generate_presentation.py')], {
    cwd: local('../..'),
    encoding: 'utf8',
  }),
);
export default defineConfig({
  plugins: [vue()],
  define: { __STUDIO_PRESENTATION__: JSON.stringify(assets.presentation) },
  build: { license: { fileName: 'THIRD-PARTY-LICENSES.md' } },
  resolve: {
    alias: {
      vue: 'vue/dist/vue.esm-bundler.js',
      '@nicegui-css': assets.styles,
    },
  },
  server: {
    fs: { allow: [local('.'), assets.styles] },
    proxy: { '/api': 'http://127.0.0.1:8096' },
  },
});
