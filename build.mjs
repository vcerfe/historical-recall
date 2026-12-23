import { build } from 'esbuild';
import { mkdir, copyFile } from 'node:fs/promises';
await mkdir('release', { recursive: true });
await build({
  entryPoints: ['src/main.ts'],
  bundle: true,
  external: ['obsidian'],
  format: 'cjs',
  platform: 'browser',
  target: 'es2022',
  minify: true,
  outfile: 'release/main.js',
});
for (const name of ['styles.css', 'manifest.json']) await copyFile(name, 'release/' + name);
