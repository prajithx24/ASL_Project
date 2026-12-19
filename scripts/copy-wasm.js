import { cpSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';

const source = resolve('node_modules/@mediapipe/tasks-vision/wasm');
const target = resolve('public/wasm');
mkdirSync(target, { recursive: true });
for (const file of [
  'vision_wasm_internal.wasm',
  'vision_wasm_internal.js',
  'vision_wasm_nosimd_internal.wasm',
  'vision_wasm_nosimd_internal.js',
]) cpSync(resolve(source, file), resolve(target, file));
