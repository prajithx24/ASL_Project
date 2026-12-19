import test from 'node:test';
import assert from 'node:assert/strict';
import { personalMatch, recognizeMotion } from '../src/recognition.js';

const interpolate = (vertices) => Array.from({length: 25}, (_, i) => {
  const t = i / 24 * (vertices.length - 1), k = Math.min(Math.floor(t), vertices.length - 2), f = t-k;
  return {x: vertices[k][0] + (vertices[k+1][0]-vertices[k][0])*f, y: vertices[k][1] + (vertices[k+1][1]-vertices[k][1])*f};
});
function frames(vertices, letter) {
  return interpolate(vertices).map(point => {
    const hand = Array.from({length:21}, () => ({x:.5,y:.5,z:0}));
    hand[12] = {x:.5,y:.3,z:0};
    hand[8] = letter === 'Z' ? {x:.35+point.x*.18,y:.3+point.y*.18,z:0} : {x:.53,y:.49,z:0};
    hand[20] = letter === 'J' ? {x:.35+point.x*.18,y:.3+point.y*.18,z:0} : {x:.53,y:.49,z:0};
    return hand;
  });
}

test('personal match corrects a close calibrated handshape', () => {
  const example = Array(63).fill(0), base = {letter:'U',confidence:.7};
  assert.equal(personalMatch(example, {R:[example]}, base).letter, 'R');
  assert.equal(personalMatch(Array(63).fill(1), {R:[example]}, base), base);
});

test('guided motion finds J and Z reference paths, but rejects a still hand', () => {
  const j = frames([[.15,0],[.15,.35],[.25,.75],[.45,1],[.75,.85],[1,.55]], 'J');
  const z = frames([[0,0],[1,0],[0,1],[1,1]], 'Z');
  assert.equal(recognizeMotion(j)?.letter, 'J');
  assert.equal(recognizeMotion(z)?.letter, 'Z');
  assert.equal(recognizeMotion(frames([[0,0],[0,0],[0,0]], 'J')), null);
});
