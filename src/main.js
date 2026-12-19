import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { normalize, personalMatch, recognizeMotion } from './recognition.js';
import './style.css';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const toggle = $('camera-toggle');
const indicator = $('camera-indicator');
const message = $('message');
const add = $('add-letter');
const announcer = $('announcement');
const letters = 'ABCDEFGHIKLMNOPQRSTUVWXY';
const connections = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let classifier, landmarker, stream, frameId, lastVideoTime = -1, lastDetectAt = 0;
let stableLetter = '', candidate = '', candidateFrames = 0, previousPrompt = '';
let autoArmed = true, noHandFrames = 0;
const calibrationKey = 'samvadini.calibration.v1';
let calibration = {}, calibrationTarget = '', calibrationFrames = [], motionStartedAt = 0, motionFrames = [], motionSuggestion = '';

function announce(text) { announcer.textContent = text; }

try {
  const saved = JSON.parse(localStorage.getItem(calibrationKey) || '{}');
  for (const letter of 'RGNU') if (Array.isArray(saved[letter])) {
    const examples = saved[letter].filter(item => Array.isArray(item) && item.length === 63 && item.every(Number.isFinite)).slice(0, 12);
    if (examples.length) calibration[letter] = examples;
  }
} catch { /* Calibration is optional if storage is unavailable. */ }
function saveCalibration() { try { localStorage.setItem(calibrationKey, JSON.stringify(calibration)); } catch { announce('Calibration works for this visit; browser storage is unavailable.'); } }
function showCalibration() {
  document.querySelectorAll('[data-cal-letter]').forEach(button => button.classList.toggle('saved', Boolean(calibration[button.dataset.calLetter])));
  const saved = Object.keys(calibration);
  $('calibration-status').textContent = saved.length ? `Saved samples for ${saved.join(', ')}.` : 'No personal samples saved yet.';
}
showCalibration();

function classify(points) {
  const vector = normalize(points);
  let values = vector.map((v, i) => (v-classifier.mean[i])/classifier.scale[i]);
  classifier.weights.forEach((weights, layer) => {
    const next = classifier.biases[layer].slice();
    for (let i = 0; i < values.length; i++) for (let j = 0; j < next.length; j++) next[j] += values[i] * weights[i][j];
    values = layer === classifier.weights.length - 1 ? next : next.map(v => Math.max(0, v));
  });
  const peak = Math.max(...values);
  const exp = values.map(v => Math.exp(v-peak));
  const total = exp.reduce((a,b) => a+b, 0);
  const index = exp.indexOf(Math.max(...exp));
  return personalMatch(vector, calibration, { letter: classifier.classes[index], confidence: exp[index]/total });
}

async function loadModels() {
  if (landmarker && classifier) return;
  toggle.textContent = 'Loading model…';
  toggle.disabled = true;
  try {
    const [model, vision] = await Promise.all([
      fetch('/models/classifier.json').then(r => { if (!r.ok) throw new Error('Could not load classifier'); return r.json(); }),
      FilesetResolver.forVisionTasks('/wasm'),
    ]);
    classifier = model;
    landmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'GPU' },
      runningMode: 'VIDEO',
      numHands: 1,
      minHandDetectionConfidence: 0.6,
      minTrackingConfidence: 0.6,
    });
  } catch (error) {
    // Some devices cannot create the GPU delegate; CPU still works.
    if (classifier && error.message !== 'Could not load classifier') {
      const vision = await FilesetResolver.forVisionTasks('/wasm');
      landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'CPU' },
        runningMode: 'VIDEO', numHands: 1,
      });
    } else throw error;
  } finally {
    toggle.disabled = false;
  }
}

function drawHand(points) {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle = '#b4f2d0'; ctx.lineWidth = Math.max(2, canvas.width/300);
  ctx.fillStyle = '#d7ffe6';
  for (const [a,b] of connections) {
    ctx.beginPath(); ctx.moveTo(points[a].x*canvas.width,points[a].y*canvas.height);
    ctx.lineTo(points[b].x*canvas.width,points[b].y*canvas.height); ctx.stroke();
  }
  for (const p of points) { ctx.beginPath(); ctx.arc(p.x*canvas.width,p.y*canvas.height,Math.max(3,canvas.width/190),0,Math.PI*2); ctx.fill(); }
}

export function captureCalibration(points) {
  calibrationFrames.push(normalize(points));
  $('calibration-status').textContent = `Capturing ${calibrationTarget}: ${calibrationFrames.length}/24 frames. Keep the sign steady.`;
  if (calibrationFrames.length < 24) return;
  calibration[calibrationTarget] = calibrationFrames.filter((_, i) => i % 2 === 0);
  saveCalibration();
  const letter = calibrationTarget;
  calibrationTarget = ''; calibrationFrames = [];
  showCalibration(); announce(`Saved personal samples for ${letter}`);
}

function finishMotion() {
  motionStartedAt = 0;
  const result = recognizeMotion(motionFrames);
  motionFrames = [];
  motionSuggestion = result?.letter || '';
  $('record-motion').disabled = false;
  $('record-motion').textContent = 'Record movement';
  $('confirm-motion').hidden = !motionSuggestion;
  if (motionSuggestion) {
    $('confirm-motion').textContent = `Add ${motionSuggestion}`;
    $('motion-status').textContent = `Possible ${motionSuggestion}. Check the letter before adding; this motion check is experimental.`;
  } else $('motion-status').textContent = 'No clear J/Z movement found. Try a slower, larger trace or type the letter.';
  announce($('motion-status').textContent);
}

document.querySelectorAll('[data-cal-letter]').forEach(button => button.addEventListener('click', () => {
  if (!stream) return announce('Start the camera before calibrating');
  motionStartedAt = 0; motionFrames = []; $('record-motion').disabled = false; $('record-motion').textContent = 'Record movement';
  calibrationTarget = button.dataset.calLetter; calibrationFrames = [];
  autoArmed = false;
  $('calibration-status').textContent = `Hold ${calibrationTarget} steady in view. Capturing 24 frames…`;
  renderPrediction(null);
}));
$('clear-calibration').addEventListener('click', () => { calibration = {}; calibrationTarget = ''; calibrationFrames = []; saveCalibration(); showCalibration(); announce('Personal samples cleared'); });
$('record-motion').addEventListener('click', () => {
  if (!stream) return announce('Start the camera before recording movement');
  calibrationTarget = ''; calibrationFrames = [];
  motionFrames = []; motionSuggestion = ''; motionStartedAt = performance.now();
  autoArmed = false;
  $('confirm-motion').hidden = true;
  $('record-motion').disabled = true; $('record-motion').textContent = 'Recording…';
  $('motion-status').textContent = 'Trace J or Z now, with one hand in frame…';
  renderPrediction(null);
});
$('confirm-motion').addEventListener('click', () => {
  if (!motionSuggestion || message.value.length >= message.maxLength) return;
  message.value += motionSuggestion; announce(`Added ${motionSuggestion}. Review the message before sharing.`);
  motionSuggestion = ''; $('confirm-motion').hidden = true; $('motion-status').textContent = 'Ready for another movement.';
});

export function renderPrediction(result) {
  const recognized = result && result.confidence >= 0.65 ? result.letter : '';
  if (recognized && recognized === candidate) candidateFrames++;
  else { candidate = recognized; candidateFrames = recognized ? 1 : 0; }
  stableLetter = candidateFrames >= 5 ? candidate : '';
  if (!result) {
    noHandFrames++;
    if (noHandFrames >= 4) autoArmed = true;
  } else noHandFrames = 0;
  if ($('auto-capture').checked && autoArmed && candidateFrames >= 12 && result?.confidence >= 0.85 && message.value.length < message.maxLength) {
    message.value += candidate;
    autoArmed = false;
    announce(`Added ${candidate}. Move your hand out of frame before the next letter.`);
  }
  $('detected').hidden = !result;
  $('letter').textContent = result?.letter || '—';
  $('confidence').textContent = !autoArmed ? 'Added · move hand away' : stableLetter ? $('auto-capture').checked ? 'Hold to add' : 'Ready to add' : result ? 'Hold your sign steady' : '';
  add.disabled = !stableLetter;
  const match = stableLetter && stableLetter === $('prompt-letter').textContent;
  $('prompt-label').textContent = match ? 'Nice work — you found the handshape!' : 'Try signing this letter.';
  document.querySelector('.practice-card').classList.toggle('matched', Boolean(match));
}

function loop() {
  if (!stream) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime && performance.now() - lastDetectAt >= 70) {
    lastDetectAt = performance.now();
    lastVideoTime = video.currentTime;
    try {
      const result = landmarker.detectForVideo(video, performance.now());
      const points = result.landmarks?.[0];
      if (points) {
        drawHand(points);
        if (calibrationTarget) captureCalibration(points);
        else if (motionStartedAt) motionFrames.push(points.map(({x,y,z}) => ({x,y,z})));
        else renderPrediction(classify(points));
      } else {
        ctx.clearRect(0,0,canvas.width,canvas.height);
        if (!calibrationTarget && !motionStartedAt) renderPrediction(null);
      }
      if (motionStartedAt && performance.now() - motionStartedAt >= 2200) finishMotion();
    } catch (error) { console.error('Recognition paused:', error); stopCamera(); showError('Recognition stopped. Please try starting the camera again.'); return; }
  }
  frameId = requestAnimationFrame(loop);
}

function showError(text) { $('camera-error').textContent = text; $('camera-error').hidden = false; announce(text); }
function stopCamera() {
  cancelAnimationFrame(frameId); stream?.getTracks().forEach(track => track.stop()); stream = null;
  video.srcObject = null; toggle.textContent = 'Start camera ↗';
  indicator.textContent = 'Camera off'; indicator.classList.remove('on');
  $('placeholder').hidden = false; $('stage').classList.remove('live');
  renderPrediction(null); ctx.clearRect(0,0,canvas.width,canvas.height);
  autoArmed = true; noHandFrames = 0;
  calibrationTarget = ''; calibrationFrames = []; motionStartedAt = 0; motionFrames = []; motionSuggestion = '';
  $('record-motion').disabled = false; $('record-motion').textContent = 'Record movement'; $('confirm-motion').hidden = true;
  $('motion-status').textContent = 'Needs a live camera.';
}

toggle.addEventListener('click', async () => {
  if (stream) { stopCamera(); return; }
  $('camera-error').hidden = true;
  if (!navigator.mediaDevices?.getUserMedia) { showError('Camera access requires HTTPS or localhost and a supported browser.'); return; }
  try {
    await loadModels();
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 } } });
    video.srcObject = stream;
    await video.play();
    $('placeholder').hidden = true; $('stage').classList.add('live');
    indicator.textContent = 'Camera live'; indicator.classList.add('on');
    toggle.textContent = 'Stop camera';
    $('motion-status').textContent = 'Ready. Record a slow J or Z trace when you want to try the experimental check.';
    lastVideoTime = -1; loop(); announce('Camera started. Hold one hand in frame.');
  } catch (error) {
    stopCamera();
    showError(error.name === 'NotAllowedError' ? 'Camera permission was denied. Allow access in your browser and try again.' : 'Could not start the camera or recognition model. Check camera access and try again.');
    console.error(error);
  }
});

add.addEventListener('click', () => { if (!stableLetter || message.value.length >= message.maxLength) return; message.value += stableLetter; autoArmed = false; announce(`Added ${stableLetter}`); });
document.querySelectorAll('[data-manual-letter]').forEach(button => button.addEventListener('click', () => {
  if (message.value.length >= message.maxLength) return;
  message.value += button.dataset.manualLetter;
  announce(`Added ${button.dataset.manualLetter} manually`);
}));
$('space').addEventListener('click', () => { message.value += ' '; message.focus(); });
$('backspace').addEventListener('click', () => { message.value = message.value.slice(0,-1); message.focus(); });
$('clear').addEventListener('click', () => { message.value = ''; announce('Message cleared'); message.focus(); });
$('copy').addEventListener('click', async () => {
  if (!message.value) return announce('Nothing to copy yet');
  try { await navigator.clipboard.writeText(message.value); announce('Message copied'); $('copy').textContent = '✓  Copied'; setTimeout(() => $('copy').textContent = '▢   Copy', 1600); }
  catch { announce('Copy is unavailable. Select the text and copy it manually.'); }
});
function speakMessage() {
  if (!message.value.trim()) return announce('Add a message before speaking');
  if (!('speechSynthesis' in window)) return announce('Speech is unavailable in this browser');
  speechSynthesis.cancel(); const utterance = new SpeechSynthesisUtterance(message.value); utterance.rate = 0.9; speechSynthesis.speak(utterance);
  announce('Speaking message');
}
$('speak').addEventListener('click', speakMessage);
$('speak-primary').addEventListener('click', speakMessage);
$('listener-speak').addEventListener('click', speakMessage);

const listenerView = $('listener-view');
function closeListener() { listenerView.hidden = true; $('app').inert = false; document.body.classList.remove('showing-listener'); $('show-message').focus(); }
$('show-message').addEventListener('click', () => {
  if (!message.value.trim()) return announce('Add a message before showing it');
  $('listener-message').textContent = message.value;
  listenerView.hidden = false; $('app').inert = true; document.body.classList.add('showing-listener'); $('close-listener').focus();
});
$('close-listener').addEventListener('click', closeListener);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && !listenerView.hidden) closeListener(); });
function insertPhrase(phrase) {
  message.value = message.value.trim() ? `${message.value.trim()} ${phrase}`.slice(0, message.maxLength) : phrase;
  announce(`Added quick phrase: ${phrase}`);
}
document.querySelectorAll('[data-phrase]').forEach(button => button.addEventListener('click', () => insertPhrase(button.dataset.phrase)));

const phraseKey = 'samvadini.phrases.v1';
let customPhrases = [];
try {
  const saved = JSON.parse(localStorage.getItem(phraseKey) || '[]');
  if (Array.isArray(saved)) customPhrases = saved.filter(item => typeof item === 'string' && item.length > 0 && item.length <= 80).slice(0, 6);
} catch { /* Private browsing can block storage. Phrases still work for this visit. */ }
function savePhrases() { try { localStorage.setItem(phraseKey, JSON.stringify(customPhrases)); } catch { announce('Phrase saved for this visit only. Browser storage is unavailable.'); } }
function renderPhrases() {
  const list = $('custom-phrases');
  list.replaceChildren();
  customPhrases.forEach((phrase, index) => {
    const row = document.createElement('span');
    row.className = 'saved-phrase';
    const use = document.createElement('button');
    use.type = 'button'; use.textContent = phrase; use.title = `Add ${phrase}`;
    use.addEventListener('click', () => insertPhrase(phrase));
    const remove = document.createElement('button');
    remove.type = 'button'; remove.className = 'remove-phrase'; remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove phrase: ${phrase}`);
    remove.addEventListener('click', () => { customPhrases.splice(index, 1); savePhrases(); renderPhrases(); announce('Phrase removed'); });
    row.append(use, remove); list.append(row);
  });
  $('phrase-input').disabled = customPhrases.length >= 6;
  $('phrase-form').querySelector('button').disabled = customPhrases.length >= 6;
  $('phrase-input').placeholder = customPhrases.length >= 6 ? 'Six phrase limit reached' : 'Add a personal phrase';
}
$('phrase-form').addEventListener('submit', event => {
  event.preventDefault();
  const phrase = $('phrase-input').value.trim().replace(/\s+/g, ' ');
  if (!phrase || customPhrases.length >= 6) return;
  if (customPhrases.some(item => item.toLocaleLowerCase() === phrase.toLocaleLowerCase())) return announce('Phrase already saved');
  customPhrases.push(phrase); savePhrases(); renderPhrases(); $('phrase-input').value = ''; announce('Personal phrase saved');
});
renderPhrases();
$('new-prompt').addEventListener('click', () => {
  let next; do { next = letters[Math.floor(Math.random()*letters.length)]; } while (next === previousPrompt);
  previousPrompt = next; $('prompt-letter').textContent = next; $('prompt-label').textContent = 'Try signing this letter.';
  document.querySelector('.practice-card').classList.remove('matched'); announce(`Practice letter ${next}`);
});
previousPrompt = $('prompt-letter').textContent;
window.addEventListener('pagehide', stopCamera);
