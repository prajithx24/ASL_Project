export function normalize(landmarks) {
  const wrist = landmarks[0];
  const distances = landmarks.map(({x,y,z}) => Math.hypot(x-wrist.x,y-wrist.y,z-wrist.z));
  const scale = Math.max(...distances, 1e-6);
  return landmarks.flatMap(({x,y,z}) => [(x-wrist.x)/scale,(y-wrist.y)/scale,(z-wrist.z)/scale]);
}

function distance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return Math.sqrt(sum);
}

export function personalMatch(vector, samples, base) {
  const ranked = Object.entries(samples).filter(([, examples]) => Array.isArray(examples) && examples.length).map(([letter, examples]) => ({
    letter, distance: Math.min(...examples.map(sample => distance(vector, sample))),
  })).sort((a, b) => a.distance - b.distance);
  if (!ranked.length) return base;
  const nearest = ranked[0], next = ranked[1];
  // A single saved sign must be almost identical. With competing letters, require a margin.
  const safe = next ? nearest.distance < 0.42 && next.distance - nearest.distance > 0.08 : nearest.distance < 0.18;
  return safe ? { letter: nearest.letter, confidence: 0.9, personalized: true } : base;
}

export function letterConsensus(history) {
  const recent = history.slice(-12);
  const votes = new Map();
  for (const result of recent) if (result.confidence >= 0.55) {
    const item = votes.get(result.letter) || {count:0, total:0};
    item.count++; item.total += result.confidence;
    votes.set(result.letter, item);
  }
  const ranked = [...votes].sort((a,b) => b[1].count-a[1].count);
  if (!ranked.length) return {letter:'', ready:false};
  const [letter, winning] = ranked[0];
  const stable = winning.count >= 5 && winning.count >= recent.length * 0.65 && winning.total / winning.count >= 0.6;
  const ready = stable && recent.length === 12 && winning.count >= 9 && winning.total / winning.count >= 0.7 && recent.slice(-2).some(item => item.letter === letter);
  return {letter: stable ? letter : '', ready};
}

function resample(points, count = 16) {
  const lengths = [0];
  for (let i = 1; i < points.length; i++) lengths.push(lengths[i - 1] + Math.hypot(points[i].x-points[i-1].x, points[i].y-points[i-1].y));
  const total = lengths.at(-1);
  if (!total) return null;
  return Array.from({length: count}, (_, k) => {
    const target = k * total / (count - 1);
    let i = 1;
    while (i < lengths.length - 1 && lengths[i] < target) i++;
    const portion = (target - lengths[i-1]) / Math.max(lengths[i] - lengths[i-1], 1e-6);
    return { x: points[i-1].x + portion * (points[i].x-points[i-1].x), y: points[i-1].y + portion * (points[i].y-points[i-1].y) };
  });
}

function shapeError(path, template) {
  const xs = path.map(p => p.x), ys = path.map(p => p.y);
  const minX = Math.min(...xs), minY = Math.min(...ys);
  const spanX = Math.max(...xs) - minX, spanY = Math.max(...ys) - minY;
  if (spanX < 0.015 || spanY < 0.015) return Infinity;
  const normalized = resample(path).map(p => ({x: (p.x-minX)/spanX, y: (p.y-minY)/spanY}));
  const ideal = resample(template);
  return Math.min(...[1, -1].map(flip => normalized.reduce((sum, p, i) => sum + Math.hypot((flip === 1 ? p.x : 1-p.x)-ideal[i].x, p.y-ideal[i].y), 0) / normalized.length));
}

const J_SHAPE = [{x:0.15,y:0},{x:0.15,y:0.35},{x:0.25,y:0.75},{x:0.45,y:1},{x:0.75,y:0.85},{x:1,y:0.55}];
const Z_SHAPE = [{x:0,y:0},{x:1,y:0},{x:0,y:1},{x:1,y:1}];

export function recognizeMotion(frames) {
  if (frames.length < 10) return null;
  const first = frames[0];
  const handSpan = Math.hypot(first[12].x-first[0].x, first[12].y-first[0].y);
  const candidates = [
    {letter:'J', tip:20, template:J_SHAPE},
    {letter:'Z', tip:8, template:Z_SHAPE},
  ].map(({letter, tip, template}) => {
    const path = frames.map(frame => ({x:frame[tip].x,y:frame[tip].y}));
    const travel = path.slice(1).reduce((sum,p,i) => sum + Math.hypot(p.x-path[i].x,p.y-path[i].y),0);
    const error = shapeError(path, template);
    const poseFrames = frames.filter((_, i) => i % 3 === 0);
    const handshape = poseFrames.reduce((sum, frame) => {
      const index = Math.hypot(frame[8].x-frame[5].x, frame[8].y-frame[5].y);
      const pinky = Math.hypot(frame[20].x-frame[17].x, frame[20].y-frame[17].y);
      return sum + (letter === 'J' ? pinky / Math.max(index, 1e-6) : index / Math.max(pinky, 1e-6));
    }, 0) / poseFrames.length;
    return {letter, error, travel: travel/Math.max(handSpan, 1e-6), handshape};
  }).filter(result => result.travel >= 0.8 && result.error < 0.22 && result.handshape > 1.15).sort((a,b) => a.error-b.error);
  return candidates[0] || null;
}
