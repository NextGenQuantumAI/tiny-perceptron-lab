import {
  clonePreset,
  computeAccuracy,
  createPerceptron,
  decisionBoundaryLine,
  predict,
  trainEpoch,
} from './perceptron.js';

const canvas = document.getElementById('plot');
const ctx = canvas.getContext('2d');
const lrInput = document.getElementById('lr');
const lrVal = document.getElementById('lrVal');
const epochVal = document.getElementById('epochVal');
const accVal = document.getElementById('accVal');
const w1Val = document.getElementById('w1Val');
const w2Val = document.getElementById('w2Val');
const bVal = document.getElementById('bVal');
const statusVal = document.getElementById('statusVal');
const classPosBtn = document.getElementById('classPos');
const classNegBtn = document.getElementById('classNeg');
const trainBtn = document.getElementById('trainBtn');

let model = createPerceptron(Number(lrInput.value));
let points = clonePreset('and');
let activeLabel = 1;
let timer = null;

function stopTraining() {
  if (timer !== null) {
    clearInterval(timer);
    timer = null;
    trainBtn.textContent = 'Auto Train';
  }
}

function draw() {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Shade decision regions on a lightweight grid.
  const step = 12;
  for (let px = 0; px < w; px += step) {
    for (let py = 0; py < h; py += step) {
      const x = (px + step / 2) / w;
      const y = 1 - (py + step / 2) / h;
      const cls = predict(model, x, y);
      ctx.fillStyle = cls === 1 ? 'rgba(56, 189, 248, 0.14)' : 'rgba(251, 113, 133, 0.14)';
      ctx.fillRect(px, py, step, step);
    }
  }

  // Grid lines.
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i += 1) {
    const pos = (i / 4) * w;
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, h);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, pos);
    ctx.lineTo(w, pos);
    ctx.stroke();
  }

  // Decision boundary.
  const line = decisionBoundaryLine(model);
  if (line) {
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(line.x1 * w, (1 - line.y1) * h);
    ctx.lineTo(line.x2 * w, (1 - line.y2) * h);
    ctx.stroke();
  }

  // Points.
  for (const pt of points) {
    const cx = pt.x * w;
    const cy = (1 - pt.y) * h;
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, Math.PI * 2);
    ctx.fillStyle = pt.label === 1 ? '#38bdf8' : '#fb7185';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = predict(model, pt.x, pt.y) === pt.label ? '#f8fafc' : '#facc15';
    ctx.stroke();
  }

  const acc = computeAccuracy(model, points);
  epochVal.textContent = String(model.epoch);
  accVal.textContent = `${Math.round(acc * 100)}%`;
  w1Val.textContent = model.w1.toFixed(2);
  w2Val.textContent = model.w2.toFixed(2);
  bVal.textContent = model.b.toFixed(2);
}

function stepOnce() {
  if (points.length === 0) {
    statusVal.textContent = 'Add points';
    stopTraining();
    return;
  }
  const errors = trainEpoch(model, points);
  if (errors === 0) {
    statusVal.textContent = 'Converged';
    stopTraining();
  } else {
    statusVal.textContent = `${errors} error(s)`;
  }
  draw();
}

canvas.addEventListener('click', (event) => {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width;
  const y = 1 - (event.clientY - rect.top) / rect.height;
  points.push({ x, y, label: activeLabel });
  statusVal.textContent = 'Point added';
  draw();
});

classPosBtn.addEventListener('click', () => {
  activeLabel = 1;
  classPosBtn.classList.add('active');
  classNegBtn.classList.remove('active');
});

classNegBtn.addEventListener('click', () => {
  activeLabel = -1;
  classNegBtn.classList.add('active');
  classPosBtn.classList.remove('active');
});

lrInput.addEventListener('input', () => {
  const lr = Number(lrInput.value);
  model.learningRate = lr;
  lrVal.textContent = lr.toFixed(2);
});

document.querySelectorAll('.preset').forEach((button) => {
  button.addEventListener('click', () => {
    stopTraining();
    points = clonePreset(button.dataset.preset);
    model = createPerceptron(Number(lrInput.value));
    statusVal.textContent = `Loaded ${button.dataset.preset.toUpperCase()}`;
    draw();
  });
});

document.getElementById('stepBtn').addEventListener('click', stepOnce);

trainBtn.addEventListener('click', () => {
  if (timer !== null) {
    stopTraining();
    statusVal.textContent = 'Paused';
    return;
  }
  trainBtn.textContent = 'Pause';
  statusVal.textContent = 'Training...';
  timer = setInterval(() => {
    stepOnce();
    if (model.epoch >= 200 && timer !== null) {
      stopTraining();
      statusVal.textContent = 'Stopped (200 epochs)';
    }
  }, 120);
});

document.getElementById('resetBtn').addEventListener('click', () => {
  stopTraining();
  model = createPerceptron(Number(lrInput.value));
  statusVal.textContent = 'Reset';
  draw();
});

document.getElementById('clearBtn').addEventListener('click', () => {
  stopTraining();
  points = [];
  model = createPerceptron(Number(lrInput.value));
  statusVal.textContent = 'Cleared';
  draw();
});

draw();
