import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clonePreset,
  computeAccuracy,
  createPerceptron,
  decisionBoundaryLine,
  predict,
  trainEpoch,
} from '../src/perceptron.js';

function trainUntilConverged(presetName, maxEpochs = 200) {
  const model = createPerceptron(0.2);
  const points = clonePreset(presetName);
  for (let i = 0; i < maxEpochs; i += 1) {
    const errors = trainEpoch(model, points);
    if (errors === 0) {
      return { model, points, converged: true };
    }
  }
  return { model, points, converged: false };
}

test('linearly separable presets converge to 100% accuracy', () => {
  for (const name of ['and', 'or', 'nand']) {
    const { model, points, converged } = trainUntilConverged(name);
    assert.equal(converged, true, `${name} should converge`);
    assert.equal(computeAccuracy(model, points), 1);
    for (const pt of points) {
      assert.equal(predict(model, pt.x, pt.y), pt.label);
    }
  }
});

test('XOR does not converge with a single perceptron', () => {
  const { model, points, converged } = trainUntilConverged('xor', 100);
  assert.equal(converged, false);
  assert.ok(computeAccuracy(model, points) < 1);
});

test('decision boundary returns null when weights are zero', () => {
  const model = createPerceptron();
  assert.equal(decisionBoundaryLine(model), null);
});

test('decision boundary returns valid line segment after training', () => {
  const { model } = trainUntilConverged('and');
  const line = decisionBoundaryLine(model);
  assert.ok(line !== null);
  assert.ok(Number.isFinite(line.y1));
  assert.ok(Number.isFinite(line.y2));
});

test('accuracy handles empty dataset cleanly', () => {
  const model = createPerceptron();
  assert.equal(computeAccuracy(model, []), 0);
});
