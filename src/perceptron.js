export const PRESETS = {
  and: [
    { x: 0.2, y: 0.2, label: -1 },
    { x: 0.2, y: 0.8, label: -1 },
    { x: 0.8, y: 0.2, label: -1 },
    { x: 0.8, y: 0.8, label: 1 },
  ],
  or: [
    { x: 0.2, y: 0.2, label: -1 },
    { x: 0.2, y: 0.8, label: 1 },
    { x: 0.8, y: 0.2, label: 1 },
    { x: 0.8, y: 0.8, label: 1 },
  ],
  nand: [
    { x: 0.2, y: 0.2, label: 1 },
    { x: 0.2, y: 0.8, label: 1 },
    { x: 0.8, y: 0.2, label: 1 },
    { x: 0.8, y: 0.8, label: -1 },
  ],
  xor: [
    { x: 0.2, y: 0.2, label: -1 },
    { x: 0.2, y: 0.8, label: 1 },
    { x: 0.8, y: 0.2, label: 1 },
    { x: 0.8, y: 0.8, label: -1 },
  ],
};

export function createPerceptron(learningRate = 0.1) {
  return {
    w1: 0,
    w2: 0,
    b: 0,
    learningRate,
    epoch: 0,
  };
}

export function score(model, x, y) {
  return model.w1 * x + model.w2 * y + model.b;
}

export function predict(model, x, y) {
  return score(model, x, y) >= 0 ? 1 : -1;
}

export function trainEpoch(model, points) {
  let errors = 0;
  for (const pt of points) {
    const pred = predict(model, pt.x, pt.y);
    if (pred !== pt.label) {
      const update = model.learningRate * pt.label;
      model.w1 += update * pt.x;
      model.w2 += update * pt.y;
      model.b += update;
      errors += 1;
    }
  }
  model.epoch += 1;
  return errors;
}

export function computeAccuracy(model, points) {
  if (points.length === 0) return 0;
  let correct = 0;
  for (const pt of points) {
    if (predict(model, pt.x, pt.y) === pt.label) {
      correct += 1;
    }
  }
  return correct / points.length;
}

export function decisionBoundaryLine(model) {
  const eps = 1e-9;
  if (Math.abs(model.w2) > eps) {
    return {
      x1: 0,
      y1: -model.b / model.w2,
      x2: 1,
      y2: -(model.w1 + model.b) / model.w2,
    };
  }
  if (Math.abs(model.w1) > eps) {
    const x = -model.b / model.w1;
    return { x1: x, y1: 0, x2: x, y2: 1 };
  }
  return null;
}

export function clonePreset(name) {
  const source = PRESETS[name];
  if (!source) {
    throw new Error(`Unknown preset: ${name}`);
  }
  return source.map((pt) => ({ ...pt }));
}
