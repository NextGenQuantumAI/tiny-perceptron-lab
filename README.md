# Tiny Perceptron Lab

A simple browser-based 2D perceptron visualizer for exploring linear classification and separability.

## Features

- Click the 2D plane to add Class A (`+1`) or Class B (`-1`) points.
- Built-in presets for `AND`, `OR`, `NAND`, and `XOR`.
- Step through epochs or auto-train with an adjustable learning rate.
- Live decision boundary, weights (`w1`, `w2`, `b`), epoch count, and accuracy.

## Run Locally

```bash
git clone https://github.com/NextGenQuantumAI/tiny-perceptron-lab.git
cd tiny-perceptron-lab
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## Run Tests

Requires Node.js 18+:

```bash
node --test tests/perceptron.test.mjs
```

## License

[MIT](LICENSE)
