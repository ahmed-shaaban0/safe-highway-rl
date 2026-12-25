"""A small tanh network with hand-written gradients, and Adam, in NumPy."""

import numpy as np


class MLP:
    """Fully connected network with tanh hidden layers and a linear output."""

    def __init__(self, sizes, rng, out_gain=1.0, dtype=np.float32):
        self.weights, self.biases = [], []
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:],
                                              strict=True)):
            last = k == len(sizes) - 2
            gain = out_gain if last else np.sqrt(2.0)
            self.weights.append((gain * orthogonal(n_in, n_out, rng))
                                .astype(dtype))
            self.biases.append(np.zeros(n_out, dtype))

    @property
    def params(self):
        return self.weights + self.biases

    def forward(self, x):
        """Return the output and the layer inputs needed by `backward`."""
        inputs = [x]
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            inputs.append(np.tanh(inputs[-1] @ w + b))
        return inputs[-1] @ self.weights[-1] + self.biases[-1], inputs

    def __call__(self, x):
        return self.forward(x)[0]

    def backward(self, inputs, grad_out):
        """Gradients of the parameters, in the order of `params`."""
        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        delta = grad_out
        for k in range(len(self.weights) - 1, -1, -1):
            grad_w[k] = inputs[k].T @ delta
            grad_b[k] = delta.sum(0)
            if k:
                delta = (delta @ self.weights[k].T) * (1.0 - inputs[k] ** 2)
        return grad_w + grad_b


def orthogonal(n_in, n_out, rng):
    """A random matrix with orthonormal rows or columns."""
    a = rng.standard_normal((max(n_in, n_out), min(n_in, n_out)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    return q if n_in >= n_out else q.T


class Adam:
    """Adam with clipping of the global gradient norm; updates in place."""

    def __init__(self, params, lr, max_norm=0.5, betas=(0.9, 0.999), eps=1e-5):
        self.params = params
        self.lr = lr
        self.max_norm = max_norm
        self.betas = betas
        self.eps = eps
        self.mean = [np.zeros_like(p) for p in params]
        self.square = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, self.max_norm / (norm + 1e-8))
        self.t += 1
        b1, b2 = self.betas
        rate = self.lr * np.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for p, g, m, s in zip(self.params, grads, self.mean, self.square,
                              strict=True):
            g = g * scale
            m += (1.0 - b1) * (g - m)
            s += (1.0 - b2) * (g * g - s)
            p -= rate * m / (np.sqrt(s) + self.eps)
