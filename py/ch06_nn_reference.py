"""Export reference arrays for the Ch. 6 tests (NumPy, and Keras when available).

Neural-network training is not bit-reproducible across frameworks (random
initialization, shuffling, and in TensorFlow nondeterministic reductions), so the
deterministic checks fix everything that is random:

* Sec. 6.1: the pseudo-inverse classifier of Code 6.1 and the notebook's
  scikit-learn LASSO, on the book's dog/cat wavelet data.
* Fixed weights and inputs for three small networks, with NumPy forward passes,
  losses, backpropagated gradients, and the parameters after a few full-batch
  steps of SGD with momentum and of Adam (Keras' update rules):
    - "cls":  4 -> 5 tanh -> 6 logistic -> 3 softmax, categorical cross-entropy
    - "reg":  3 -> 4 ReLU -> 4 radbas -> 2 linear, mean squared error
    - "cnn":  2x7x6 image -> Conv 3 filters 3x3 ReLU -> max pool 2 -> 12 -> 4 softmax
* With TensorFlow/Keras installed (pixi's `ml` environment), the same networks are
  built in Keras with float64 weights, and Keras' outputs, losses, gradients
  (GradientTape) and one optimizer step are exported too (ch06_keras_*.npy):

      pixi run -e ml python py/ch06_nn_reference.py

  Add `--train` to also train the notebook's letters CNN (CH06_SEC05_1_DeepCNN)
  in Keras for a few seeds and export the test accuracies, a statistical
  comparison only.

Parameter vectors are flattened as skeg_lab_nn::Sequential::params does: layer by
layer, weights (outputs x inputs, column-major) then biases. Images are
flattened as skeg_lab_nn::ImageShape::index: channel by channel, column-major.

Writes output/reference/ch06_*.npy.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import io

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reference" / "databook_python" / "DATA"
if not (DATA / "catData_w.mat").exists():
    DATA = ROOT / "data"  # same fallback as skeg_lab_examples::data_path
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}

# --- 6.1: one-layer linear network (Code 6.1, CH06_SEC01_1_NN) -------------------
from sklearn import linear_model  # noqa: E402

dog = io.loadmat(DATA / "dogData_w.mat")["dog_wave"].astype(float)
cat = io.loadmat(DATA / "catData_w.mat")["cat_wave"].astype(float)
train = np.concatenate((dog[:, :60], cat[:, :60]), axis=1)
test = np.concatenate((dog[:, 60:80], cat[:, 60:80]), axis=1)
label = np.repeat(np.array([1, -1]), 60)
A = label @ np.linalg.pinv(train)
arrays["ch06_pinv_A"] = A
arrays["ch06_pinv_test_scores"] = A @ test
lasso = linear_model.Lasso().fit(train.T, label)  # the notebook's call (alpha = 1)
arrays["ch06_lasso_coef"] = lasso.coef_
arrays["ch06_lasso_intercept"] = np.array([lasso.intercept_])


# --- NumPy reference network ---------------------------------------------------
def act(name, z):
    if name == "linear":
        return z
    if name == "tanh":
        return np.tanh(z)
    if name == "logistic":
        return 1 / (1 + np.exp(-z))
    if name == "relu":
        return np.maximum(z, 0)
    if name == "radbas":
        return np.exp(-z * z)
    if name == "softmax":
        e = np.exp(z - z.max(axis=0))
        return e / e.sum(axis=0)
    raise ValueError(name)


def act_back(name, z, a, g):
    if name == "linear":
        return g
    if name == "tanh":
        return g * (1 - a * a)
    if name == "logistic":
        return g * a * (1 - a)
    if name == "relu":
        return g * (z > 0)
    if name == "radbas":
        return g * -2 * z * a
    if name == "softmax":
        return a * (g - (a * g).sum(axis=0))
    raise ValueError(name)


EPS = 1e-7


def loss_value(kind, y, t):
    if kind == "mse":
        return np.mean((y - t) ** 2)
    return -np.sum(t * np.log(np.clip(y, EPS, 1 - EPS))) / y.shape[1]


def loss_grad(kind, y, t):
    if kind == "mse":
        return 2 * (y - t) / y.size
    return -t / (y.shape[1] * y)


def im2col(x, shape, k):
    """x: (C*H*W, N) in column-major-per-channel layout -> (C*k*k, N*Ho*Wo)."""
    c_, h, w = shape
    ho, wo = h - k + 1, w - k + 1
    n = x.shape[1]
    img = x.T.reshape(n, c_, w, h).transpose(0, 1, 3, 2)  # (N, C, H, W)
    cols = np.zeros((c_ * k * k, n * ho * wo))
    for s in range(n):
        for j in range(wo):
            for i in range(ho):
                patch = img[s, :, i:i + k, j:j + k]  # (C, k, k) [c, p, q]
                cols[:, s * ho * wo + i + j * ho] = patch.transpose(0, 2, 1).reshape(-1)
    return cols


class Net:
    """Layers: ("dense", W, b, act), ("conv", W, b, act, shape, k), ("pool", shape, size)."""

    def __init__(self, layers):
        self.layers = layers

    def params(self):
        out = []
        for l in self.layers:
            if l[0] in ("dense", "conv"):
                out += [l[1].flatten(order="F"), l[2]]
        return np.concatenate(out)

    def set_params(self, v):
        k = 0
        for idx, l in enumerate(self.layers):
            if l[0] in ("dense", "conv"):
                w, b = l[1], l[2]
                w2 = v[k:k + w.size].reshape(w.shape, order="F")
                k += w.size
                b2 = v[k:k + b.size]
                k += b.size
                self.layers[idx] = (l[0], w2, b2) + tuple(l[3:])

    def forward(self, x):
        self.cache = []
        a = x
        for l in self.layers:
            if l[0] == "dense":
                _, w, b, f = l
                z = w @ a + b[:, None]
                out = act(f, z)
                self.cache.append((a, z, out))
            elif l[0] == "conv":
                _, w, b, f, shape, k = l
                cols = im2col(a, shape, k)
                y = w @ cols + b[:, None]
                per = (shape[1] - k + 1) * (shape[2] - k + 1)
                n = a.shape[1]
                z = y.reshape(w.shape[0], n, per).transpose(0, 2, 1).reshape(-1, n)
                out = act(f, z)
                self.cache.append((cols, z, out))
            else:
                _, shape, s = l
                c_, h, w_ = shape
                hp, wp = h // s, w_ // s
                n = a.shape[1]
                img = a.T.reshape(n, c_, w_, h).transpose(0, 1, 3, 2)
                out_img = np.zeros((n, c_, hp, wp))
                self.argmax = getattr(self, "argmax", {})
                for s_ in range(n):
                    for c in range(c_):
                        for j in range(wp):
                            for i in range(hp):
                                win = img[s_, c, i * s:(i + 1) * s, j * s:(j + 1) * s]
                                # first maximum in column-major window order
                                flat = win.T.reshape(-1)
                                m = int(np.argmax(flat))
                                p, q = m % s, m // s
                                out_img[s_, c, i, j] = flat[m]
                                r = c * h * w_ + (i * s + p) + (j * s + q) * h
                                self.argmax[(s_, c, i, j)] = r
                out = out_img.transpose(0, 1, 3, 2).reshape(n, -1).T
                self.cache.append((shape, s, n))
            a = out
        return a

    def backward(self, g):
        grads = []
        for l, cache in zip(reversed(self.layers), reversed(self.cache)):
            if l[0] == "dense":
                _, w, b, f = l
                x, z, a = cache
                gz = act_back(f, z, a, g)
                grads = [gz @ x.T, gz.sum(axis=1)] + grads
                g = w.T @ gz
            elif l[0] == "conv":
                _, w, b, f, shape, k = l
                cols, z, a = cache
                gz = act_back(f, z, a, g)
                n = g.shape[1]
                per = (shape[1] - k + 1) * (shape[2] - k + 1)
                gy = gz.reshape(w.shape[0], per, n).transpose(0, 2, 1).reshape(w.shape[0], -1)
                grads = [gy @ cols.T, gy.sum(axis=1)] + grads
                gcols = w.T @ gy
                c_, h, w_ = shape
                ho, wo = h - k + 1, w_ - k + 1
                gx = np.zeros((c_ * h * w_, n))
                for s in range(n):
                    for j in range(wo):
                        for i in range(ho):
                            col = gcols[:, s * per + i + j * ho].reshape(c_, k, k)  # [c, q, p]
                            for c in range(c_):
                                for q in range(k):
                                    for p in range(k):
                                        gx[c * h * w_ + (i + p) + (j + q) * h, s] += col[c, q, p]
                g = gx
            else:
                shape, s, n = cache
                c_, h, w_ = shape
                hp, wp = h // s, w_ // s
                gx = np.zeros((c_ * h * w_, n))
                for s_ in range(n):
                    for c in range(c_):
                        for j in range(wp):
                            for i in range(hp):
                                o = c * hp * wp + i + j * hp
                                gx[self.argmax[(s_, c, i, j)], s_] += g[o, s_]
                g = gx
        return np.concatenate([gg.flatten(order="F") if gg.ndim == 2 else gg for gg in grads])

    def loss_and_grad(self, x, t, kind):
        y = self.forward(x)
        return loss_value(kind, y, t), self.backward(loss_grad(kind, y, t)), y


def sgd_steps(net, x, t, kind, lr, mu, steps):
    v = np.zeros_like(net.params())
    for _ in range(steps):
        _, g, _ = net.loss_and_grad(x, t, kind)
        v = mu * v - lr * g
        net.set_params(net.params() + v)
    return net.params()


def adam_steps(net, x, t, kind, lr, steps, b1=0.9, b2=0.999, eps=1e-7):
    m = np.zeros_like(net.params())
    v = np.zeros_like(m)
    for k in range(1, steps + 1):
        _, g, _ = net.loss_and_grad(x, t, kind)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        lr_t = lr * np.sqrt(1 - b2 ** k) / (1 - b1 ** k)
        net.set_params(net.params() - lr_t * m / (np.sqrt(v) + eps))
    return net.params()


rng = np.random.default_rng(6)


def dense(n_in, n_out, f):
    return ("dense", rng.normal(size=(n_out, n_in)) * 0.8, rng.normal(size=n_out) * 0.3, f)


specs = {}
# Classification network.
x = rng.normal(size=(4, 7))
t = np.eye(3)[:, [0, 1, 2, 2, 1, 0, 1]]
specs["cls"] = ([dense(4, 5, "tanh"), dense(5, 6, "logistic"), dense(6, 3, "softmax")], x, t, "ce")
# Regression network.
x = rng.normal(size=(3, 6))
t = rng.normal(size=(2, 6))
specs["reg"] = ([dense(3, 4, "relu"), dense(4, 4, "radbas"), dense(4, 2, "linear")], x, t, "mse")
# Convolutional network.
shape = (2, 7, 6)
x = rng.normal(size=(2 * 7 * 6, 3))
t = np.eye(4)[:, [1, 3, 0]]
conv = ("conv", rng.normal(size=(3, 2 * 3 * 3)) * 0.4, rng.normal(size=3) * 0.2, "relu", shape, 3)
specs["cnn"] = ([conv, ("pool", (3, 5, 4), 2), dense(12, 4, "softmax")], x, t, "ce")

for name, (layers, x, t, kind) in specs.items():
    net = Net(list(layers))
    loss, grad, y = net.loss_and_grad(x, t, kind)
    arrays[f"ch06_{name}_x"] = x
    arrays[f"ch06_{name}_t"] = t
    arrays[f"ch06_{name}_params"] = net.params()
    arrays[f"ch06_{name}_y"] = y
    arrays[f"ch06_{name}_loss"] = np.array([loss])
    arrays[f"ch06_{name}_grad"] = grad
    p0 = net.params()
    arrays[f"ch06_{name}_sgdm3"] = sgd_steps(net, x, t, kind, 0.1, 0.9, 3)
    net.set_params(p0)
    arrays[f"ch06_{name}_adam3"] = adam_steps(net, x, t, kind, 0.01, 3)
    net.set_params(p0)
    specs[name] = (net, x, t, kind)

# --- Keras with the same fixed weights (optional) -------------------------------
try:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    import tensorflow as tf
except ImportError:
    keras = None
    print("Keras not available: skipping ch06_keras_* (run with `pixi run -e ml`).")

if keras is not None:
    keras.config.set_floatx("float64")
    acts = {"logistic": "sigmoid", "radbas": lambda z: tf.exp(-z * z)}

    def keras_model(net):
        """A Keras model with the same weights; returns (model, to_keras_x, grad_to_ours)."""
        layers, weights, conv_layout = [], [], None
        for l in net.layers:
            if l[0] == "dense":
                _, w, b, f = l
                if conv_layout is not None:
                    # Keras flattens (H, W, C); ours is (C, H col-major W).
                    c_, hp, wp = conv_layout
                    perm = [c * hp * wp + i + j * hp for i in range(hp) for j in range(wp) for c in range(c_)]
                    layers.append(keras.layers.Flatten())
                    w = w[:, perm]
                    conv_layout = None
                layers.append(keras.layers.Dense(w.shape[0], activation=acts.get(f, f)))
                weights += [w.T, b]
            elif l[0] == "conv":
                _, w, b, f, shape, k = l
                c_ = shape[0]
                kern = w.reshape(w.shape[0], c_, k, k).transpose(3, 2, 1, 0)  # [f,c,q,p]->[p,q,c,f]
                layers.append(keras.layers.Conv2D(w.shape[0], k, activation=acts.get(f, f)))
                weights += [kern, b]
            else:
                _, shape, s = l
                layers.append(keras.layers.MaxPool2D(s, strides=s))
                conv_layout = (shape[0], shape[1] // s, shape[2] // s)
        first = net.layers[0]
        if first[0] == "conv":
            c_, h, w_ = first[4]
            inp = keras.Input((h, w_, c_))

            def to_x(x):
                return x.T.reshape(-1, c_, w_, h).transpose(0, 3, 2, 1)  # (N, H, W, C)
        else:
            inp = keras.Input((first[1].shape[1],))

            def to_x(x):
                return x.T
        model = keras.Sequential([inp] + layers)
        model.set_weights(weights)
        return model, to_x

    def ours_from_keras(net, kws):
        """Keras weight list -> our flat parameter vector."""
        out, i, conv_layout = [], 0, None
        for l in net.layers:
            if l[0] == "dense":
                w = kws[i].T
                if conv_layout is not None:
                    c_, hp, wp = conv_layout
                    perm = [c * hp * wp + ii + j * hp for ii in range(hp) for j in range(wp) for c in range(c_)]
                    w2 = np.zeros_like(w)
                    w2[:, perm] = w
                    w = w2
                    conv_layout = None
                out += [w.flatten(order="F"), kws[i + 1]]
                i += 2
            elif l[0] == "conv":
                kern = kws[i]  # [p, q, c, f]
                w = kern.transpose(3, 2, 1, 0).reshape(kern.shape[3], -1)
                out += [w.flatten(order="F"), kws[i + 1]]
                i += 2
            else:
                _, shape, s = l
                conv_layout = (shape[0], shape[1] // s, shape[2] // s)
        return np.concatenate(out)

    for name, (net, x, t, kind) in specs.items():
        model, to_x = keras_model(net)
        loss_fn = keras.losses.CategoricalCrossentropy() if kind == "ce" else keras.losses.MeanSquaredError()
        xk, tk = tf.constant(to_x(x)), tf.constant(t.T)
        with tf.GradientTape() as tape:
            yk = model(xk)
            lk = loss_fn(tk, yk)
        grads = tape.gradient(lk, model.trainable_variables)
        arrays[f"ch06_keras_{name}_y"] = yk.numpy().T
        arrays[f"ch06_keras_{name}_loss"] = np.array([float(lk)])
        arrays[f"ch06_keras_{name}_grad"] = ours_from_keras(net, [g.numpy() for g in grads])
        for opt_name, opt in [
            ("sgdm1", keras.optimizers.SGD(learning_rate=0.1, momentum=0.9)),
            ("adam1", keras.optimizers.Adam(learning_rate=0.01)),
        ]:
            model, _ = keras_model(net)
            with tf.GradientTape() as tape:
                lk = loss_fn(tk, model(xk))
            grads = tape.gradient(lk, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            arrays[f"ch06_keras_{name}_{opt_name}"] = ours_from_keras(net, model.get_weights())

    if "--train" in sys.argv:
        # Notebook CH06_SEC05_1_DeepCNN: Conv(16, 5) ReLU, MaxPool 2, Dense(3) softmax,
        # SGD(momentum=0.9) at Keras' default learning rate 0.01, batch 32, 30 epochs.
        tr = io.loadmat(DATA / "lettersTrainSet.mat")
        te = io.loadmat(DATA / "lettersTestSet.mat")
        xtr = np.transpose(tr["XTrain"], (3, 0, 1, 2))
        xte = np.transpose(te["XTest"], (3, 0, 1, 2))
        ytr = np.array([ord(c[0][0]) - 65 for c in tr["TTrain_cell"][:, 0]])
        yte = np.array([ord(c[0][0]) - 65 for c in te["TTest_cell"][:, 0]])
        accs = []
        for seed in range(3):
            keras.utils.set_random_seed(seed)
            model = keras.Sequential([
                keras.Input((28, 28, 1)),
                keras.layers.Conv2D(16, 5, activation="relu"),
                keras.layers.MaxPool2D(2, strides=2),
                keras.layers.Flatten(),
                keras.layers.Dense(3, activation="softmax"),
            ])
            model.compile(optimizer=keras.optimizers.SGD(momentum=0.9), loss="categorical_crossentropy")
            model.fit(xtr, np.eye(3)[ytr], epochs=30, batch_size=32, verbose=0)
            acc = np.mean(np.argmax(model.predict(xte, verbose=0), axis=1) == yte)
            print(f"Keras letters CNN, seed {seed}: test accuracy {acc:.4f}")
            accs.append(acc)
        arrays["ch06_keras_cnn_accuracy"] = np.array(accs)

for name, a in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(a, dtype=float))
print(f"Wrote {len(arrays)} arrays to {OUT}")
