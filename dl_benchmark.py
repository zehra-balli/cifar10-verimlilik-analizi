"""
CIFAR-10 DL benchmark: time, memory (RAM/VRAM), GPU energy, FLOPs, performance.
Models: MLP, SmallCNN, MediumCNN, DeepCNN

Run:  python dl_benchmark.py --quick     (smoke test: 1 repeat, 1 epoch, 10% data)
      python dl_benchmark.py             (full run, resumable)
Results are appended to results_v3.csv; finished configs are skipped on restart.

v3 changes (vs. v2):
  * RAM: besides the whole-process peak RSS (which is dominated by the CIFAR-10
    arrays held in memory and is ~equal for every model), the peak RSS *increase*
    over the value just before each phase is stored (*_ram_delta_mb).
  * Inference energy: the measured window is at least INF_MIN_SECONDS long
    (passes are repeated as needed), results are divided by the pass count.
  * Average GPU power, mean GPU utilisation and mean CPU utilisation are sampled
    for both phases (energy is not reduced to time alone; E = P_avg * T).
  * Theoretical memory per model (weights, grads, Adam, activations) is written
    to models.json and every row, so measured VRAM can be compared to theory.
  * Idle GPU power is measured once and stored in environment.json; energy
    above idle is reported as an extra column.
  * environment.json now lists CPU model, GPU driver, cuDNN and library versions.

v2 changes (vs. the first run that produced results.csv):
  * VRAM: the training subset and the test set are no longer resident on the GPU
    at the same time. X, y and the optimizer are freed before inference, and new
    "*_vram_model_mb" columns report the model's own cost (peak - data - baseline):
    weights + gradients + Adam states + activations. Old columns are kept.
  * FLOPs: forward-pass MACs/FLOPs per sample are counted with forward hooks on
    Conv2d/Linear (no extra dependency) and stored per row and in models.json.
  * Warm-up: every model runs a few full train steps + inference batches before the
    measured loop, so the first measured run is not inflated by CUDA/cuDNN init.
"""
import argparse, csv, os, time, threading, platform, json, glob, pickle, tarfile, subprocess, shutil
import numpy as np
import psutil
import torch, torch.nn as nn
import torchvision
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML = None


class NvSmiSampler:
    """Fallback when pynvml is not installed (e.g. Kaggle with Internet off): one
    background `nvidia-smi -lms 100` process streams power and utilisation; Meter
    averages the samples that fall inside its time window."""
    def __init__(self, period_ms=100):
        self.samples, self.ok = [], False
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return
        try:
            self.p = subprocess.Popen([exe, "--query-gpu=power.draw,utilization.gpu",
                                       "--format=csv,noheader,nounits", f"-lms={period_ms}"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return
        self.ok = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                pw, ut = (float(v) for v in line.strip().split(",")[:2])
                self.samples.append((time.perf_counter(), pw, ut))
            except ValueError:
                pass

    def window(self, t0, t1):
        return [(pw, ut) for t, pw, ut in self.samples if t0 <= t <= t1]


NVSMI = None   # started in main only if NVML is unavailable and a GPU is present

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["mlp", "small_cnn", "medium_cnn", "deep_cnn"]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, BATCH, LR = 10, 128, 1e-3
INF_BATCH = 1000
INF_PASSES = 5        # minimum passes over the test set
INF_MIN_SECONDS = 2.0  # ...and at least this long, so the NVML energy reading is stable
IDLE_SECONDS = 10.0
WARMUP_STEPS = 20

COLS = ["model", "fraction", "n_train", "seed", "epochs", "n_params",
        "macs_per_sample", "flops_per_sample",
        "train_time_s", "train_energy_j", "train_ram_mb", "train_vram_peak_mb",
        "inf_time_s", "inf_energy_j", "inf_ram_mb", "inf_vram_peak_mb",
        "vram_base_mb", "train_data_vram_mb", "test_data_vram_mb",
        "train_vram_model_mb", "inf_vram_model_mb",
        "accuracy", "precision", "recall", "f1", "energy_method",
        # v3
        "inf_passes", "train_ram_delta_mb", "inf_ram_delta_mb",
        "train_power_w", "inf_power_w", "train_gpu_util", "inf_gpu_util",
        "train_cpu_util", "inf_cpu_util", "train_energy_above_idle_j", "inf_energy_above_idle_j",
        "inf_energy_method", "theory_train_vram_mb", "theory_inf_vram_mb"]
IDLE_POWER_W = float("nan")   # set by measure_idle_power()


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def gpu_alloc_mb():
    return torch.cuda.memory_allocated() / 1e6 if DEV == "cuda" else 0.0


def tensor_mb(*ts):
    return sum(t.element_size() * t.nelement() for t in ts) / 1e6


# ---------------------------------------------------------------- measurement
class Meter:
    """Measures wall time, GPU energy (NVML), peak process RSS, peak VRAM."""
    def __enter__(self):
        self.proc = psutil.Process()
        self.peak_rss = 0
        self._stop = False
        self.method = "none"
        self.counter = False
        self.power, self.gpu_util, self.cpu_util = [], [], []
        self.rss0 = self.proc.memory_info().rss
        self.proc.cpu_percent(None)
        if NVML is not None:
            try:
                self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(NVML)  # mJ
                self.counter, self.method = True, "nvml_counter"
            except Exception:
                self.method = "nvml_power_sampling"
        if DEV == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        def poll():
            while not self._stop:
                self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
                if NVML is not None:
                    try:
                        if not self.counter:
                            self.power.append(pynvml.nvmlDeviceGetPowerUsage(NVML) / 1000.0)
                        self.gpu_util.append(pynvml.nvmlDeviceGetUtilizationRates(NVML).gpu)
                    except Exception:
                        pass
                time.sleep(0.05)
        self.th = threading.Thread(target=poll, daemon=True)
        self.th.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.time = time.perf_counter() - self.t0
        self._stop = True
        self.th.join()
        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
        self.ram_mb = self.peak_rss / 1e6
        self.ram_delta_mb = (self.peak_rss - self.rss0) / 1e6
        # process CPU % since __enter__, normalised to 0-100 over all logical cores
        self.cpu_util_pct = self.proc.cpu_percent(None) / (psutil.cpu_count() or 1)
        self.gpu_util_pct = float(np.mean(self.gpu_util)) if self.gpu_util else float("nan")
        self.vram_mb = torch.cuda.max_memory_allocated() / 1e6 if DEV == "cuda" else 0.0
        if NVML is None and NVSMI is not None and NVSMI.ok:
            time.sleep(0.15)   # let the last sample of the window arrive
            w = NVSMI.window(self.t0, self.t0 + self.time)
            self.method = "nvidia_smi_power_sampling"
            self.energy_j = float(np.mean([pw for pw, _ in w])) * self.time if w else float("nan")
            self.gpu_util_pct = float(np.mean([ut for _, ut in w])) if w else float("nan")
        elif NVML is None:
            self.energy_j = float("nan")
        elif self.counter:
            self.energy_j = (pynvml.nvmlDeviceGetTotalEnergyConsumption(NVML) - self.e0) / 1000.0
        else:
            self.energy_j = float(np.mean(self.power)) * self.time if self.power else float("nan")
        self.power_w = self.energy_j / self.time if self.time > 0 else float("nan")
        self.energy_above_idle_j = self.energy_j - IDLE_POWER_W * self.time


# --------------------------------------------------------------------- models
def conv_block(i, o):
    return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

def build(name):
    if name == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(3072, 1024), nn.ReLU(),
                             nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 10))
    if name == "small_cnn":
        return nn.Sequential(*conv_block(3, 32), nn.MaxPool2d(2),
                             *conv_block(32, 64), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10))
    if name == "medium_cnn":
        return nn.Sequential(*conv_block(3, 64), nn.MaxPool2d(2),
                             *conv_block(64, 128), nn.MaxPool2d(2),
                             *conv_block(128, 256), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))
    if name == "deep_cnn":
        # pool after every second conv
        layers, k = [], 0
        for i, o in [(3, 64), (64, 64), (64, 128), (128, 128), (128, 256), (256, 256), (256, 512), (512, 512)]:
            layers += conv_block(i, o)
            k += 1
            if k % 2 == 0:
                layers.append(nn.MaxPool2d(2))
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(512 * 2 * 2, 512), nn.ReLU(), nn.Linear(512, 10))
    raise ValueError(name)


def count_macs(model, input_shape=(1, 3, 32, 32)):
    """Forward-pass multiply-accumulates per sample, counted on Conv2d and Linear
    layers (these dominate; BN/ReLU/pool are O(activations) and ignored, as in thop).
      Conv2d: out_elements * (C_in / groups) * k_h * k_w
      Linear: in_features * out_features
    FLOPs ~= 2 * MACs. One training step costs ~3x the forward FLOPs (fwd + bwd)."""
    total = [0]
    def conv_hook(m, inp, out):
        kh, kw = m.kernel_size
        total[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * kh * kw
    def lin_hook(m, inp, out):
        total[0] += out.numel() // out.shape[0] * m.in_features
    hs = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hs.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hs.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    p = next(model.parameters())
    with torch.no_grad():
        model(torch.zeros(input_shape, device=p.device, dtype=p.dtype))
    model.train(was_training)
    for h in hs:
        h.remove()
    return int(total[0])


def activation_elems(model, input_shape=(1, 3, 32, 32)):
    """Per-sample activation sizes (float32 elements) from forward hooks on leaf modules.
    Returns (sum of all leaf outputs, largest input+output of a single layer).
    The sum approximates what autograd keeps for the backward pass in training;
    the max approximates the peak working set of a no-grad inference pass."""
    outs, pair = [0], [0]
    def hook(m, inp, out):
        o = out.numel() // out.shape[0]
        i = inp[0].numel() // inp[0].shape[0]
        outs[0] += o
        pair[0] = max(pair[0], i + o)
    hs = [m.register_forward_hook(hook) for m in model.modules() if len(list(m.children())) == 0]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    model.train(was_training)
    for h in hs:
        h.remove()
    return outs[0], pair[0]


def theory_memory_mb(n_params, act_sum, act_pair, batch=BATCH, inf_batch=INF_BATCH):
    """Theoretical model-only VRAM in MB (float32, 4 bytes):
      training : weights + grads + Adam m + Adam v = 4 * P, plus stored activations * batch
      inference: weights + the largest layer input/output pair * inference batch"""
    train = (4 * n_params + act_sum * batch) * 4 / 1e6
    inf = (n_params + act_pair * inf_batch) * 4 / 1e6
    return train, inf


def model_info():
    info = {}
    for m in MODELS:
        net = build(m)
        macs = count_macs(net)
        n_params = sum(p.numel() for p in net.parameters())
        act_sum, act_pair = activation_elems(net)
        t_train, t_inf = theory_memory_mb(n_params, act_sum, act_pair)
        info[m] = dict(n_params=n_params,
                       macs_per_sample=macs, flops_per_sample=2 * macs,
                       train_flops_per_sample=6 * macs,
                       activation_elems_per_sample=act_sum,
                       max_layer_io_elems_per_sample=act_pair,
                       theory_train_vram_mb=t_train, theory_inf_vram_mb=t_inf)
    return info


# ----------------------------------------------------------------------- data
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SEARCH_ROOTS = ["/kaggle/input", "./data", "."]


def _unpickle(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return x, list(d[b"labels"])


def _from_batches(folder):
    xs, ys = zip(*[_unpickle(os.path.join(folder, f"data_batch_{i}")) for i in range(1, 6)])
    xt, yt = _unpickle(os.path.join(folder, "test_batch"))
    return np.concatenate(xs), sum(ys, []), xt, yt


def _from_image_folders(train_dir, test_dir):
    """train/<class>/*.png and test/<class>/*.png (class names or 0-9 as folder names)."""
    from PIL import Image
    def read(d):
        subs = sorted(os.listdir(d))
        names = CLASSES if set(CLASSES) <= set(subs) else sorted(subs, key=lambda s: (len(s), s))
        xs, ys = [], []
        for label, c in enumerate(names):
            for f in sorted(os.listdir(os.path.join(d, c))):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    xs.append(np.asarray(Image.open(os.path.join(d, c, f)).convert("RGB")))
                    ys.append(label)
        return np.stack(xs), ys
    x, y = read(train_dir)
    xt, yt = read(test_dir)
    return x, y, xt, yt


def find_cifar(root=None):
    """Locate CIFAR-10 on disk without Internet. Accepted layouts (searched under
    `root` if given, else /kaggle/input, ./data, .):
      1. cifar-10-batches-py/ (data_batch_1..5 + test_batch, the official python version)
      2. cifar-10-python.tar.gz (extracted to ./data)
      3. train/ and test/ folders with 10 class sub-folders of 32x32 PNG/JPG images"""
    roots = [root] if root else SEARCH_ROOTS
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        hits = [os.path.dirname(h) for h in glob.glob(os.path.join(r, "**", "data_batch_1"), recursive=True)]
        hits = [h for h in hits if os.path.exists(os.path.join(h, "test_batch"))]
        if hits:
            return ("batches", sorted(hits, key=len)[0])
        tars = glob.glob(os.path.join(r, "**", "cifar-10-python.tar.gz"), recursive=True)
        if tars:
            return ("tar", tars[0])
        for tr in sorted(glob.glob(os.path.join(r, "**", "train"), recursive=True), key=len):
            te = os.path.join(os.path.dirname(tr), "test")
            if os.path.isdir(tr) and os.path.isdir(te) and len(os.listdir(tr)) == 10 \
                    and all(os.path.isdir(os.path.join(tr, c)) for c in os.listdir(tr)):
                return ("folders", tr, te)
    return None


def load_cifar(root=None, cache="./data/cifar10_cache.npz"):
    found = find_cifar(root)
    if found is None:
        print("CIFAR-10 not found on disk, trying torchvision download (needs Internet) ...")
        tr = torchvision.datasets.CIFAR10("./data", train=True, download=True)
        te = torchvision.datasets.CIFAR10("./data", train=False, download=True)
        xtr, ytr, xte, yte = tr.data, tr.targets, te.data, te.targets
    elif found[0] == "batches":
        print(f"CIFAR-10 (python batches) found: {found[1]}")
        xtr, ytr, xte, yte = _from_batches(found[1])
    elif found[0] == "tar":
        print(f"CIFAR-10 archive found: {found[1]} -> extracting to ./data")
        os.makedirs("./data", exist_ok=True)
        with tarfile.open(found[1]) as t:
            t.extractall("./data")
        xtr, ytr, xte, yte = _from_batches("./data/cifar-10-batches-py")
    elif os.path.exists(cache):
        print(f"CIFAR-10 image folders: using cache {cache}")
        z = np.load(cache)
        xtr, ytr, xte, yte = z["xtr"], z["ytr"], z["xte"], z["yte"]
    else:
        print(f"CIFAR-10 image folders found: {found[1]}, {found[2]} (reading PNGs, ~1-2 min)")
        xtr, ytr, xte, yte = _from_image_folders(found[1], found[2])
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    xtr, xte = np.asarray(xtr, dtype=np.uint8), np.asarray(xte, dtype=np.uint8)
    ytr, yte = np.asarray(ytr, dtype=np.int64), np.asarray(yte, dtype=np.int64)
    assert xtr.shape[1:] == (32, 32, 3) and xte.shape[1:] == (32, 32, 3), (xtr.shape, xte.shape)
    print(f"train {len(xtr)} images, test {len(xte)} images, {len(np.unique(ytr))} classes")
    if (len(xtr), len(xte)) != (50000, 10000):
        print("WARNING: expected 50,000 train / 10,000 test images (standard CIFAR-10 split)")
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
    def prep(x):
        x = (x.astype(np.float32) / 255.0 - mean) / std
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
    return (prep(xtr), torch.from_numpy(ytr), prep(xte), torch.from_numpy(yte))


# ------------------------------------------------------------------ idle power
def measure_idle_power(seconds=IDLE_SECONDS):
    """Average GPU board power while nothing runs (after warm-up the clocks are up,
    so this is a conservative idle figure). Used for the 'above idle' energy columns."""
    global IDLE_POWER_W
    if NVML is None and (NVSMI is None or not NVSMI.ok):
        return float("nan")
    sync()
    time.sleep(1.0)
    with Meter() as m:
        time.sleep(seconds)
    IDLE_POWER_W = m.energy_j / m.time
    print(f"idle GPU power: {IDLE_POWER_W:.1f} W")
    return IDLE_POWER_W


# -------------------------------------------------------------------- warm-up
def warmup(steps=WARMUP_STEPS):
    """Run every model for a few real train steps (fwd+bwd+Adam) and inference
    batches so CUDA context, cuBLAS/cuDNN kernels and the allocator are ready
    before anything is measured. Also lets the GPU leave its idle clock state."""
    t0 = time.perf_counter()
    lossf = nn.CrossEntropyLoss()
    for m in MODELS:
        net = build(m).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        x = torch.randn(BATCH, 3, 32, 32, device=DEV)
        y = torch.randint(0, 10, (BATCH,), device=DEV)
        net.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            lossf(net(x), y).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            xi = torch.randn(INF_BATCH, 3, 32, 32, device=DEV)
            for _ in range(3):
                net(xi).argmax(1)
        sync()
        del net, opt, x, y, xi
    if DEV == "cuda":
        torch.cuda.empty_cache()
    print(f"warm-up done in {time.perf_counter() - t0:.1f}s")


# ----------------------------------------------------------------- experiment
def run_one(model_name, frac, seed, data, epochs, info):
    macs = info["macs_per_sample"]
    Xtr, ytr, Xte, yte = data
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed); np.random.seed(seed)
    n = int(len(Xtr) * frac)
    idx = torch.randperm(len(Xtr), generator=g)[:n]

    if DEV == "cuda":
        torch.cuda.empty_cache()
    sync()
    a0 = gpu_alloc_mb()                       # leftover allocations (should be ~0)

    # only the training subset is on the GPU during training
    X, y = Xtr[idx].to(DEV), ytr[idx].to(DEV)
    train_data_mb = tensor_mb(X, y) if DEV == "cuda" else 0.0

    model = build(model_name).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    sync()
    vram_base = gpu_alloc_mb()                # data + weights before training

    # ---- training
    with Meter() as tr:
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad(set_to_none=True)
                lossf(model(X[b]), y[b]).backward()
                opt.step()
    # model's own training memory: weights + grads + Adam states + activations
    train_vram_model = tr.vram_mb - a0 - train_data_mb if DEV == "cuda" else 0.0

    # ---- free everything that inference does not need (item 1 of the review)
    del X, y, opt, perm, b
    model.zero_grad(set_to_none=True)
    if DEV == "cuda":
        torch.cuda.empty_cache()

    Xt = Xte.to(DEV)                          # labels stay on the CPU
    test_data_mb = tensor_mb(Xt) if DEV == "cuda" else 0.0

    # ---- inference (warm-up batch, then >= INF_PASSES passes and >= INF_MIN_SECONDS)
    model.eval()
    with torch.no_grad():
        model(Xt[:INF_BATCH])
        passes = 0
        with Meter() as inf:
            while True:
                preds = torch.cat([model(Xt[i:i + INF_BATCH]).argmax(1)
                                   for i in range(0, len(Xt), INF_BATCH)])
                passes += 1
                if passes >= INF_PASSES:
                    sync()
                    if time.perf_counter() - inf.t0 >= INF_MIN_SECONDS:
                        break
    # weights + activations of one INF_BATCH (+ the tiny prediction vector)
    inf_vram_model = inf.vram_mb - a0 - test_data_mb if DEV == "cuda" else 0.0

    p, yy = preds.cpu().numpy(), yte.numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(yy, p, average="macro", zero_division=0)
    row = dict(model=model_name, fraction=frac, n_train=n, seed=seed, epochs=epochs, n_params=n_params,
               macs_per_sample=macs, flops_per_sample=2 * macs,
               train_time_s=tr.time, train_energy_j=tr.energy_j, train_ram_mb=tr.ram_mb,
               train_vram_peak_mb=tr.vram_mb,
               inf_time_s=inf.time / passes, inf_energy_j=inf.energy_j / passes,
               inf_ram_mb=inf.ram_mb, inf_vram_peak_mb=inf.vram_mb, vram_base_mb=vram_base,
               train_data_vram_mb=train_data_mb, test_data_vram_mb=test_data_mb,
               train_vram_model_mb=train_vram_model, inf_vram_model_mb=inf_vram_model,
               accuracy=accuracy_score(yy, p), precision=prec, recall=rec, f1=f1,
               energy_method=tr.method,
               inf_passes=passes, train_ram_delta_mb=tr.ram_delta_mb, inf_ram_delta_mb=inf.ram_delta_mb,
               train_power_w=tr.power_w, inf_power_w=inf.power_w,
               train_gpu_util=tr.gpu_util_pct, inf_gpu_util=inf.gpu_util_pct,
               train_cpu_util=tr.cpu_util_pct, inf_cpu_util=inf.cpu_util_pct,
               train_energy_above_idle_j=tr.energy_above_idle_j,
               inf_energy_above_idle_j=inf.energy_above_idle_j / passes,
               inf_energy_method=inf.method,
               theory_train_vram_mb=info["theory_train_vram_mb"],
               theory_inf_vram_mb=info["theory_inf_vram_mb"])
    del model, Xt, preds
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return row


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != COLS:
            raise SystemExit(f"{path} has a different column layout (older version?). "
                             f"Use --out with a new file name.")
        return {(r["model"], float(r["fraction"]), int(r["seed"])) for r in rd}


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def save_env(path="environment.json", idle_power_w=float("nan")):
    import sklearn, pandas
    env = dict(os=platform.platform(), python=platform.python_version(),
               cpu=cpu_model(), cpu_physical_cores=psutil.cpu_count(logical=False),
               cpu_logical_cores=psutil.cpu_count(),
               ram_gb=round(psutil.virtual_memory().total / 1e9, 1),
               torch=torch.__version__, torchvision=torchvision.__version__,
               numpy=np.__version__, scikit_learn=sklearn.__version__, pandas=pandas.__version__,
               psutil=psutil.__version__, device=DEV,
               epochs=EPOCHS, batch=BATCH, lr=LR, optimizer="Adam", inf_batch=INF_BATCH,
               inf_min_passes=INF_PASSES, inf_min_seconds=INF_MIN_SECONDS,
               warmup_steps=WARMUP_STEPS, seeds=SEEDS, fractions=FRACTIONS,
               idle_gpu_power_w=idle_power_w,
               energy_scope="GPU board only (NVML or nvidia-smi); CPU/DRAM energy not measured")
    if DEV == "cuda":
        env["energy_method"] = ("nvml" if NVML is not None else
                                "nvidia_smi_power_sampling" if NVSMI is not None and NVSMI.ok else "none")
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(),
                   gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
        if NVML is not None:
            try:
                d = pynvml.nvmlSystemGetDriverVersion()
                env["nvidia_driver"] = d.decode() if isinstance(d, bytes) else d
            except Exception:
                pass
    with open(path, "w") as f:
        json.dump(env, f, indent=2)
    print(env)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results_v3.csv")
    ap.add_argument("--data", default=None,
                    help="folder that contains CIFAR-10 (default: search /kaggle/input, ./data, .)")
    a = ap.parse_args()
    fracs, seeds, epochs = ([0.1], [0], 1) if a.quick else (FRACTIONS, SEEDS, EPOCHS)
    out = "results_quick.csv" if a.quick else a.out

    if NVML is None and DEV == "cuda":
        NVSMI = NvSmiSampler()
        print("pynvml not available -> GPU power via nvidia-smi sampling" if NVSMI.ok
              else "WARNING: no pynvml and no nvidia-smi -> energy will be NaN")
    info = model_info()
    with open("models.json", "w") as f:
        json.dump(info, f, indent=2)
    for m, d in info.items():
        print(f"{m:11s} params={d['n_params']:>9,d}  MACs/sample={d['macs_per_sample']:>12,d}  "
              f"theory VRAM train/inf={d['theory_train_vram_mb']:.0f}/{d['theory_inf_vram_mb']:.0f} MB")

    data = load_cifar(a.data)
    warmup()
    save_env(idle_power_w=measure_idle_power())
    finished = done_keys(out)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        for seed in seeds:
            for frac in fracs:
                for m in MODELS:
                    if (m, frac, seed) in finished:
                        continue
                    r = run_one(m, frac, seed, data, epochs, info[m])
                    w.writerow(r); f.flush()
                    print(f"{m:11s} frac={frac:<5} seed={seed} "
                          f"train={r['train_time_s']:.1f}s {r['train_energy_j']:.0f}J "
                          f"vram_model={r['train_vram_model_mb']:.0f}/{r['inf_vram_model_mb']:.0f}MB "
                          f"ram+={r['train_ram_delta_mb']:.0f}MB inf={r['inf_time_s']*1e3:.0f}ms "
                          f"{r['inf_energy_j']:.1f}J f1={r['f1']:.3f}")
