"""Priority-0 ONNX & OpenCV 5.1.0 DNN deployment gate verification.

Runs export + onnx.checker in ``train_venv`` and spawns the production
``_dev/venv`` (ZERO torch/onnx!) to verify loading, 100-sample numerical parity
(< 1e-4), edge-case robustness, and CPU latency (p95 < 30 ms/frame).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import DropLocatorFPN1M, EXPECTED_PARAMS, EXPECTED_PARAMS_V20, NET_H, NET_W, count_parameters, export_onnx

FORBIDDEN_OPS = {
    "GridSample",
    "DeformConv",
    "NonZero",
    "ScatterND",
    "LayerNormalization",
    "Loop",
    "If",
}

PROD_WORKER_CODE = r'''
import json, sys, time
from pathlib import Path
import cv2
import numpy as np

root = Path(sys.argv[1])
onnx_path = sys.argv[2]
inputs_npz = sys.argv[3]
outputs_npz = sys.argv[4]
report_json = sys.argv[5]

sys.path.insert(0, str(root))
from drop3d.locator import preprocess_letterbox, decode_outputs

net = cv2.dnn.readNetFromONNX(onnx_path)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
out_names = ["seg_logits", "loc_logits", "valid_logit"]

# 1. Parity on 100 deterministic blobs
data = np.load(inputs_npz)
blobs = data["blobs"]
segs, locs, vals = [], [], []
for i in range(blobs.shape[0]):
    net.setInput(blobs[i : i + 1])
    s, l, v = net.forward(out_names)
    segs.append(s)
    locs.append(l)
    vals.append(v)
np.savez(
    outputs_npz,
    seg_logits=np.concatenate(segs, axis=0),
    loc_logits=np.concatenate(locs, axis=0),
    valid_logit=np.concatenate(vals, axis=0),
)

# 2. Edge-case robustness (no crashes, all finite)
rng = np.random.default_rng(777)
edge_frames = {
    "all_zero": np.zeros((480, 640), dtype=np.uint8),
    "all_255": np.full((480, 640), 255, dtype=np.uint8),
    "uniform_noise": rng.integers(0, 256, size=(480, 640), dtype=np.uint8),
    "extreme_dark": rng.integers(0, 10, size=(240, 320), dtype=np.uint8),
    "extreme_bright": rng.integers(245, 256, size=(240, 320), dtype=np.uint8),
    "heavy_reflection": np.vstack([
        np.full((300, 640), 230, dtype=np.uint8),
        np.full((180, 640), 25, dtype=np.uint8),
    ]),
}
edge_ok = True
for name, frame in edge_frames.items():
    blob, meta = preprocess_letterbox(frame)
    net.setInput(blob)
    s, l, v = net.forward(out_names)
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(l)) and np.all(np.isfinite(v))):
        edge_ok = False
        raise RuntimeError(f"Non-finite output on edge case {name}")
    _ = decode_outputs(s[0], l[0], v.ravel(), meta)

# 3. CPU latency sweep across thread counts (warmup 50, measure 500)
bench_frame = np.full((480, 640), 220, dtype=np.uint8)
cv2.circle(bench_frame, (320, 280), 110, 30, -1)
bench_frame[340:, :] = 70
bench_blob, bench_meta = preprocess_letterbox(bench_frame)

default_threads = cv2.getNumThreads()
thread_candidates = [1, 2, 4, 8]
if default_threads not in thread_candidates:
    thread_candidates.append(default_threads)

bench = {}
for nt in thread_candidates:
    cv2.setNumThreads(int(nt))
    local_net = cv2.dnn.readNetFromONNX(onnx_path)
    local_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    local_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    for _ in range(50):
        local_net.setInput(bench_blob)
        local_net.forward(out_names)

    fwd_ms = []
    for _ in range(500):
        t0 = time.perf_counter()
        local_net.setInput(bench_blob)
        local_net.forward(out_names)
        fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    e2e_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        b_i, m_i = preprocess_letterbox(bench_frame)
        local_net.setInput(b_i)
        s, l, v = local_net.forward(out_names)
        decode_outputs(s[0], l[0], v.ravel(), m_i)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
        }

    bench[str(nt)] = {"forward_ms": _stats(fwd_ms), "pre_fwd_dec_ms": _stats(e2e_ms)}

Path(report_json).write_text(json.dumps({
    "cv2_version": cv2.__version__,
    "default_threads": int(default_threads),
    "edge_ok": edge_ok,
    "latency": bench,
}, indent=2), encoding="utf-8")
'''


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(ROOT / "_dev" / "stage2_runs" / "random_gate.onnx"))
    parser.add_argument("--n-parity", type=int, default=100)
    parser.add_argument("--max-bytes", type=int, default=5_000_000)
    parser.add_argument("--max-diff", type=float, default=1e-4)
    parser.add_argument("--loc-channels", type=int, default=4)
    parser.add_argument("--valid-channels", type=int, default=5)
    parser.add_argument("--max-p95-ms", type=float, default=5.0)
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    loc_ch = int(args.loc_channels)
    val_ch = int(args.valid_channels)
    state = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if "loc_head.weight" in state:
            loc_ch = int(state["loc_head.weight"].shape[0])
        if "valid_head.weight" in state:
            val_ch = int(state["valid_head.weight"].shape[0])

    model = DropLocatorFPN1M(loc_channels=loc_ch, valid_channels=val_ch)
    n_params = count_parameters(model)
    expected = EXPECTED_PARAMS if (loc_ch == 4 and val_ch == 5) else (EXPECTED_PARAMS_V20 if (loc_ch == 3 and val_ch == 1) else n_params)
    assert n_params == expected, f"Expected {expected}, got {n_params}"

    if state is not None:
        model.load_state_dict(state, strict=True)
        print(f"Loaded checkpoint: {args.checkpoint} (loc={loc_ch}, valid={val_ch})", flush=True)
    else:
        torch.manual_seed(2026)
        print(f"Using random weights (Priority-0 deployment gate, loc={loc_ch}, valid={val_ch})", flush=True)

    model.cpu().float().eval()
    onnx_path = export_onnx(model, args.out)
    size_bytes = onnx_path.stat().st_size
    print(f"Exported: {onnx_path} ({size_bytes:,} bytes, params={n_params:,})", flush=True)

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    ops = sorted({node.op_type for node in m.graph.node})
    bad_ops = sorted(set(ops) & FORBIDDEN_OPS)
    print(f"ONNX ops ({len(ops)}): {ops}", flush=True)
    if bad_ops:
        raise RuntimeError(f"Forbidden ONNX ops present: {bad_ops}")
    if size_bytes >= args.max_bytes:
        raise RuntimeError(f"ONNX size {size_bytes} >= limit {args.max_bytes}")

    # Deterministic inputs for parity check
    rng = np.random.default_rng(12345)
    blobs = rng.uniform(-1.0, 1.0, size=(args.n_parity, 3, NET_H, NET_W)).astype(np.float32)
    with torch.no_grad():
        pt_s, pt_l, pt_v = model(torch.from_numpy(blobs))
    pt_s_np, pt_l_np, pt_v_np = pt_s.numpy(), pt_l.numpy(), pt_v.numpy()

    prod_py = ROOT / "_dev" / "venv" / "Scripts" / "python.exe"
    if not prod_py.is_file():
        raise RuntimeError(f"Production venv python missing: {prod_py}")

    with tempfile.TemporaryDirectory(prefix="onnx_gate_") as td:
        in_npz = Path(td) / "inputs.npz"
        out_npz = Path(td) / "outputs.npz"
        rep_json = Path(td) / "report.json"
        np.savez(in_npz, blobs=blobs)

        proc = subprocess.run(
            [str(prod_py), "-c", PROD_WORKER_CODE, str(ROOT), str(onnx_path), str(in_npz), str(out_npz), str(rep_json)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print("PROD STDERR:", proc.stderr, flush=True)
            print("PROD STDOUT:", proc.stdout, flush=True)
            raise RuntimeError(f"Production OpenCV DNN worker failed with exit {proc.returncode}")

        with np.load(out_npz) as cv_out:
            cv_s = cv_out["seg_logits"].copy()
            cv_l = cv_out["loc_logits"].copy()
            cv_v = cv_out["valid_logit"].copy()
        rep = json.loads(rep_json.read_text(encoding="utf-8"))

    diffs = {
        "seg_logits": float(np.max(np.abs(cv_s - pt_s_np))),
        "loc_logits": float(np.max(np.abs(cv_l - pt_l_np))),
        "valid_logit": float(np.max(np.abs(cv_v - pt_v_np))),
    }
    shapes = {
        "seg_logits": list(cv_s.shape),
        "loc_logits": list(cv_l.shape),
        "valid_logit": list(cv_v.shape),
    }
    expected_shapes = {
        "seg_logits": [args.n_parity, 4, 128, 160],
        "loc_logits": [args.n_parity, loc_ch, 128, 160],
        "valid_logit": [args.n_parity, val_ch, 1, 1],
    }
    print(f"Shapes: {shapes}", flush=True)
    print(f"Max abs diffs (PyTorch CPU vs OpenCV DNN): {diffs}", flush=True)
    print(f"OpenCV {rep['cv2_version']} latency (default_threads={rep['default_threads']}):", flush=True)
    best_p95 = float("inf")
    best_nt = None
    for nt, d in rep["latency"].items():
        fp95 = d["forward_ms"]["p95"]
        ep95 = d["pre_fwd_dec_ms"]["p95"]
        print(f"  threads={nt:>2s}  fwd p50={d['forward_ms']['p50']:6.2f} p95={fp95:6.2f} p99={d['forward_ms']['p99']:6.2f} ms | e2e p95={ep95:6.2f} ms", flush=True)
        if fp95 < best_p95:
            best_p95 = fp95
            best_nt = nt

    passed = (
        size_bytes < args.max_bytes
        and not bad_ops
        and shapes == expected_shapes
        and all(np.isfinite(v) and v < args.max_diff for v in diffs.values())
        and rep["edge_ok"]
        and best_p95 < args.max_p95_ms
    )
    summary = {
        "passed": passed,
        "onnx_path": str(onnx_path),
        "size_bytes": size_bytes,
        "params": n_params,
        "ops": ops,
        "shapes": shapes,
        "max_abs_diff": diffs,
        "best_threads": best_nt,
        "best_forward_p95_ms": best_p95,
        "report": rep,
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"GATE RESULT: {'PASS' if passed else 'FAIL'} (best_threads={best_nt}, fwd_p95={best_p95:.2f} ms)", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
