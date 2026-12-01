from __future__ import annotations
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from algoritma.model import LaundryShapeCNN

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "verilog" / "weights"
VECTORS = ROOT / "verilog" / "test_vectors"
DEFAULT_TEST = ROOT / "dataset" / "processed" / "laundry64_test.npz"
DEFAULT_CHECKPOINT = ROOT / "report" / "runs" / "laundry_shape_cnn" / "best_model.pt"
REPORT = ROOT / "report" / "VERILOG_PYTHON_COMPARISON.md"


def read_mem(path: Path, bits: int, count: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"ROM tidak ditemukan: {path}")
    lines = [s.strip() for s in path.read_text(encoding="ascii").splitlines() if s.strip()]
    if len(lines) != count:
        raise ValueError(f"{path.name}: diharapkan {count} baris, ditemukan {len(lines)}")
    mask, sign = (1 << bits) - 1, 1 << (bits - 1)
    values = []
    for line in lines:
        value = int(line, 16) & mask
        values.append(value - (1 << bits) if value & sign else value)
    return np.asarray(values, dtype=np.int64)


def wrap_s32(x: np.ndarray | int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def requant_relu(x: np.ndarray, mul: int) -> np.ndarray:
    q = np.right_shift(wrap_s32(x) * np.int64(mul), 24)
    return np.clip(q, 0, 127).astype(np.int16)


def requant_unsigned(x: np.ndarray, mul: int) -> np.ndarray:
    q = np.right_shift(np.asarray(x, dtype=np.int64) * np.int64(mul), 24)
    return np.clip(q, 0, 127).astype(np.int16)


def load_roms() -> dict:
    specs = {
        "conv1_w": (8, 72), "conv1_b": (32, 8),
        "conv2_w": (8, 1152), "conv2_b": (32, 16),
        "conv3_w": (8, 4608), "conv3_b": (32, 32),
        "fc1_w": (8, 2304), "fc1_b": (32, 64),
        "fc2_w": (8, 320), "fc2_b": (32, 5),
    }
    rom = {name: read_mem(WEIGHTS / f"{name}.mem", bits, count)
           for name, (bits, count) in specs.items()}
    for name in ("conv1_mul", "conv2_mul", "conv3_mul", "fc1_mul", "gap_mul", "geom_mul"):
        rom[name] = int(read_mem(WEIGHTS / f"{name}.mem", 32, 1)[0]) & 0xFFFFFFFF
    if all(np.count_nonzero(rom[name]) == 0
           for name in ("conv1_w", "conv2_w", "conv3_w", "fc1_w", "fc2_w")):
        raise RuntimeError(
            "Semua ROM bobot masih placeholder nol. Jalankan training dan "
            "python -m algoritma.export_verilog_weights terlebih dahulu."
        )
    return rom


def conv_same(x: np.ndarray, weights: np.ndarray, bias: np.ndarray,
              multiplier: int, cout: int, cin: int) -> np.ndarray:
    h, w, channels = x.shape
    if channels != cin:
        raise ValueError(f"Channel input {channels}, seharusnya {cin}")
    kernel = weights.reshape(cout, cin, 3, 3)
    padded = np.pad(x.astype(np.int64), ((1, 1), (1, 1), (0, 0)))
    acc = np.broadcast_to(bias.reshape(1, 1, cout), (h, w, cout)).copy()
    for ky in range(3):
        for kx in range(3):
            for ic in range(cin):
                patch = padded[ky:ky + h, kx:kx + w, ic]
                acc += patch[:, :, None] * kernel[:, ic, ky, kx].reshape(1, 1, cout)
    return requant_relu(wrap_s32(acc), multiplier)


def max_pool(x: np.ndarray) -> np.ndarray:
    return np.maximum.reduce((x[0::2, 0::2, :], x[0::2, 1::2, :],
                              x[1::2, 0::2, :], x[1::2, 1::2, :]))


def quantized_reference(mask: np.ndarray, geometry_q7: np.ndarray, rom: dict) -> np.ndarray:
    """Integer forward pass matching the cnn_top INT8/Q24 arithmetic."""
    if mask.shape != (64, 64):
        raise ValueError(f"Mask harus 64x64, ditemukan {mask.shape}")
    x = mask.astype(np.int16)[:, :, None]
    x = max_pool(conv_same(x, rom["conv1_w"], rom["conv1_b"], rom["conv1_mul"], 8, 1))
    x = max_pool(conv_same(x, rom["conv2_w"], rom["conv2_b"], rom["conv2_mul"], 16, 8))
    x = max_pool(conv_same(x, rom["conv3_w"], rom["conv3_b"], rom["conv3_mul"], 32, 16))

    # RTL sums 64 locations, adds 32 for rounding, then shifts right by six.
    gap_codes = (x.astype(np.int64).sum(axis=(0, 1)) + 32) >> 6
    gap = requant_unsigned(gap_codes, int(rom["gap_mul"]))
    geom = requant_unsigned(geometry_q7, int(rom["geom_mul"]))
    fc_input = np.concatenate((gap, geom)).astype(np.int64)

    fc1_w = rom["fc1_w"].reshape(64, 36)
    fc1_acc = wrap_s32(fc1_w @ fc_input + rom["fc1_b"])
    fc1 = requant_relu(fc1_acc, int(rom["fc1_mul"])).astype(np.int64)

    fc2_w = rom["fc2_w"].reshape(5, 64)
    return wrap_s32(fc2_w @ fc1 + rom["fc2_b"])


def load_dataset(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split tidak ditemukan: {path}")
    with np.load(path, allow_pickle=False) as data:
        masks, geometry = data["X_mask"].copy(), data["X_geom"].copy()
        labels = data["y"].astype(np.int64).copy()
        classes = [str(v) for v in data["class_names"].tolist()]
    if masks.ndim != 4 or masks.shape[1:] != (1, 64, 64):
        raise ValueError(f"X_mask harus (N,1,64,64), ditemukan {masks.shape}")
    if geometry.shape != (len(masks), 4) or len(labels) != len(masks) or len(classes) != 5:
        raise ValueError("Shape dataset atau jumlah kelas tidak valid")
    return masks[:, 0].astype(np.uint8), geometry.astype(np.float32), labels, classes


def choose_indices(labels: np.ndarray, count: int) -> np.ndarray:
    if count < 1 or count > len(labels):
        raise ValueError(f"--samples harus antara 1 dan {len(labels)}")
    chosen = []
    for class_id in range(5):
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates) and len(chosen) < count:
            chosen.append(int(candidates[0]))
    for i in range(len(labels)):
        if len(chosen) >= count:
            break
        if i not in chosen:
            chosen.append(i)
    return np.asarray(chosen[:count], dtype=np.int64)


def float_predictions(checkpoint_path: Path, masks: np.ndarray, geometry: np.ndarray,
                      classes: list[str]) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_classes = [str(v) for v in checkpoint.get("class_names", [])]
    if saved_classes != classes:
        raise ValueError(f"Urutan kelas checkpoint {saved_classes} berbeda dari dataset {classes}")
    model = LaundryShapeCNN(num_classes=5)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(masks[:, None].astype(np.float32)),
                       torch.from_numpy(geometry.astype(np.float32)))
    return logits.argmax(dim=1).cpu().numpy().astype(np.int64)


def write_vectors(masks: np.ndarray, geometry: np.ndarray, logits: np.ndarray,
                  class_ids: np.ndarray) -> None:
    VECTORS.mkdir(parents=True, exist_ok=True)
    with (VECTORS / "golden_pixels.mem").open("w", encoding="ascii") as f:
        for mask in masks:
            for bit in mask.reshape(-1):
                f.write(f"{int(bit) & 1:x}\n")
    with (VECTORS / "golden_geometry.mem").open("w", encoding="ascii") as f:
        for row in geometry:
            q7 = np.rint(row * 127.0).clip(0, 127).astype(np.uint8)
            packed = sum(int(q7[i]) << (8 * i) for i in range(4))
            f.write(f"{packed:08x}\n")
    with (VECTORS / "golden_logits.mem").open("w", encoding="ascii") as f:
        for row in logits:
            for value in row:
                f.write(f"{int(value) & 0xFFFFFFFF:08x}\n")
    with (VECTORS / "golden_classes.mem").open("w", encoding="ascii") as f:
        for class_id in class_ids:
            f.write(f"{int(class_id):x}\n")


def run_iverilog(samples: int) -> str:
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        raise RuntimeError("Icarus Verilog (iverilog dan vvp) tidak ditemukan di PATH.")
    with tempfile.TemporaryDirectory(prefix="cnn_golden_") as tmp:
        exe = str(Path(tmp) / "cnn_golden_sim")
        cmd = ["iverilog", "-g2012", "-s", "tb_cnn_golden",
               f"-Ptb_cnn_golden.NUM_TESTS={samples}", "-o", exe,
               "verilog/cnn_mac_unit.v", "verilog/cnn_top.v", "verilog/tb_cnn_golden.v"]
        compiled = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        if compiled.returncode:
            raise RuntimeError("Kompilasi Icarus gagal:\n" + compiled.stdout + compiled.stderr)
        simulated = subprocess.run(["vvp", exe], cwd=ROOT, text=True, capture_output=True)
        output = simulated.stdout + simulated.stderr
        if simulated.returncode or "ALL_GOLDEN_TESTS_PASSED" not in output:
            raise RuntimeError("Simulasi golden test gagal:\n" + output)
        return output


def write_report(indices, labels, float_ids, golden_logits, classes, sim_output,
                 data_path: Path, checkpoint_path: Path) -> None:
    rows = []
    for pos, source_index in enumerate(indices):
        quant_id = int(np.argmax(golden_logits[pos]))
        rows.append(
            f"| {pos} | {source_index} | {classes[int(labels[source_index])]} | "
            f"{classes[int(float_ids[pos])]} | {classes[quant_id]} | {classes[quant_id]} |"
        )
    matched = int(np.sum(float_ids == np.argmax(golden_logits, axis=1)))
    agreement = 100.0 * matched / len(indices)
    logits_text = "\n".join(
        f"- Sampel {i}: { [int(v) for v in row] }" for i, row in enumerate(golden_logits)
    )
    report = f"""# Laporan Komparasi Python dan Verilog CNN

Dokumen ini dibuat otomatis oleh algoritma/compare_verilog.py.

## Ringkasan

| Item | Hasil |
|---|---|
| Python INT8 vs Verilog | **PASS** — lima logit dan kelas cocok bit-exact |
| Dataset uji | {data_path} |
| Checkpoint FP32 | {checkpoint_path} |
| Jumlah sampel | {len(indices)} |
| Kesamaan kelas FP32 vs INT8 | {matched}/{len(indices)} ({agreement:.2f}%) |
| Selisih absolut maksimum logit Verilog vs Python INT8 | **0** |
| Simulator | Icarus Verilog (iverilog + vvp) |

Verilog dibandingkan terhadap referensi Python integer/INT8 yang membaca ROM .mem yang sama dengan cnn_top. Logit FP32 tidak dibandingkan langsung dengan logit INT32 karena skala numeriknya berbeda. Persentase FP32–INT8 menunjukkan perubahan kelas akibat kuantisasi.

## Hasil per sampel

| Sampel | Indeks dataset | Label aktual | Python FP32 | Python INT8 | Verilog |
|---:|---:|---|---|---|---|
{chr(10).join(rows)}

## Logit Python INT8 (signed INT32)

{logits_text}

Testbench juga membandingkan semua nilai pada dut.logits_mem[0..4]. Satu mismatch akan menghentikan simulasi dengan $fatal. Dengan seluruh test lulus, selisih maksimum logit Verilog–Python INT8 pada sampel di atas adalah nol.

## Output simulator

~~~text
{sim_output.strip()}
~~~

## Interpretasi dan batasan

1. PASS bit-exact berarti lima logit INT32 dan kelas ArgMax RTL sama persis dengan referensi Python INT8 untuk sampel yang diuji.
2. Kesamaan kelas FP32–INT8 dapat kurang dari 100% karena kuantisasi. Ini berbeda dari kegagalan parity RTL.
3. Komparasi dilakukan pada jumlah sampel yang tercantum, bukan otomatis seluruh dataset.
4. Hasil ini tidak membuktikan Quartus synthesis, timing closure, resource utilization, atau operasi pada board Cyclone V/DE10-Standard.
5. Akurasi terhadap label dataset adalah metrik terpisah.

## Mengulang pengujian

~~~bash
python -m algoritma.train --epochs 40 --batch-size 32
python -m algoritma.export_verilog_weights
python -m algoritma.compare_verilog --samples 5
~~~

Untuk menguji seluruh split test, isi --samples dengan jumlah baris pada dataset/processed/laundry64_test.npz. Laporan ini akan diperbarui saat skrip komparasi selesai dengan PASS.
"""
    REPORT.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bandingkan lima logit Python INT8 dan cnn_top.v menggunakan Icarus Verilog."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {args.checkpoint}")
    masks, geometry, labels, classes = load_dataset(args.data)
    indices = choose_indices(labels, args.samples)
    masks, geometry = masks[indices], geometry[indices]
    rom = load_roms()
    float_ids = float_predictions(args.checkpoint, masks, geometry, classes)
    geometry_q7 = np.rint(geometry * 127.0).clip(0, 127).astype(np.uint8)
    logits = np.stack([quantized_reference(masks[i], geometry_q7[i], rom)
                       for i in range(len(indices))])
    golden_ids = np.argmax(logits, axis=1).astype(np.uint8)

    write_vectors(masks, geometry, logits, golden_ids)
    sim_output = run_iverilog(len(indices))
    write_report(indices, labels, float_ids, logits, classes, sim_output,
                 args.data.resolve(), args.checkpoint.resolve())
    print(sim_output, end="")
    print(f"[REPORT] Laporan diperbarui: {REPORT.relative_to(ROOT)}")
    print("[COMPARE] Python INT8 vs Verilog: PASS (semua logit dan kelas bit-exact)")


if __name__ == "__main__":
    main()
