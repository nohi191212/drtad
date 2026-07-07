from pathlib import Path
import os
import re
import subprocess
import sys
import time

root = Path("exps/pgo_reeval_norm_ema098")
python_bin = "/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python"
gpu_id = os.environ.get("GPU_ID", "0")

ckpts = sorted(root.glob("*/checkpoint/epoch_*.pth"), key=lambda p: (p.parents[1].name, p.name))
if not ckpts:
    raise SystemExit(f"No ckpt found under {root}")

log_root = Path("logs/pgo_reeval_norm_ema098") / time.strftime("validate_all_ckpts_%Y%m%d_%H%M%S")
log_root.mkdir(parents=True, exist_ok=True)

print(f"Found {len(ckpts)} ckpts under {root}")
print(f"Using GPU {gpu_id}")
print(f"Logs will be saved to {log_root}")
print()

rows = []
failed = False

for idx, ckpt in enumerate(ckpts, 1):
    exp_dir = ckpt.parents[1]
    config = exp_dir / "config.yaml"
    if not config.exists():
        rows.append((exp_dir.name, ckpt.name, "NO_CONFIG", "", "", "", "", "", ""))
        failed = True
        continue

    log_path = log_root / f"{exp_dir.name}_{ckpt.stem}.log"

    print("=" * 100)
    print(f"[{idx}/{len(ckpts)}] Validating {exp_dir.name} | {ckpt.name}")
    print("=" * 100, flush=True)

    env = os.environ.copy()
    env.update({
        "PYTHON_BIN": python_bin,
        "CONFIG": str(config),
        "CKPT": str(ckpt),
        "CUDA_VISIBLE_DEVICES": gpu_id,
        "NPROC_PER_NODE": "1",
    })

    proc = subprocess.Popen(
        ["bash", "run/test_pgo_single.sh"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    lines = []
    with log_path.open("w", encoding="utf-8") as f:
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            lines.append(line)

    rc = proc.wait()
    text = "".join(lines)

    avg_matches = re.findall(r"Average-mAP:\s+([0-9.]+)\s+\(%\)", text)
    tiou_matches = dict(re.findall(r"mAP at tIoU\s+([0-9.]+)\s+is\s+([0-9.]+)%", text))

    status = "OK" if rc == 0 else f"FAIL({rc})"
    if rc != 0:
        failed = True

    rows.append((
        exp_dir.name,
        ckpt.name,
        status,
        avg_matches[-1] if avg_matches else "",
        tiou_matches.get("0.30", ""),
        tiou_matches.get("0.40", ""),
        tiou_matches.get("0.50", ""),
        tiou_matches.get("0.60", ""),
        tiou_matches.get("0.70", ""),
    ))

print()
print("=" * 100)
print("SUMMARY")
print("=" * 100)

headers = ("experiment", "ckpt", "status", "Avg-mAP", "mAP@0.30", "mAP@0.40", "mAP@0.50", "mAP@0.60", "mAP@0.70")
widths = []
for i, h in enumerate(headers):
    widths.append(max(len(h), *(len(str(row[i])) for row in rows)))

fmt = "  ".join("{:<" + str(w) + "}" for w in widths)
print(fmt.format(*headers))
print(fmt.format(*("-" * w for w in widths)))
for row in rows:
    print(fmt.format(*row))

print()
print(f"Log directory: {log_root}")