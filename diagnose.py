import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

TIER1_CSV = Path("exp_outputs/tier1_results.csv")
TIER2_JSONL = Path("exp_outputs/tier2_routed_tau085.jsonl")

with TIER1_CSV.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

t2_map = {}
for line in TIER2_JSONL.read_text(encoding="utf-8").splitlines():
    if line.strip():
        rec = json.loads(line)
        t2_map[rec["image_id"]] = rec

# 1. So sánh độ chính xác Baseline 1 vs Two-Tier (0.85) theo task x group
print("=== 1. SO SÁNH ĐỘ CHÍNH XÁC THEO TASK x GROUP (YOLO vs TWO-TIER 0.85) ===")
stats = defaultdict(lambda: [0, 0, 0])  # [yolo_ok, tt_ok, total]
for r in rows:
    gt = int(r["ground_truth"])
    y_pred = int(r["tier1_only_pred"])
    rec = t2_map.get(r["image_id"])
    tt_pred = int(rec["vlm_pred"]) if rec else y_pred
    key = (r["task"], r["group"])
    stats[key][2] += 1
    if y_pred == gt:
        stats[key][0] += 1
    if tt_pred == gt:
        stats[key][1] += 1

print(f"{'Task':<16} | {'Group':<13} | {'Total':>5} | {'YOLO OK':>11} | {'TT0.85 OK':>11} | {'Delta':>6}")
print("-" * 74)
for (task, grp), (y_ok, tt_ok, tot) in sorted(stats.items()):
    print(
        f"{task:<16} | {grp:<13} | {tot:5d} | "
        f"{y_ok:3d} ({y_ok/tot*100:5.1f}%) | "
        f"{tt_ok:3d} ({tt_ok/tot*100:5.1f}%) | {tt_ok - y_ok:+5d}"
    )

# 2. Soi dải c_max trong [0.80, 0.85) gây sụt 8.5%
print("\n=== 2. PHÂN TÍCH ẢNH TRONG DẢI 0.80 <= c_max < 0.85 (KHÔNG CONFLICT) ===")
band = [
    r for r in rows
    if int(r["num_target_dets"]) > 0
    and int(r["is_conflict"]) == 0
    and 0.80 <= float(r["c_max"]) < 0.85
]
print(f"Tổng ảnh trong dải [0.80, 0.85): {len(band)}")
band_err = Counter()
band_samples = []
for r in band:
    gt = int(r["ground_truth"])
    rec = t2_map[r["image_id"]]
    vp = int(rec["vlm_pred"])
    if vp != gt:
        band_err[(r["task"], r["group"], f"gt={gt}->vlm={vp}")] += 1
        if len(band_samples) < 8:
            band_samples.append((r, rec))

for k, v in band_err.most_common():
    print(f"  {k}: {v} ảnh")

print("\n--- 8 mẫu sai tiêu biểu trong dải [0.80, 0.85) ---")
for r, rec in band_samples:
    print(
        f"  {r['image_id']} | {r['task']} | {r['group']} | gt={r['ground_truth']} "
        f"| yolo={r['tier1_only_pred']} (c={float(r['c_max']):.2f}, cls={r['best_cls']}) "
        f"| vlm={rec['vlm_pred']} (ROI={rec['used_roi']})"
    )
    print(f"    path: {Path(r['image_path']).name}")
    print(f"    analysis: {rec['state_analysis']}")

# 3. Soi các ca FP ở wrong_object
print("\n=== 3. CÁC CA VLM DUYỆT NHẦM (FP) Ở NHÓM WRONG_OBJECT ===")
wo_fps = []
for r in rows:
    if r["group"] == "wrong_object":
        rec = t2_map.get(r["image_id"])
        vp = int(rec["vlm_pred"]) if rec else int(r["tier1_only_pred"])
        if vp == 1:
            wo_fps.append((r, rec))
print(f"Tổng FP wrong_object: {len(wo_fps)}")
print("Theo task:", Counter(r["task"] for r, _ in wo_fps))
for r, rec in wo_fps[:8]:
    print(
        f"  {r['image_id']} | task={r['task']} | file={Path(r['image_path']).name} "
        f"| ROI={rec['used_roi'] if rec else 'N/A'}"
    )
    if rec:
        print(f"    analysis: {rec['state_analysis']}")

# 4. Xem nhanh thêm các ngưỡng tau thấp hơn (0.00 = chỉ đẩy no_det & conflict)
print("\n=== 4. KHẢO SÁT THÊM NGƯỠNG TAU THẤP (0.00 -> 0.65) ===")
for tau in [0.00, 0.45, 0.50, 0.55, 0.60, 0.65]:
    tp = tn = fp = fn = routed = 0
    for r in rows:
        gt = int(r["ground_truth"])
        need_t2 = (
            int(r["num_target_dets"]) == 0
            or int(r["is_conflict"]) == 1
            or float(r["c_max"]) < tau
        )
        if need_t2:
            routed += 1
            p = int(t2_map[r["image_id"]]["vlm_pred"])
        else:
            p = int(r["tier1_only_pred"])
        if gt == 1 and p == 1: tp += 1
        elif gt == 0 and p == 0: tn += 1
        elif gt == 0 and p == 1: fp += 1
        else: fn += 1
    acc = (tp + tn) / len(rows) * 100
    fpr = fp / (fp + tn) * 100
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0
    rec_ = tp / (tp + fn) * 100 if (tp + fn) else 0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0
    print(f"  tau={tau:.2f} | Acc={acc:5.2f}% | F1={f1:5.2f}% | FPR={fpr:5.2f}% | VLM={routed/len(rows)*100:5.1f}% | TP/TN/FP/FN={tp}/{tn}/{fp}/{fn}")