import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# File nằm tại Yolo_data_filter/Test_2/ -> trỏ về thư mục gốc Yolo_data_filter/
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
os.chdir(ROOT_DIR)

OUT_DIR = Path("Test_2/outputs")
TIER1_CSV = OUT_DIR / "tier1_val_results.csv"
TIER2_JSONL = OUT_DIR / "tier2_val_routed_tau085.jsonl"
LOG_PATH = OUT_DIR / "evaluate_val.log"

TAUS = [0.65, 0.70, 0.75, 0.80, 0.85]
SELECTED_TAU = 0.65

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


def load_jsonl_map(path: Path):
    data = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            data[rec["image_id"]] = rec
    return data


def compute_metrics(gts, preds, latencies, routed_flags=None, tokens=None):
    tp = tn = fp = fn = 0
    for y, p in zip(gts, preds):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 0 and p == 1:
            fp += 1
        else:
            fn += 1

    n = len(gts)
    acc = (tp + tn) / n * 100 if n else 0.0
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) * 100 if (fp + tn) else 0.0
    avg_ms = sum(latencies) / n if n else 0.0
    vlm_rate = (sum(routed_flags) / n * 100) if routed_flags is not None else 0.0
    avg_tok = (sum(tokens) / n) if tokens is not None else 0.0

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Acc": acc, "Prec": prec, "Rec": rec, "F1": f1, "FPR": fpr,
        "VLM%": vlm_rate, "ms": avg_ms, "tok": avg_tok,
    }


def main():
    log(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Đánh giá quét ngưỡng tau trên tập VALIDATION")

    with TIER1_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t2_map = load_jsonl_map(TIER2_JSONL)
    log(f"Số ảnh Validation (Tier 1): {len(rows)} | Số ảnh đã chạy Tier 2 (tau=0.85): {len(t2_map)}\n")

    gts = [int(r["ground_truth"]) for r in rows]
    b1_preds = [int(r["tier1_only_pred"]) for r in rows]
    b1_ms = [float(r["tier1_ms"]) for r in rows]
    b1 = compute_metrics(gts, b1_preds, b1_ms, routed_flags=[0] * len(rows), tokens=[0] * len(rows))

    log("=== BASELINE 1 (YOLOv8n ĐƠN LẺ) TRÊN TẬP VALIDATION ===")
    log(
        f"Acc={b1['Acc']:.2f}% | Prec={b1['Prec']:.2f}% | Rec={b1['Rec']:.2f}% | "
        f"F1={b1['F1']:.2f}% | FPR={b1['FPR']:.2f}% | TB ms={b1['ms']:.1f} | "
        f"TP/TN/FP/FN={b1['TP']}/{b1['TN']}/{b1['FP']}/{b1['FN']}\n"
    )

    log("=== KHẢO SÁT CHỌN NGƯỠNG TAU TRÊN TẬP VALIDATION (200 ẢNH) ===")
    log(f"{'tau':<6} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FPR':>6} | {'VLM%':>6} | {'TB ms':>8} | {'TB tok':>7} | TP/TN/FP/FN")
    log("-" * 102)

    selected_preds = None

    for tau in TAUS:
        preds, lats, routed, toks = [], [], [], []
        missing = 0
        for r in rows:
            need_t2 = (
                int(r["num_target_dets"]) == 0
                or int(r["is_conflict"]) == 1
                or float(r["c_max"]) < tau
            )
            t1_latency = float(r["tier1_ms"])
            if need_t2:
                rec = t2_map.get(r["image_id"])
                if rec is None:
                    missing += 1
                    continue
                preds.append(int(rec["vlm_pred"]))
                lats.append(t1_latency + float(rec["vlm_ms"]))
                routed.append(1)
                toks.append(int(rec.get("input_tokens") or 0))
            else:
                preds.append(int(r["tier1_only_pred"]))
                lats.append(t1_latency)
                routed.append(0)
                toks.append(0)

        if missing:
            log(f"{tau:<6.2f} | THIẾU {missing} ảnh trong {TIER2_JSONL}")
            continue

        m = compute_metrics(gts, preds, lats, routed, toks)
        mark = " <-- ứng viên chọn" if tau == SELECTED_TAU else ""
        log(
            f"{tau:<6.2f} | {m['Acc']:5.2f}% | {m['Prec']:5.2f}% | {m['Rec']:5.2f}% | "
            f"{m['F1']:5.2f}% | {m['FPR']:5.2f}% | {m['VLM%']:5.1f}% | {m['ms']:8.1f} | "
            f"{m['tok']:7.1f} | {m['TP']}/{m['TN']}/{m['FP']}/{m['FN']}{mark}"
        )
        if tau == SELECTED_TAU:
            selected_preds = preds

    if selected_preds:
        log(f"\n=== TỶ LỆ ĐOÁN ĐÚNG THEO NHÓM TRÊN VAL (TWO-TIER tau={SELECTED_TAU:.2f}) ===")
        grp_stats = defaultdict(lambda: [0, 0])
        for r, p in zip(rows, selected_preds):
            g = r["group"]
            grp_stats[g][1] += 1
            if p == int(r["ground_truth"]):
                grp_stats[g][0] += 1
        for g in ["approved", "messy", "conflict", "wrong_object", "low_light"]:
            ok, tot = grp_stats[g]
            pct = ok / tot * 100 if tot else 0.0
            log(f"  {g:<14}: {ok:3d}/{tot:3d} ({pct:5.1f}%)")

    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nĐã lưu nhật ký đánh giá tại: {LOG_PATH}")


if __name__ == "__main__":
    main()