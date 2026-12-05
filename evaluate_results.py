import csv
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

TIER1_CSV = Path("exp_outputs/tier1_results.csv")
TIER2_JSONL = Path("exp_outputs/tier2_routed_tau085.jsonl")
BASE_VLM_JSONL = Path("exp_outputs/baseline_vlm_full.jsonl")
LOG_PATH = Path("exp_outputs/logs/04_evaluate_results.log")

TAUS = [0.65, 0.70, 0.75, 0.80, 0.85]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("evaluate_results_test")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_jsonl_map(path: Path):
    data = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            data[rec["image_id"]] = rec
    return data


def pick_col(fieldnames, candidates, label):
    for c in candidates:
        if c in fieldnames:
            return c
    raise KeyError(
        f"Không tìm thấy cột {label} trong {TIER1_CSV}. Các cột hiện có: {fieldnames}"
    )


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
    vlm_rate = (sum(routed_flags) / n * 100) if (routed_flags is not None and n) else 0.0
    avg_tok = (sum(tokens) / n) if (tokens is not None and n) else 0.0

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Acc": acc, "Prec": prec, "Rec": rec, "F1": f1, "FPR": fpr,
        "VLM%": vlm_rate, "ms": avg_ms, "tok": avg_tok,
    }


def main():
    logger = setup_logger(LOG_PATH)
    run_start = time.perf_counter()

    logger.info("=== BẮT ĐẦU TỔNG HỢP & ĐÁNH GIÁ KẾT QUẢ (TẬP TEST) ===")
    logger.info(
        f"Nguồn dữ liệu: tier1={TIER1_CSV} | tier2={TIER2_JSONL} | baseline_vlm={BASE_VLM_JSONL}"
    )

    with TIER1_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    pred_col = "tier1_only_pred"
    ms_col = "tier1_ms"

    t2_map = load_jsonl_map(TIER2_JSONL)
    vlm_map = load_jsonl_map(BASE_VLM_JSONL)

    logger.info(
        f"Số dòng Tier 1: {len(rows)} | Tier 2 (tau=0.85): {len(t2_map)} | Baseline VLM: {len(vlm_map)}"
    )
    logger.info("")

    gts = [int(r["ground_truth"]) for r in rows]
    b1_preds = [int(r[pred_col]) for r in rows]
    b1_ms = [float(r[ms_col]) for r in rows]
    b1 = compute_metrics(gts, b1_preds, b1_ms, routed_flags=[0] * len(rows), tokens=[0] * len(rows))

    # 1. Khảo sát độ nhạy theo ngưỡng tau
    logger.info("=== KHẢO SÁT PHƯƠNG PHÁP HAI TẦNG THEO NGƯỠNG TAU ===")
    logger.info(
        f"{'tau':<6} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | "
        f"{'FPR':>6} | {'VLM%':>6} | {'TB ms':>8} | {'TB tok':>7} | TP/TN/FP/FN"
    )
    logger.info("-" * 102)

    two_tier_085_preds = None
    two_tier_085_metrics = None

    for tau in TAUS:
        preds, lats, routed, toks = [], [], [], []
        missing = 0
        for r in rows:
            need_t2 = (
                int(r["num_target_dets"]) == 0
                or int(r["is_conflict"]) == 1
                or float(r["c_max"]) < tau
            )
            t1_latency = float(r[ms_col])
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
                preds.append(int(r[pred_col]))
                lats.append(t1_latency)
                routed.append(0)
                toks.append(0)

        if missing:
            logger.warning(f"{tau:<6.2f} | THIẾU {missing} ảnh trong {TIER2_JSONL}")
            continue

        m = compute_metrics(gts, preds, lats, routed, toks)
        mark = " <-- mặc định" if tau == 0.85 else ""
        logger.info(
            f"{tau:<6.2f} | {m['Acc']:5.2f}% | {m['Prec']:5.2f}% | {m['Rec']:5.2f}% | "
            f"{m['F1']:5.2f}% | {m['FPR']:5.2f}% | {m['VLM%']:5.1f}% | {m['ms']:8.1f} | "
            f"{m['tok']:7.1f} | {m['TP']}/{m['TN']}/{m['FP']}/{m['FN']}{mark}"
        )
        if tau == 0.85:
            two_tier_085_preds = preds
            two_tier_085_metrics = m

    # 2. Bảng đối chiếu chính (Baseline 1 vs Baseline 2 vs Two-Tier)
    logger.info("")
    logger.info(f"=== BẢNG SO SÁNH TỔNG THỂ ({len(rows)} ẢNH) ===")
    logger.info(
        f"{'Phương pháp':<26} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | "
        f"{'FPR':>6} | {'VLM%':>6} | {'TB ms':>8} | {'TB tok':>7}"
    )
    logger.info("-" * 102)
    logger.info(
        f"{'Baseline 1 (YOLOv8n)':<26} | {b1['Acc']:5.2f}% | {b1['Prec']:5.2f}% | {b1['Rec']:5.2f}% | "
        f"{b1['F1']:5.2f}% | {b1['FPR']:5.2f}% | {b1['VLM%']:5.1f}% | {b1['ms']:8.1f} | {b1['tok']:7.1f}"
    )

    if len(vlm_map) == len(rows):
        b2_preds = [int(vlm_map[r["image_id"]]["vlm_pred"]) for r in rows]
        b2_ms = [float(vlm_map[r["image_id"]]["vlm_ms"]) for r in rows]
        b2_tok = [int(vlm_map[r["image_id"]].get("input_tokens") or 0) for r in rows]
        b2 = compute_metrics(gts, b2_preds, b2_ms, routed_flags=[1] * len(rows), tokens=b2_tok)
        logger.info(
            f"{'Baseline 2 (VLM đơn lẻ)':<26} | {b2['Acc']:5.2f}% | {b2['Prec']:5.2f}% | {b2['Rec']:5.2f}% | "
            f"{b2['F1']:5.2f}% | {b2['FPR']:5.2f}% | {b2['VLM%']:5.1f}% | {b2['ms']:8.1f} | {b2['tok']:7.1f}"
        )
    else:
        logger.warning(
            f"{'Baseline 2 (VLM đơn lẻ)':<26} | Chưa đủ dữ liệu ({len(vlm_map)}/{len(rows)} ảnh)"
        )

    if two_tier_085_metrics:
        m = two_tier_085_metrics
        logger.info(
            f"{'Two-Tier (tau=0.85)':<26} | {m['Acc']:5.2f}% | {m['Prec']:5.2f}% | {m['Rec']:5.2f}% | "
            f"{m['F1']:5.2f}% | {m['FPR']:5.2f}% | {m['VLM%']:5.1f}% | {m['ms']:8.1f} | {m['tok']:7.1f}"
        )

    # 3. Phân tích theo từng nhóm ở tau=0.85
    if two_tier_085_preds:
        logger.info("")
        logger.info("=== TỶ LỆ ĐOÁN ĐÚNG THEO NHÓM (TWO-TIER tau=0.85) ===")
        grp_stats = defaultdict(lambda: [0, 0])
        for r, p in zip(rows, two_tier_085_preds):
            g = r["group"]
            grp_stats[g][1] += 1
            if p == int(r["ground_truth"]):
                grp_stats[g][0] += 1
        for g in ["approved", "messy", "conflict", "wrong_object", "low_light"]:
            ok, tot = grp_stats[g]
            pct = ok / tot * 100 if tot else 0.0
            logger.info(f"  {g:<14}: {ok:3d}/{tot:3d} ({pct:5.1f}%)")

        # 4. In vài mẫu XAI tiêu biểu cho Mục 4.5
        logger.info("")
        logger.info("=== MẪU PHẢN HỒI XAI TIÊU BIỂU (CHO MỤC 4.5) ===")
        shown = set()
        for r in rows:
            g = r["group"]
            if g in {"conflict", "messy", "low_light", "wrong_object", "approved"} and g not in shown:
                rec = t2_map.get(r["image_id"])
                if rec and int(rec["vlm_pred"]) == int(r["ground_truth"]):
                    shown.add(g)
                    logger.info(f"[{g}] {r['image_id']} ({r['task']}, ROI={rec['used_roi']}):")
                    logger.info(f"  state_analysis: {rec['state_analysis']}")
                    logger.info(f"  feedback      : {rec['feedback']}")

    total_sec = time.perf_counter() - run_start
    logger.info("")
    logger.info(f"=== HOÀN TẤT (Tổng thời gian: {total_sec:.2f}s) | Log lưu tại: {LOG_PATH} ===")


if __name__ == "__main__":
    main()