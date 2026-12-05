import csv
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# === CẤU HÌNH ===
MODEL_PATH = "best.pt"  # sửa lại đường dẫn tới best.pt nếu cần
MANIFEST_PATH = Path("exp_outputs/test_manifest.csv")
OUT_CSV_PATH = Path("exp_outputs/tier1_results.csv")
LOG_PATH = Path("exp_outputs/logs/02_run_tier1_yolo.log")

CONF_DETECT = 0.25   # ngưỡng lọc hộp bao chuẩn của YOLOv8
IMG_SIZE = 640
DEFAULT_TAU = 0.85

# Ánh xạ nhiệm vụ -> (nhãn Đạt y+, nhãn Chưa đạt y-)
TASK_CLASS_MAP = {
    "clean_dishes": (10, 11),
    "take_out_trash": (12, 13),
    "tidy_room": (2, 3),
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tier1_yolo_test")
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


def compute_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = tp + tn + fp + fn
    acc = (tp + tn) / total * 100 if total else 0.0
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) * 100 if (fp + tn) else 0.0
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "FPR": fpr,
    }


def main():
    logger = setup_logger(LOG_PATH)
    run_start = time.perf_counter()

    logger.info("=== BẮT ĐẦU CHẠY TIER 1 (YOLOv8n - TẬP TEST) ===")
    logger.info(
        f"Cấu hình: model={MODEL_PATH} | manifest={MANIFEST_PATH} | "
        f"conf={CONF_DETECT} | imgsz={IMG_SIZE} | default_tau={DEFAULT_TAU}"
    )

    model = YOLO(MODEL_PATH)

    # Warm-up CPU 2 lần bằng ảnh giả để độ trễ ảnh đầu tiên không bị vọt cao
    dummy = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for _ in range(2):
        model.predict(dummy, imgsz=IMG_SIZE, conf=CONF_DETECT, device="cpu", verbose=False)

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    total_imgs = len(manifest_rows)
    results_rows = []
    latencies = []

    logger.info(f"Đang chạy YOLOv8n (CPU) trên {total_imgs} ảnh...")
    for idx, row in enumerate(manifest_rows, start=1):
        img_path = row["image_path"]
        task = row["task"]
        gt = int(row["ground_truth"])
        group = row["group"]
        pos_id, neg_id = TASK_CLASS_MAP[task]

        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Không đọc được ảnh: {img_path}")
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
        img_h, img_w = img.shape[:2]

        t0 = time.perf_counter()
        pred = model.predict(img, imgsz=IMG_SIZE, conf=CONF_DETECT, device="cpu", verbose=False)[0]
        tier1_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(tier1_ms)

        # Lọc các hộp bao thuộc C_target(T) = {pos_id, neg_id}
        target_dets = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            cls_list = pred.boxes.cls.cpu().tolist()
            conf_list = pred.boxes.conf.cpu().tolist()
            xyxy_list = pred.boxes.xyxy.cpu().tolist()
            for c_id, conf, box in zip(cls_list, conf_list, xyxy_list):
                c_int = int(c_id)
                if c_int in (pos_id, neg_id):
                    target_dets.append({
                        "cls": c_int,
                        "conf": float(conf),
                        "box": [round(v, 2) for v in box],
                    })

        detected_set = sorted({d["cls"] for d in target_dets})
        num_dets = len(target_dets)
        is_conflict = int(len(detected_set) == 2)

        if num_dets > 0:
            best_det = max(target_dets, key=lambda d: d["conf"])
            c_max = best_det["conf"]
            best_cls = best_det["cls"]
            best_box = best_det["box"]
            # Hộp bao hợp nhất (union) cho ROI nếu có nhiều vật thể / xung đột
            ux1 = min(d["box"][0] for d in target_dets)
            uy1 = min(d["box"][1] for d in target_dets)
            ux2 = max(d["box"][2] for d in target_dets)
            uy2 = max(d["box"][3] for d in target_dets)
            union_box = [round(ux1, 2), round(uy1, 2), round(ux2, 2), round(uy2, 2)]
            # Dự đoán nếu chỉ dùng Tầng 1 đơn lẻ (theo nhãn tin cậy nhất)
            tier1_only_pred = 1 if best_cls == pos_id else 0
        else:
            c_max = 0.0
            best_cls = -1
            best_box = []
            union_box = []
            tier1_only_pred = 0

        results_rows.append({
            "image_id": row["image_id"],
            "image_path": img_path,
            "task": task,
            "ground_truth": gt,
            "group": group,
            "img_w": img_w,
            "img_h": img_h,
            "tier1_ms": round(tier1_ms, 2),
            "num_target_dets": num_dets,
            "detected_classes": "|".join(map(str, detected_set)),
            "is_conflict": is_conflict,
            "c_max": round(c_max, 4),
            "best_cls": best_cls,
            "best_box": json.dumps(best_box),
            "union_box": json.dumps(union_box),
            "tier1_only_pred": tier1_only_pred,
        })

        if idx % 100 == 0 or idx == total_imgs:
            logger.info(f"  Đã xử lý {idx}/{total_imgs} ảnh...")

    # Lưu CSV kết quả Tầng 1
    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results_rows[0].keys())
    with OUT_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    logger.info(f"Đã lưu kết quả Tầng 1 tại: {OUT_CSV_PATH}")

    # === 1. BÁO CÁO BASELINE 1 (CHỈ DÙNG YOLOv8n) ===
    y_true = [r["ground_truth"] for r in results_rows]
    y_pred = [r["tier1_only_pred"] for r in results_rows]
    m = compute_metrics(y_true, y_pred)

    logger.info("")
    logger.info("================ BASELINE 1: YOLOv8n ĐƠN LẺ (CPU) ================")
    logger.info(f"TP={m['TP']}, TN={m['TN']}, FP={m['FP']}, FN={m['FN']}")
    logger.info(f"Accuracy : {m['Accuracy']:.2f}%")
    logger.info(f"Precision: {m['Precision']:.2f}%")
    logger.info(f"Recall   : {m['Recall']:.2f}%")
    logger.info(f"F1-score : {m['F1']:.2f}%")
    logger.info(f"FPR      : {m['FPR']:.2f}%")
    logger.info(f"Độ trễ TB: {sum(latencies)/len(latencies):.2f} ms/ảnh")

    logger.info("")
    logger.info("--- Tỷ lệ đoán đúng của YOLOv8n đơn lẻ theo từng nhóm ---")
    for grp in ["approved", "messy", "conflict", "wrong_object", "low_light"]:
        sub = [r for r in results_rows if r["group"] == grp]
        correct = sum(1 for r in sub if r["ground_truth"] == r["tier1_only_pred"])
        pct = (correct / len(sub) * 100) if sub else 0.0
        logger.info(f"  {grp:<14}: {correct:3d}/{len(sub):3d} ({pct:5.1f}%)")

    # === 2. KHẢO SÁT NGƯỠNG ĐỊNH TUYẾN TAU ===
    logger.info("")
    logger.info("================ KHẢO SÁT NGƯỠNG ĐỊNH TUYẾN (tau) ================")
    logger.info(
        f"{'tau':<6} | {'Tầng 1 chốt':>13} | {'Đẩy Tầng 2':>13} | "
        f"{'Acc Tầng 1':>10} | {'FPR Tầng 1':>10} | Lý do đẩy (0_det / conf / conflict)"
    )
    logger.info("-" * 98)

    for tau in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        t1_rows = []
        reasons = Counter()
        for r in results_rows:
            if r["num_target_dets"] == 0:
                reasons["no_det"] += 1
            elif r["is_conflict"] == 1:
                reasons["conflict"] += 1
            elif r["c_max"] < tau:
                reasons["low_conf"] += 1
            else:
                t1_rows.append(r)

        n_t1 = len(t1_rows)
        n_t2 = total_imgs - n_t1
        pct_t1 = (n_t1 / total_imgs * 100) if total_imgs else 0.0
        pct_t2 = (n_t2 / total_imgs * 100) if total_imgs else 0.0

        if n_t1 > 0:
            mt1 = compute_metrics(
                [r["ground_truth"] for r in t1_rows],
                [r["tier1_only_pred"] for r in t1_rows],
            )
            acc_t1 = f"{mt1['Accuracy']:6.2f}%"
            fpr_t1 = f"{mt1['FPR']:6.2f}%"
        else:
            acc_t1 = "   N/A"
            fpr_t1 = "   N/A"

        mark = "  <-- mặc định" if tau == DEFAULT_TAU else ""
        logger.info(
            f"{tau:<6.2f} | {n_t1:3d} ({pct_t1:5.1f}%) | {n_t2:3d} ({pct_t2:5.1f}%) | "
            f"{acc_t1:>10} | {fpr_t1:>10} | "
            f"{reasons['no_det']:3d} / {reasons['low_conf']:3d} / {reasons['conflict']:2d}{mark}"
        )

    total_sec = time.perf_counter() - run_start
    logger.info("")
    logger.info(f"=== HOÀN TẤT (Tổng thời gian: {total_sec:.2f}s) | Log lưu tại: {LOG_PATH} ===")


if __name__ == "__main__":
    main()