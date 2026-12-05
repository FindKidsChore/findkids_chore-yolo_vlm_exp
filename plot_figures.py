import ast
import csv
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Cấu hình font chuẩn bài báo khoa học trên Windows
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False

TIER1_CSV = Path("exp_outputs/tier1_results.csv")
TIER2_JSONL = Path("exp_outputs/tier2_routed_tau085.jsonl")
OUT_DIR = Path("exp_outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    with TIER1_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t2_map = {}
    for line in TIER2_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            t2_map[rec["image_id"]] = rec
    return rows, t2_map


def parse_box(box_str):
    if not box_str or box_str.strip() in ("", "None", "[]"):
        return None
    try:
        box = ast.literal_eval(box_str)
        if isinstance(box, (list, tuple)) and len(box) == 4:
            return [float(v) for v in box]
    except Exception:
        pass
    return None


def plot_fig3_tau_sensitivity(rows, t2_map):
    taus = [0.65, 0.70, 0.75, 0.80, 0.85]
    accs, fprs, vlm_rates = [], [], []

    for tau in taus:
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

            if gt == 1 and p == 1:
                tp += 1
            elif gt == 0 and p == 0:
                tn += 1
            elif gt == 0 and p == 1:
                fp += 1
            else:
                fn += 1

        accs.append((tp + tn) / len(rows) * 100)
        fprs.append(fp / (fp + tn) * 100)
        vlm_rates.append(routed / len(rows) * 100)

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    x = np.arange(len(taus))

    l1 = ax1.plot(x, accs, marker="o", linewidth=2.2, color="#1f77b4", label="Accuracy / F1-score (%)")
    l2 = ax1.plot(x, fprs, marker="s", linewidth=2.2, linestyle="--", color="#d62728", label="Tỷ lệ phê duyệt sai - FPR (%)")
    ax1.set_xlabel("Ngưỡng tin cậy bộ định tuyến ($\\tau$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Accuracy & FPR (%)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t:.2f}".replace(".", ",") for t in taus], fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle=":", alpha=0.6)

    for i, (a, f_) in enumerate(zip(accs, fprs)):
        ax1.annotate(f"{a:.2f}%".replace(".", ","), (x[i], a), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1f77b4")
        ax1.annotate(f"{f_:.2f}%".replace(".", ","), (x[i], f_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#d62728")

    ax2 = ax1.twinx()
    l3 = ax2.plot(x, vlm_rates, marker="^", linewidth=2.2, linestyle="-.", color="#2ca02c", label="Tỷ lệ chuyển tầng VLM (%)")
    ax2.set_ylabel("Tỷ lệ chuyển tầng VLM (%)", fontsize=11, fontweight="bold", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_ylim(0, 100)

    for i, v in enumerate(vlm_rates):
        ax2.annotate(f"{v:.1f}%".replace(".", ","), (x[i], v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#2ca02c")

    # Đánh dấu điểm tối ưu tau = 0.65
    ax1.axvline(0, color="gray", linestyle=":", linewidth=1.2)
    ax1.text(0.06, 52, "Ngưỡng tối ưu\n($\\tau = 0,65$)", fontsize=9, color="#333333",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff9c4", edgecolor="#fbc02d"))

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=9, frameon=True)
    plt.title("Ảnh hưởng của ngưỡng định tuyến $\\tau$ đến độ chính xác, FPR và tỷ lệ gọi VLM", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    out_path = OUT_DIR / "fig3_tau_sensitivity.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Đã xuất: {out_path}")


def plot_fig4_group_comparison(rows, t2_map, tau=0.65):
    groups = ["approved", "messy", "conflict", "wrong_object", "low_light"]
    group_labels = [
        "Đạt chuẩn\n(n=300)",
        "Bừa bộn\n(n=181)",
        "Xung đột nhãn\n(n=19)",
        "Sai đối tượng\n(n=70)",
        "Thiếu sáng\n(n=30)",
    ]

    yolo_ok = defaultdict(int)
    tt_ok = defaultdict(int)
    totals = defaultdict(int)

    for r in rows:
        g = r["group"]
        gt = int(r["ground_truth"])
        y_pred = int(r["tier1_only_pred"])
        need_t2 = (
            int(r["num_target_dets"]) == 0
            or int(r["is_conflict"]) == 1
            or float(r["c_max"]) < tau
        )
        tt_pred = int(t2_map[r["image_id"]]["vlm_pred"]) if need_t2 else y_pred

        totals[g] += 1
        if y_pred == gt:
            yolo_ok[g] += 1
        if tt_pred == gt:
            tt_ok[g] += 1

    y_vals = [yolo_ok[g] / totals[g] * 100 for g in groups]
    tt_vals = [tt_ok[g] / totals[g] * 100 for g in groups]

    x = np.arange(len(groups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    b1 = ax.bar(x - width / 2, y_vals, width, label="Baseline 1 (YOLOv8n đơn lẻ)", color="#90a4ae", edgecolor="#455a64")
    b2 = ax.bar(x + width / 2, tt_vals, width, label="Phương pháp hai tầng ($\\tau = 0,65$)", color="#1976d2", edgecolor="#0d47a1")

    ax.set_ylabel("Tỷ lệ phân loại đúng (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%".replace(".", ","),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.title("So sánh tỷ lệ phân loại đúng theo 5 nhóm thử thách trên tập kiểm thử (600 ảnh)", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    out_path = OUT_DIR / "fig4_group_comparison.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Đã xuất: {out_path}")


def plot_fig5_xai_examples(rows, t2_map):
    # Ưu tiên 3 mẫu tiêu biểu đã kiểm chứng (bừa bộn, sai đối tượng, thiếu sáng)
    target_ids = ["IMG_0004", "IMG_0008", "IMG_0003"]
    titles = [
        "(a) Chưa đạt - Bừa bộn (Dọn bát đĩa, ROI)",
        "(b) Sai đối tượng (Đổ rác, Toàn cảnh)",
        "(c) Thiếu sáng (Đổ rác, Toàn cảnh)",
    ]

    row_map = {r["image_id"]: r for r in rows}
    selected = [(row_map[i], t2_map[i], t) for i, t in zip(target_ids, titles) if i in row_map and i in t2_map]

    fig, axes = plt.subplots(1, len(selected), figsize=(14.2, 6.2), dpi=300)
    if len(selected) == 1:
        axes = [axes]

    for ax, (r, rec, title) in zip(axes, selected):
        img = Image.open(r["image_path"]).convert("RGB")
        w_img, h_img = img.size
        ax.imshow(img)
        ax.set_title(title, fontsize=14.5, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

        # Vẽ hộp bao YOLOv8n (đỏ) và vùng ROI đệm 10% (xanh lá nét đứt) nếu có
        box = parse_box(r.get("union_box")) or parse_box(r.get("best_box"))
        if box and rec.get("used_roi"):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            rect = patches.Rectangle((x1, y1), bw, bh, linewidth=1.8, edgecolor="#e53935", facecolor="none")
            ax.add_patch(rect)

            rx1, ry1 = max(0, x1 - 0.1 * bw), max(0, y1 - 0.1 * bh)
            rx2, ry2 = min(w_img, x2 + 0.1 * bw), min(h_img, y2 + 0.1 * bh)
            roi_rect = patches.Rectangle(
                (rx1, ry1), rx2 - rx1, ry2 - ry1,
                linewidth=1.6, linestyle="--", edgecolor="#43a047", facecolor="none"
            )
            ax.add_patch(roi_rect)

        status = "ĐẠT (APPROVED)" if rec["is_approved"] else "CHƯA ĐẠT (REJECTED)"
        conf = f"{float(rec['confidence_score']):.2f}".replace(".", ",")
        fb = textwrap.fill(f"Phản hồi XAI: \"{rec['feedback']}\"", width=40)
        caption = f"Kết luận: {status} | C = {conf}\n{fb}"

        ax.set_xlabel(caption, fontsize=14.5, labelpad=8, ha="center")

    plt.suptitle("Minh họa trực quan kết quả định vị ROI và phản hồi giải thích (XAI) của tầng 2", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path = OUT_DIR / "fig5_xai_examples.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Đã xuất: {out_path}")


if __name__ == "__main__":
    rows, t2_map = load_data()
    # plot_fig3_tau_sensitivity(rows, t2_map)
    # plot_fig4_group_comparison(rows, t2_map, tau=0.65)
    plot_fig5_xai_examples(rows, t2_map)