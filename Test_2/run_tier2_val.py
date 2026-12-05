import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# File nằm tại Yolo_data_filter/Test_2/ -> trỏ về thư mục gốc Yolo_data_filter/
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
os.chdir(ROOT_DIR)

# === CẤU HÌNH RIÊNG CHO TẬP VALIDATION ===
MODEL_NAME = "gemini-3.5-flash-lite"
OUT_DIR = Path("Test_2/outputs")
TIER1_CSV = OUT_DIR / "tier1_val_results.csv"
OUT_TWO_TIER = OUT_DIR / "tier2_val_routed_tau085.jsonl"
OUT_BASELINE_VLM = OUT_DIR / "baseline_vlm_val_full.jsonl"
LOG_PATH = OUT_DIR / "run_tier2_val.log"

TAU_RUN = 0.85        # chạy tại 0.85 để bao trùm luôn các ngưỡng 0.65..0.85
ALPHA_PAD = 0.10      # hệ số đệm ngữ cảnh 10%
MAX_FULL_SIDE = 640   # chuẩn hóa cạnh dài ảnh toàn cảnh khi không có ROI
SLEEP_SEC = 1.0       # tăng lên 4.5 nếu bị giới hạn RPM
MAX_RETRIES = 8


class ChoreEvaluation(BaseModel):
    is_approved: bool = Field(
        description="True nếu công việc đã hoàn thành đạt chuẩn, False nếu chưa đạt hoặc chụp sai đối tượng/quá tối."
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Điểm tin cậy của đánh giá trong đoạn [0.0, 1.0]."
    )
    state_analysis: str = Field(
        description="Mô tả ngắn gọn 1 câu bằng tiếng Việt về trạng thái quan sát được trong ảnh."
    )
    feedback: str = Field(
        description="Câu nhận xét sư phạm thân thiện, ngắn gọn bằng tiếng Việt gửi đến trẻ em."
    )


SYSTEM_INSTRUCTION = """Bạn là một trợ lý giáo dục và giám định không gian gia đình, giúp kiểm tra ảnh minh chứng làm việc nhà của trẻ em.
Lưu ý: Ảnh đầu vào có thể là ảnh chụp toàn cảnh hoặc vùng ảnh cắt cận cảnh (ROI) tập trung quanh đối tượng mục tiêu từ mô hình phát hiện. Không từ chối chỉ vì ảnh bị cắt sát khung hình; hãy đánh giá trực tiếp trạng thái sạch/bẩn hoặc gọn/bừa của đối tượng xuất hiện trong ảnh.
- Nếu ảnh quá tối không quan sát được rõ, bị mờ nặng, hoặc đối tượng trong ảnh hoàn toàn không liên quan đến nhiệm vụ -> bắt buộc is_approved = false.
- Nếu còn dù chỉ một phần chưa hoàn thành hoặc xung đột (ví dụ vừa có bát sạch vừa còn bát bẩn) -> bắt buộc is_approved = false.
- Trường feedback luôn dùng giọng điệu khích lệ, lịch sự, chỉ rõ điểm cần sửa (nếu chưa đạt) hoặc khen ngợi cụ thể (nếu đạt)."""

TASK_RUBRICS = {
    "clean_dishes": """Nhiệm vụ: Dọn và rửa bát đĩa (clean_dishes).
Tiêu chí ĐẠT: Bát đĩa, cốc chén đã được rửa sạch sẽ, úp gọn gàng trên giá/bàn hoặc bồn rửa trống sạch không còn chén đĩa bẩn.
Tiêu chí CHƯA ĐẠT: Còn bát đĩa bẩn, thức ăn thừa, chén đĩa chất đống chưa rửa trong bồn/trên bàn, hoặc có cả bát sạch lẫn bát bẩn chưa dọn hết, hoặc ảnh không liên quan/quá tối.
Ví dụ mẫu:
- Đạt: {"is_approved": true, "confidence_score": 0.94, "state_analysis": "Bát đĩa đã rửa sạch và xếp gọn trên giá úp.", "feedback": "Giỏi quá! Bé đã rửa sạch và xếp bát đĩa rất ngay ngắn."}
- Chưa đạt: {"is_approved": false, "confidence_score": 0.91, "state_analysis": "Vẫn còn nhiều bát đĩa dính thức ăn thừa chồng trong bồn rửa.", "feedback": "Bé đã cố gắng rồi, nhưng trong bồn vẫn còn vài chiếc bát chưa rửa. Bé rửa nốt rồi chụp lại nhé!"}""",

    "take_out_trash": """Nhiệm vụ: Đổ rác (take_out_trash).
Tiêu chí ĐẠT: Thùng rác đã được dọn trống/sạch, túi rác đã buộc gọn để đem đi hoặc khu vực thùng rác gọn gàng không bị tràn rác.
Tiêu chí CHƯA ĐẠT: Thùng rác đầy tràn, rác vương vãi xung quanh, túi rác chưa được dọn đi, hoặc ảnh chụp sai đối tượng/quá tối.
Ví dụ mẫu:
- Đạt: {"is_approved": true, "confidence_score": 0.93, "state_analysis": "Thùng rác đã được dọn sạch, không còn rác tồn đọng.", "feedback": "Tuyệt vời! Thùng rác sạch sẽ rồi, cảm ơn bé đã giúp gia đình nhé."}
- Chưa đạt: {"is_approved": false, "confidence_score": 0.90, "state_analysis": "Thùng rác vẫn đầy rác chưa được đổ và có rác tràn ra miệng thùng.", "feedback": "Thùng rác vẫn còn đầy đó bé ơi, bé hãy buộc gọn túi rác và mang đi đổ giúp bố mẹ nhé!"}""",

    "tidy_room": """Nhiệm vụ: Dọn phòng (tidy_room).
Tiêu chí ĐẠT: Phòng ốc gọn gàng, sàn nhà sạch không có đồ chơi/quần áo/vật dụng vương vãi, đồ đạc đặt đúng vị trí.
Tiêu chí CHƯA ĐẠT: Phòng bừa bộn, quần áo/đồ chơi/sách vở bày bừa trên sàn hoặc giường, hoặc ảnh chụp sai không gian/quá tối.
Ví dụ mẫu:
- Đạt: {"is_approved": true, "confidence_score": 0.92, "state_analysis": "Không gian phòng ngăn nắp, sàn nhà sạch và đồ vật được xếp gọn.", "feedback": "Căn phòng trông thật gọn gàng! Bé làm việc rất chăm chỉ."}
- Chưa đạt: {"is_approved": false, "confidence_score": 0.89, "state_analysis": "Sàn nhà còn nhiều quần áo và đồ vật bày bừa chưa thu dọn.", "feedback": "Bé hãy cất nốt quần áo và đồ đạc trên sàn vào đúng chỗ để căn phòng thật gọn gàng nhé!"}""",
}


def make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("a", encoding="utf-8")

    def log(msg=""):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    return log, log_f


def resize_max_side(img, max_side=MAX_FULL_SIDE):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return img


def crop_roi_with_padding(img, box_xyxy, alpha=ALPHA_PAD):
    img_h, img_w = img.shape[:2]
    x_min, y_min, x_max, y_max = box_xyxy
    w = x_max - x_min
    h = y_max - y_min
    x1 = int(max(0, round(x_min - alpha * w)))
    y1 = int(max(0, round(y_min - alpha * h)))
    x2 = int(min(img_w, round(x_max + alpha * w)))
    y2 = int(min(img_h, round(y_max + alpha * h)))
    if x2 <= x1 or y2 <= y1:
        return resize_max_side(img)
    return img[y1:y2, x1:x2]


def encode_jpeg(img, quality=90):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Lỗi mã hóa JPEG")
    return buf.tobytes()


def load_done_ids(jsonl_path: Path):
    done = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["image_id"])
                except Exception:
                    pass
    return done


def call_gemini(client, img_bytes, task, log):
    prompt = TASK_RUBRICS[task] + "\n\nHãy quan sát ảnh và trả về kết quả JSON theo đúng lược đồ."
    img_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=[prompt, img_part],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=ChoreEvaluation,
                    temperature=0.1,
                ),
            )
            vlm_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(resp.text)
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", None) if usage else None
            out_tok = getattr(usage, "candidates_token_count", None) if usage else None
            return parsed, round(vlm_ms, 2), in_tok, out_tok
        except Exception as e:
            wait_s = min(60, 10 * attempt)
            log(f"    [Lỗi lần {attempt}/{MAX_RETRIES}]: {e} -> chờ {wait_s}s...")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(wait_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["two_tier", "baseline_vlm"], default="two_tier")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số ảnh chạy thử (0 = chạy hết)")
    parser.add_argument("--sleep", type=float, default=SLEEP_SEC, help="Thời gian nghỉ giữa 2 request (giây)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log, log_f = make_logger(LOG_PATH)

    try:
        # Ưu tiên đọc từ biến môi trường GEMINI_API_KEY, hoặc dán tạm key cục bộ vào đây (không push lên Git)
        api_key = os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6J5-YCwBqXFZy2rDRNSoQT2ohYW7c3C2NvY1wnst7OqIw")
        if api_key == "DAN_API_KEY_CUA_BAN_VAO_DAY":
            raise ValueError("Hãy thiết lập biến môi trường GEMINI_API_KEY hoặc dán API key cục bộ trước khi chạy.")

        client = genai.Client(api_key=api_key)

        with TIER1_CSV.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        if args.mode == "two_tier":
            out_path = OUT_TWO_TIER
            targets = [
                r for r in rows
                if int(r["num_target_dets"]) == 0
                or int(r["is_conflict"]) == 1
                or float(r["c_max"]) < TAU_RUN
            ]
        else:
            out_path = OUT_BASELINE_VLM
            targets = rows

        done_ids = load_done_ids(out_path)
        pending = [r for r in targets if r["image_id"] not in done_ids]
        if args.limit > 0:
            pending = pending[:args.limit]

        log(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Bắt đầu chạy Tier 2 (VAL)")
        log(f"Model: {MODEL_NAME} | mode={args.mode} | tau_run={TAU_RUN} | alpha={ALPHA_PAD} | sleep={args.sleep}s")
        log(f"Tổng mục tiêu: {len(targets)} | Đã xong: {len(done_ids)} | Sẽ chạy: {len(pending)}")

        with out_path.open("a", encoding="utf-8") as out_f:
            for idx, r in enumerate(pending, start=1):
                img = cv2.imread(r["image_path"])
                if img is None:
                    raise FileNotFoundError(f"Không đọc được ảnh: {r['image_path']}")

                used_roi = False
                if args.mode == "two_tier" and int(r["num_target_dets"]) > 0:
                    box = json.loads(r["union_box"])
                    proc_img = crop_roi_with_padding(img, box, alpha=ALPHA_PAD)
                    used_roi = True
                else:
                    proc_img = resize_max_side(img, MAX_FULL_SIDE)

                img_bytes = encode_jpeg(proc_img)
                parsed, vlm_ms, in_tok, out_tok = call_gemini(client, img_bytes, r["task"], log)

                record = {
                    "image_id": r["image_id"],
                    "task": r["task"],
                    "ground_truth": int(r["ground_truth"]),
                    "group": r["group"],
                    "mode": args.mode,
                    "used_roi": used_roi,
                    "vlm_ms": vlm_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "is_approved": bool(parsed["is_approved"]),
                    "vlm_pred": 1 if parsed["is_approved"] else 0,
                    "confidence_score": float(parsed["confidence_score"]),
                    "state_analysis": parsed["state_analysis"],
                    "feedback": parsed["feedback"],
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()

                status = "OK" if record["vlm_pred"] == record["ground_truth"] else "SAI"
                log(
                    f"[{idx:3d}/{len(pending)}] {r['image_id']} ({r['task']:<14}, {r['group']:<12}) "
                    f"| ROI={str(used_roi):<5} | gt={record['ground_truth']} pred={record['vlm_pred']} ({status}) "
                    f"| {vlm_ms:6.0f} ms"
                )
                if args.sleep > 0 and idx < len(pending):
                    time.sleep(args.sleep)

        log(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Hoàn tất! Kết quả lưu tại: {out_path}")
    finally:
        log_f.close()


if __name__ == "__main__":
    main()