"""
main_movrp_dtw_deepseek.py
===========================
Entry point để chạy MPaGE với DeepSeek API trên bài toán MO-CVRP-DTW.

Bài toán: Multi-Objective Capacitated VRP với Dynamic Time Windows
Dataset : vrpr/datasets/100/ (56 benchmark instances, 100 khách/file)
LLM     : DeepSeek (deepseek-chat / deepseek-reasoner)

Cách dùng:
  1. Tạo file secret.txt chứa DeepSeek API key (cho LLM chính)
  2. Tạo file secret_cluster.txt chứa DeepSeek API key (cho LLM cluster)
     (có thể dùng cùng một key cho cả hai)
  3. source .venv/bin/activate
  4. python main_movrp_dtw_deepseek.py

Hoặc truyền key qua biến môi trường:
  DEEPSEEK_API_KEY=sk-xxx python main_movrp_dtw_deepseek.py

Cấu hình nhanh (tuỳ chỉnh ngay ở block CONFIG bên dưới):
  DATA_DIR           : Đường dẫn đến folder chứa CSV files
  MAX_INSTANCES      : Số lượng file CSV dùng để đánh giá (None = tất cả 56)
  FILE_FILTER        : Lọc theo tiền tố file (None='tất cả', 'h100r'='random', 'h100c'='clustered')
  N_SEMO_ITER        : Số vòng lặp SEMO mỗi instance (↑ chất lượng, ↓ tốc độ)
  MAX_SAMPLE_NUMS    : Tổng số heuristic LLM sẽ generate
  MAX_GENERATIONS    : Số generation MPaGE
  POP_SIZE           : Số heuristic giữ lại trong population
"""

import os
import sys
import numpy as np

# ── Thêm thư mục gốc vào path ────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from llm4ad.tools.llm.llm_api_deepseek import DeepSeekLLM, DeepSeekClusterLLM
from llm4ad.method.LLMPFG import MPaGE, EoHProfiler
from llm4ad.task.optimization.movrp_dtw import BIMOVRPDTWEvaluation


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — Điều chỉnh các tham số tại đây
# ══════════════════════════════════════════════════════════════════════════════

# Đường dẫn dataset (có thể dùng relative hoặc absolute)
DATA_DIR = os.path.join(ROOT, "datasets", "vrp", "100")

# Số file CSV dùng để train/evaluate mỗi heuristic
# - None  = tất cả 56 files (chậm nhưng kết quả tổng quát nhất)
# - 8     = 8 files ngẫu nhiên (nhanh, dùng để debug)
# - 4     = cực nhanh, chỉ dùng để test pipeline
MAX_INSTANCES = 8

# Lọc loại instance:
# - None     = tất cả (C, R, RC mixed)
# - 'h100r'  = chỉ random instances (R101-R211)
# - 'h100c'  = chỉ clustered instances (C101-C208)
# - 'h100rc' = chỉ mixed instances (RC101-RC208)
FILE_FILTER = None

# Số vòng lặp SEMO mỗi instance
# - 200  : nhanh (~30s/heuristic với 8 instances)
# - 500  : cân bằng (~1-2 phút/heuristic với 8 instances)
# - 1000 : chất lượng cao (~3-5 phút/heuristic với 8 instances)
N_SEMO_ITER = 200

# Chạy song song bao nhiêu instance cùng lúc
# Điều chỉnh theo số CPU cores (thường = số cores / 2 để tránh throttle)
MAX_PARALLEL = 4

# Timeout tổng cộng cho 1 heuristic evaluation (giây)
TIMEOUT_SECONDS = 300

# MPaGE evolution parameters
MAX_SAMPLE_NUMS = 50    # Tổng số heuristic LLM sẽ tạo ra
MAX_GENERATIONS = 10    # Số generation
POP_SIZE = 5            # Population size (số heuristic tốt nhất giữ lại)

# Log output directory
LOG_DIR = "logs_movrp_dtw"


# ══════════════════════════════════════════════════════════════════════════════
# Đọc API key
# ══════════════════════════════════════════════════════════════════════════════

def _read_key(filepath: str, env_var: str | None = None) -> str:
    """Đọc API key từ file hoặc biến môi trường."""
    if env_var and os.environ.get(env_var):
        return os.environ[env_var].strip()
    if os.path.exists(filepath):
        with open(filepath) as f:
            key = f.readline().strip()
        if key:
            return key
    raise FileNotFoundError(
        f"Không tìm thấy API key.\n"
        f"Tạo file '{filepath}' chứa DeepSeek API key, "
        f"hoặc set biến môi trường '{env_var}'."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Load API keys ─────────────────────────────────────────────────────────
    api_key         = _read_key("secret.txt",         env_var="DEEPSEEK_API_KEY")
    api_key_cluster = _read_key("secret_cluster.txt", env_var="DEEPSEEK_API_KEY")

    print(f"[INFO] API key loaded: {api_key[:8]}...")
    print(f"[INFO] Dataset dir  : {DATA_DIR}")
    print(f"[INFO] Max instances: {MAX_INSTANCES or 'ALL (56)'}")
    print(f"[INFO] Filter       : {FILE_FILTER or 'None (all types)'}")
    print(f"[INFO] SEMO iters   : {N_SEMO_ITER}")
    print(f"[INFO] Parallel     : {MAX_PARALLEL}")
    print()

    # ── LLM chính: generate / crossover / mutate heuristic ───────────────────
    llm = DeepSeekLLM(
        api_key=api_key,
        model="deepseek-chat",   # deepseek-chat (V3): nhanh, rẻ
                                 # deepseek-reasoner (R1): chậm hơn, thông minh hơn
        timeout=120,
        temperature=0.8,         # Cao hơn 1 chút để LLM sáng tạo hơn cho bài VRP
        max_tokens=8192,
    )

    # ── LLM cluster: semantic clustering để đa dạng hóa population ───────────
    llm_cluster = DeepSeekClusterLLM(
        api_key=api_key_cluster,
        model="deepseek-chat",
        timeout=60,
    )

    # ── Task: MO-CVRP-DTW ────────────────────────────────────────────────────
    task = BIMOVRPDTWEvaluation(
        data_dir=DATA_DIR,
        max_instances=MAX_INSTANCES,
        file_filter=FILE_FILTER,
        n_semo_iter=N_SEMO_ITER,
        max_parallel_instances=MAX_PARALLEL,
        timeout_seconds=TIMEOUT_SECONDS,
        # ref_point mặc định là [1.1, 1.1] vì cả 2 objectives đã normalised về [0,1]
        ref_point=np.array([1.1, 1.1]),
    )

    # ── MPaGE method ─────────────────────────────────────────────────────────
    method = MPaGE(
        llm=llm,
        llm_cluster=llm_cluster,
        profiler=EoHProfiler(log_dir=LOG_DIR, log_style="complex"),
        evaluation=task,

        # ── Evolution parameters ──────────────────────────────────────────
        max_sample_nums=MAX_SAMPLE_NUMS,
        max_generations=MAX_GENERATIONS,
        pop_size=POP_SIZE,

        # ── Operators (giữ nguyên tất cả để LLM có đủ công cụ) ───────────
        use_e1_operator=True,   # Crossover: kết hợp 2 heuristic khác nhau nhất
        use_e2_operator=True,   # Crossover: dùng backbone chung
        use_m1_operator=True,   # Mutation: thay đổi cấu trúc code
        use_m2_operator=True,   # Mutation: thay đổi tham số / hằng số

        # ── Parallelism ───────────────────────────────────────────────────
        # Tăng num_samplers nếu bạn có quota API lớn
        num_samplers=1,
        num_evaluators=1,

        llm_review=False,
        debug_mode=True,
    )

    print("[INFO] Starting MPaGE on MO-CVRP-DTW with DeepSeek …")
    print(f"[INFO] Results will be saved to: {LOG_DIR}/")
    print()
    method.run()
    print()
    print("[INFO] Done!")
    print(f"[INFO] Kết quả được lưu trong thư mục: {LOG_DIR}/")
    print("[INFO] Xem samples: cat logs_movrp_dtw/*/samples/*.json | python -m json.tool")


if __name__ == "__main__":
    main()
