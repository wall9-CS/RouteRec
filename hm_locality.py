"""
ContextGNN Locality Score 재현
================================
논문 Table 1 target (rel-hm user-item-purchase):
  k=1  val=0.045  test=0.048
  k=3  val=0.395  test=0.417

benchmark 파일 기반 핵심 설정:
  NUM_NEIGHBORS = 128
  NUM_LAYERS    = 2
  num_neighbors = [128, 64]          ← k=1용
  temporal_strategy = "last"

bipartite k-hop → hetero num_layers 매핑 (rel-hm star schema 기준):
  customer → tx → article           (hetero 2-hop = bipartite k=1)
  article  → tx → customer          (hetero 4-hop = bipartite k=2, intermediate)
  customer → tx → article           (hetero 6-hop = bipartite k=3)

hetero num_layers=6의 neighbor 수:
  [128, 64, 32, 16, 8, 4]  (= 128 // 2^i)

각 hop에서 tx당 실제 연결 수:
  tx → article : 1개 (각 tx는 1개 article과 연결)
  tx → customer: 1개 (각 tx는 1개 customer와 연결)
따라서 제한은 tx 개수 기준:

  k=1 articles  : last 128개 tx → 최대 128개 articles  (nn[0]=128)
  co_purchasers : 각 article의 last 32개 tx → 최대 32명  (nn[2]=32)
  k=3 articles  : 각 co_purchaser의 last 8개 tx → 최대 8개 articles (nn[4]=8)

temporal_strategy="last": 시간 역순(최근) N개 선택
  → u2a[uid]를 시간순 누적 후 [-N:] slicing
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET_NAME  = "rel-hm"
TASK_NAME     = "user-item-purchase"

# benchmark 파일 기준 하이퍼파라미터
NUM_NEIGHBORS = 128
NUM_LAYERS    = 2
# num_neighbors per layer: [128//2^0, 128//2^1, ..., 128//2^5]
NN = [int(NUM_NEIGHBORS // 2**i) for i in range(6)]
# [128, 64, 32, 16, 8, 4]

# ── 1. Data Loading ─────────────────────────────────────────────────────────────
print("Loading data...")
from relbench.datasets import get_dataset
from relbench.tasks import get_task

dataset = get_dataset(DATASET_NAME, download=True)
task    = get_task(DATASET_NAME, TASK_NAME, download=True)
db      = dataset.get_db()

src_col = task.src_entity_col   # customer_id
dst_col = task.dst_entity_col   # article_id

# tx를 시간순 정렬 (temporal "last" 구현을 위해)
tx_df = db.table_dict["transactions"].df.copy()
tx_df["t_dat_unix"] = tx_df["t_dat"].astype(np.int64) // 10**9
tx_df = tx_df.sort_values("t_dat_unix").reset_index(drop=True)
print(f"  transactions: {len(tx_df):,} rows")

# ── 2. GT 로드 ──────────────────────────────────────────────────────────────────
def load_gt(split: str) -> pd.DataFrame:
    tbl = task.get_table(split)
    df  = tbl.df.copy()
    df["seed_time_unix"] = (
        pd.to_datetime(df[tbl.time_col]).astype(np.int64) // 10**9
    )
    df[dst_col] = df[dst_col].apply(
        lambda x: set(map(int, x))
        if hasattr(x, "__iter__") and not isinstance(x, str)
        else set()
    )
    return df[df[dst_col].map(len) > 0].reset_index(drop=True)

val_df  = load_gt("val")
test_df = load_gt("test")
print(f"  val  rows: {len(val_df):,}  seed_times: {val_df['seed_time_unix'].nunique()}")
print(f"  test rows: {len(test_df):,}  seed_times: {test_df['seed_time_unix'].nunique()}")

# ── 3. Locality Score 계산 ──────────────────────────────────────────────────────

def compute_locality_score(gt_df: pd.DataFrame, tx_df: pd.DataFrame, k: int) -> float:
    assert k in (1, 3)

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    # Incremental lookup 구축 (시간순 누적 → "last" slicing 가능)
    # u2a[uid] = list of article_ids (시간순, 중복 포함 → 최근 N개 선택 시 중복 자동 제거)
    # a2u[aid] = list of customer_ids (시간순)
    u2a: dict = defaultdict(list)
    a2u: dict = defaultdict(list)

    tx_ptr     = 0
    tx_arr_src = tx_df[src_col].to_numpy()
    tx_arr_dst = tx_df[dst_col].to_numpy()
    tx_arr_t   = tx_df["t_dat_unix"].to_numpy()
    n_tx       = len(tx_df)

    user_scores: list = []

    for seed_t in tqdm(unique_seed_times, desc=f"  k={k}"):

        # seed_t 이전 tx만 incremental 추가 (시간순)
        while tx_ptr < n_tx and tx_arr_t[tx_ptr] <= seed_t:
            uid = int(tx_arr_src[tx_ptr])
            aid = int(tx_arr_dst[tx_ptr])
            u2a[uid].append(aid)
            a2u[aid].append(uid)
            tx_ptr += 1

        rows_at_t = gt_df[gt_df["seed_time_unix"] == seed_t]

        for _, row in rows_at_t.iterrows():
            user_id  = int(row[src_col])
            gt_items = row[dst_col]   # set[int]

            # ── bipartite k=1 ─────────────────────────────────────────────────
            # hetero: customer → tx(NN[0]개) → article
            # temporal "last": 최근 NN[0]개 tx의 articles
            r1 = set(u2a.get(user_id, [])[-NN[0]:])   # last 128개

            if k == 1:
                reach = r1
            else:
                # ── bipartite k=3 ─────────────────────────────────────────────
                # hetero layer 3: article → tx (NN[2]=32개)
                # tx당 customer 1명이므로 = 각 article의 last 32명 co_purchasers
                co_users: set = set()
                for aid in r1:
                    buyers = a2u.get(aid, [])[-NN[2]:]   # last 32명
                    co_users.update(buyers)

                # hetero layer 5: customer → tx (NN[4]=8개)
                # tx당 article 1개이므로 = 각 co_user의 last 8개 articles
                r3 = set(r1)
                for cu in co_users:
                    arts = u2a.get(cu, [])[-NN[4]:]      # last 8개
                    r3.update(arts)

                reach = r3

            score = len(gt_items & reach) / len(gt_items)
            user_scores.append(score)

    return float(np.mean(user_scores)) if user_scores else 0.0


# ── 4. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN schedule: {NN}")
print(f"k=1: last {NN[0]} articles")
print(f"k=3: last {NN[0]} articles → last {NN[2]} co_purchasers → last {NN[4]} articles")
print("=" * 60)
print("Target: k=1 val=0.045 test=0.048 / k=3 val=0.395 test=0.417")
print("=" * 60)

results = {}
for split, gt_df in [("val", val_df), ("test", test_df)]:
    for k in [1, 3]:
        print(f"\n[{split}] k={k}")
        score = compute_locality_score(gt_df, tx_df, k)
        results[(split, k)] = score
        print(f"  → {score:.3f}")

print("\n" + "=" * 60)
print(f"{'':8s} {'k=1':>8s} {'k=3':>8s}")
for split in ["val", "test"]:
    print(f"{split:8s} {results[(split,1)]:8.3f} {results[(split,3)]:8.3f}")
print("\n논문 Table 1:")
print(f"{'val':8s} {'0.045':>8s} {'0.395':>8s}")
print(f"{'test':8s} {'0.048':>8s} {'0.417':>8s}")