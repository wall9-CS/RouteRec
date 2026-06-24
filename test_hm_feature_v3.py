"""
Customer Demographic Edge 테스트
=================================
새 Rule: customer 테이블의 age + postal_code를 활용한 demographic similarity edge

기존 article feature edge가 GT 포착률이 1~2%에 불과했던 이유:
  article meta-data (카테고리, 색상 등)가 실제 GT와 약하게 연관됨

새 방향:
  "나와 비슷한 나이대 + 지역의 사람들이 최근에 산 articles"
  → transaction 기반 k=3 CF와 독립적인 demographic 기반 신호

비교 구조:
  k1           : baseline k=1, budget=128  → 논문 val=0.045
  k3           : baseline k=3, budget=128  → 논문 val=0.395
  demo         : k1_half(64) + demo_edge(64)    총 ~128
  demo_full    : k1_full(128) + demo_edge(128)  총 ~256

Demographic 정의:
  age_group   : age를 10년 단위로 bucketing (~20, 20s, 30s, 40s, 50s, 60+)
  postal_prefix: postal_code 앞 2자리 (지역 구분)
  → (age_group, postal_prefix) 동일 customers가 최근에 산 articles 추가

DEMO_SAMPLE_K: demographic 그룹 내 최근 K명의 구매를 참조
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────────
DATASET_NAME    = "rel-hm"
TASK_NAME       = "user-item-purchase"

NUM_NEIGHBORS   = 128
NN              = [int(NUM_NEIGHBORS // 2**i) for i in range(6)]
PER_RULE_BUDGET = NN[0] // 2   # 64
NN_HALF         = [PER_RULE_BUDGET // 2**i for i in range(6)]

DEMO_SAMPLE_K   = 16   # demographic 그룹 내 몇 명의 구매를 참조할지
DEMO_ARTS_PER_U = 4    # 참조 user당 최근 몇 개 articles를 가져올지

# ── 1. Data Loading ─────────────────────────────────────────────────────────────
print("Loading data...")
from relbench.datasets import get_dataset
from relbench.tasks import get_task

dataset = get_dataset(DATASET_NAME, download=True)
task    = get_task(DATASET_NAME, TASK_NAME, download=True)
db      = dataset.get_db()

src_col = task.src_entity_col
dst_col = task.dst_entity_col

tx_df = db.table_dict["transactions"].df.copy()
tx_df["t_dat_unix"] = tx_df["t_dat"].astype(np.int64) // 10**9
tx_df = tx_df.sort_values("t_dat_unix").reset_index(drop=True)
print(f"  transactions: {len(tx_df):,} rows")

# ── 2. Customer Demographic Lookup 구축 ─────────────────────────────────────────
print("Building customer demographic lookup...")
cust_tbl = "customers" if "customers" in db.table_dict else "customer"
customer_df = db.table_dict[cust_tbl].df.copy()
print(f"  customer table: '{cust_tbl}', rows: {len(customer_df):,}")

# age bucketing
age_bins   = [0, 20, 30, 40, 50, 60, 200]
age_labels = ["~20", "20s", "30s", "40s", "50s", "60+"]
customer_df["age_group"] = pd.cut(
    customer_df["age"], bins=age_bins, labels=age_labels, right=False
).astype(str)

# postal_code 앞 2자리
customer_df["postal_prefix"] = customer_df["postal_code"].astype(str).str[:2]

# uid → demo_key
uid2demo: dict = {}
# demo_key → [uid, ...] (순서는 customer_df 순서로 고정 → deterministic)
demo2users: dict = defaultdict(list)

for _, row in customer_df.iterrows():
    uid = row[task.src_entity_col] if task.src_entity_col in row.index else row["customer_id"]
    ag  = row["age_group"]
    pp  = row["postal_prefix"]
    if ag != "nan" and pp != "na" and pd.notna(ag) and pd.notna(pp):
        key = (ag, pp)
        uid2demo[uid] = key
        demo2users[key].append(uid)

# 통계 출력
group_sizes = [len(v) for v in demo2users.values()]
print(f"  unique demographic groups: {len(demo2users)}")
print(f"  users/group — mean: {np.mean(group_sizes):.1f}  "
      f"median: {np.median(group_sizes):.1f}  max: {max(group_sizes)}")
print(f"  uid2demo coverage: {len(uid2demo):,} / {len(customer_df):,} customers")

# ── 3. GT 로드 ──────────────────────────────────────────────────────────────────
def load_gt(split: str) -> pd.DataFrame:
    tbl = task.get_table(split)
    df  = tbl.df.copy()
    df["seed_time_unix"] = pd.to_datetime(df[tbl.time_col]).astype(np.int64) // 10**9
    df[dst_col] = df[dst_col].apply(
        lambda x: set(map(int, x))
        if hasattr(x, "__iter__") and not isinstance(x, str)
        else set()
    )
    return df[df[dst_col].map(len) > 0].reset_index(drop=True)

val_df = load_gt("val")
print(f"  val rows: {len(val_df):,}")

# ── 4. 계산 함수 ────────────────────────────────────────────────────────────────
def run(gt_df: pd.DataFrame, tx_df: pd.DataFrame, mode: str) -> dict:
    """
    mode:
      "k1"       : baseline k=1, budget=128
      "k3"       : baseline k=3, budget=128
      "demo"     : k1_half(64) + demographic edge(64)
      "demo_full": k1_full(128) + demographic edge(128)
    """
    assert mode in ("k1", "k3", "demo", "demo_full")

    is_full     = mode in ("k1", "k3", "demo_full")
    nn          = NN if is_full else NN_HALF
    rule_budget = NN[0] if is_full else PER_RULE_BUDGET

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    u2a = defaultdict(list)   # uid → [aid, ...] 시간순
    a2u = defaultdict(list)   # aid → [uid, ...]

    tx_ptr     = 0
    tx_arr_src = tx_df[src_col].to_numpy()
    tx_arr_dst = tx_df[dst_col].to_numpy()
    tx_arr_t   = tx_df["t_dat_unix"].to_numpy()
    n_tx       = len(tx_df)

    user_scores      = []
    candidate_counts = []

    for seed_t in tqdm(unique_seed_times, desc=f"  [{mode}]"):

        while tx_ptr < n_tx and tx_arr_t[tx_ptr] <= seed_t:
            uid = int(tx_arr_src[tx_ptr])
            aid = int(tx_arr_dst[tx_ptr])
            u2a[uid].append(aid)
            a2u[aid].append(uid)
            tx_ptr += 1

        for _, row in gt_df[gt_df["seed_time_unix"] == seed_t].iterrows():
            user_id  = int(row[src_col])
            gt_items = row[dst_col]

            r1 = set(u2a.get(user_id, [])[-nn[0]:])

            # ── k=1 ──────────────────────────────────────────────────────────
            if mode == "k1":
                reach = set(r1)

            # ── k=3 ──────────────────────────────────────────────────────────
            elif mode == "k3":
                co_users: set = set()
                for aid in r1:
                    co_users.update(a2u.get(aid, [])[-nn[2]:])
                reach = set(r1)
                for cu in co_users:
                    reach.update(u2a.get(cu, [])[-nn[4]:])

            # ── demographic edge ──────────────────────────────────────────────
            # 경로: user → (age_group, postal_prefix) → similar_users → 최근 구매
            elif mode in ("demo", "demo_full"):
                reach = set(r1)
                demo_key = uid2demo.get(user_id)

                if demo_key:
                    similar_users = demo2users.get(demo_key, [])
                    # 리스트 뒤쪽 DEMO_SAMPLE_K명 참조 (deterministic)
                    sampled = [u for u in similar_users[-DEMO_SAMPLE_K:]
                               if u != user_id]
                    demo_reach: set = set()
                    for su in sampled:
                        demo_reach.update(u2a.get(su, [])[-DEMO_ARTS_PER_U:])
                        if len(demo_reach) >= rule_budget:
                            break
                    demo_reach -= r1  # r1 자신 제외
                    reach |= set(list(demo_reach)[:rule_budget])

            candidate_counts.append(len(reach))
            user_scores.append(len(gt_items & reach) / len(gt_items))

    return {
        "score":          float(np.mean(user_scores)),
        "avg_candidates": float(np.mean(candidate_counts)),
    }

# ── 5. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN (full): {NN}")
print(f"NN (half): {NN_HALF}")
print(f"DEMO_SAMPLE_K={DEMO_SAMPLE_K}, DEMO_ARTS_PER_U={DEMO_ARTS_PER_U}")
print("=" * 65)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 65)

results = {}
for mode in ["k1", "k3", "demo", "demo_full"]:
    print(f"\n[val] mode = {mode}")
    results[mode] = run(val_df, tx_df, mode)
    r = results[mode]
    print(f"  locality score  : {r['score']:.4f}")
    print(f"  avg candidates  : {r['avg_candidates']:.1f}")

# ── 6. 결과 요약 ────────────────────────────────────────────────────────────────
k1  = results["k1"]["score"]
k3  = results["k3"]["score"]
gap = k3 - k1

print("\n" + "=" * 65)
print(f"{'mode':<20} {'locality':>10} {'avg_cand':>12} {'k3 회수율':>10}")
print("-" * 65)
for mode in ["k1", "k3", "demo", "demo_full"]:
    r     = results[mode]
    recov = (r["score"] - k1) / gap * 100 if gap > 0 else 0
    print(f"{mode:<20} {r['score']:>10.4f} {r['avg_candidates']:>12.1f} {recov:>9.1f}%")