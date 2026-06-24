"""
Product Code Variant Edge 테스트
==================================
새 Rule: 같은 product_code의 다른 article (다른 색상/사이즈/variant)

기존 rule들 (article feature, demographic) 이 1~2% 수준에 그친 이유:
  meta-data 기반 edge들이 GT와 약하게 연관됨
  GT의 60%는 k=3에도 없고, 나머지 40%는 transaction CF 경로로만 효율적 도달 가능

새 방향:
  H&M에서 동일 product_code = 같은 제품의 다른 색상/사이즈
  user가 black T-shirt를 샀다면 → 같은 T-shirt의 white/navy 등 variant를 candidate에 추가
  k=1의 "정확히 같은 article 반복" 보다 넓으면서 강한 구매 의도 신호

비교 구조:
  k1             : baseline k=1, budget=128       → 논문 val=0.045
  k3             : baseline k=3, budget=128        → 논문 val=0.395
  variant        : k1_half(64) + variant_edge(64)  총 ~128
  variant_full   : k1_full(128) + variant_edge(128) 총 ~256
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

# ── 2. Product Code Variant Lookup 구축 ─────────────────────────────────────────
print("Building product code variant lookup...")
article_df = db.table_dict["article"].df.copy()

# aid → product_code
aid2pcode: dict = {}
# product_code → [aid, ...]
pcode2articles: dict = defaultdict(list)

for _, row in article_df.iterrows():
    aid   = int(row["article_id"])
    pcode = row.get("product_code")
    if pd.notna(pcode):
        pcode = int(pcode)
        aid2pcode[aid]         = pcode
        pcode2articles[pcode].append(aid)

variant_sizes = [len(v) for v in pcode2articles.values()]
print(f"  unique product_codes: {len(pcode2articles):,}")
print(f"  variants/product_code — mean: {np.mean(variant_sizes):.1f}  "
      f"median: {np.median(variant_sizes):.1f}  max: {max(variant_sizes)}")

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
      "k1"          : baseline k=1, budget=128
      "k3"          : baseline k=3, budget=128
      "variant"     : k1_half(64) + product_code variant edge(64)
      "variant_full": k1_full(128) + product_code variant edge(128)
    """
    assert mode in ("k1", "k3", "variant", "variant_full")

    is_full     = mode in ("k1", "k3", "variant_full")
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

            # ── product_code variant edge ─────────────────────────────────────
            # 경로: r1 article → product_code → 같은 product_code의 다른 articles
            elif mode in ("variant", "variant_full"):
                reach = set(r1)
                pcodes: set = set()
                for aid in r1:
                    pc = aid2pcode.get(aid)
                    if pc:
                        pcodes.add(pc)

                variant_reach: set = set()
                for pc in pcodes:
                    variant_reach.update(pcode2articles.get(pc, []))
                    if len(variant_reach) >= rule_budget:
                        break
                variant_reach -= r1   # r1 자신 제외
                reach |= set(list(variant_reach)[:rule_budget])

            candidate_counts.append(len(reach))
            user_scores.append(len(gt_items & reach) / len(gt_items))

    return {
        "score":          float(np.mean(user_scores)),
        "avg_candidates": float(np.mean(candidate_counts)),
    }

# ── 5. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN (full): {NN}")
print(f"NN (half): {NN_HALF}")
print("=" * 65)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 65)

results = {}
for mode in ["k1", "k3", "variant", "variant_full"]:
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
for mode in ["k1", "k3", "variant", "variant_full"]:
    r     = results[mode]
    recov = (r["score"] - k1) / gap * 100 if gap > 0 else 0
    print(f"{mode:<20} {r['score']:>10.4f} {r['avg_candidates']:>12.1f} {recov:>9.1f}%")