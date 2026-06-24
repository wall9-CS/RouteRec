"""
Rule Type 전체 비교 테스트
==========================
Type 1 (Edge Shortcut) : co_session
Type 2 (Feature Edge)  : product_type_name AND index_group_name 동시 조건

비교 구조:
  k1            : baseline k=1, budget=128         → 논문 val=0.045
  k1_half       : baseline k=1, budget=64
  k3            : baseline k=3, budget=128          → 논문 val=0.395
  cosession     : k1_half(64) + cosession(64)       총 ~128
  cosession_full: k1_full(128) + cosession(128)     총 ~256
  feat_combo    : k1_half(64) + feature_edge(64)    총 ~128
  feat_combo_full: k1_full(128) + feature_edge(128) 총 ~256

Feature Edge AND 조건:
  r1 article의 (product_type_name, index_group_name) 조합과 동일한 articles 추가
  예: "티셔츠 + Ladieswear" → 같은 카테고리+섹션의 다른 articles
  단일 attribute보다 candidate pool이 좁아서 precision이 높음
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────────
DATASET_NAME    = "rel-hm"
TASK_NAME       = "user-item-purchase"
ATTR_COMBO      = ("product_type_name", "index_group_name")

NUM_NEIGHBORS   = 128
NN              = [int(NUM_NEIGHBORS // 2**i) for i in range(6)]  # [128, 64, 32, 16, 8, 4]
PER_RULE_BUDGET = NN[0] // 2                                       # 64
NN_HALF         = [PER_RULE_BUDGET // 2**i for i in range(6)]     # [64, 32, 16, 8, 4, 2]
CO_BUYER_K      = 8

# ── 1. Data Loading ─────────────────────────────────────────────────────────────
print("Loading data...")
from relbench.datasets import get_dataset
from relbench.tasks import get_task

dataset = get_dataset(DATASET_NAME, download=True)
task    = get_task(DATASET_NAME, TASK_NAME, download=True)
db      = dataset.get_db()

src_col = task.src_entity_col  # customer_id
dst_col = task.dst_entity_col  # article_id

tx_df = db.table_dict["transactions"].df.copy()
tx_df["t_dat_unix"] = tx_df["t_dat"].astype(np.int64) // 10**9
tx_df["t_dat_date"] = tx_df["t_dat"].dt.date
tx_df = tx_df.sort_values("t_dat_unix").reset_index(drop=True)
print(f"  transactions: {len(tx_df):,} rows")

# ── 2. Article Attribute Lookup 구축 ────────────────────────────────────────────
print("Building article attribute lookup...")
article_df = db.table_dict["article"].df.copy()

# aid → (product_type_val, index_group_val)
aid2combo: dict = {}
for _, row in article_df.iterrows():
    aid = int(row["article_id"])
    pt  = row.get(ATTR_COMBO[0])
    ig  = row.get(ATTR_COMBO[1])
    if pd.notna(pt) and pd.notna(ig):
        aid2combo[aid] = (pt, ig)

# (product_type_val, index_group_val) → [aid, ...]
combo2articles: dict = defaultdict(list)
for aid, combo in aid2combo.items():
    combo2articles[combo].append(aid)

n_combos = len(combo2articles)
pool_sizes = [len(v) for v in combo2articles.values()]
print(f"  unique (product_type, index_group) combos: {n_combos}")
print(f"  articles per combo — mean: {np.mean(pool_sizes):.1f}  "
      f"median: {np.median(pool_sizes):.1f}  max: {max(pool_sizes)}")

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

# ── 4. 통합 계산 함수 ───────────────────────────────────────────────────────────
def run(gt_df: pd.DataFrame, tx_df: pd.DataFrame, mode: str) -> dict:
    """
    mode:
      "k1"             : baseline k=1, budget=128
      "k1_half"        : baseline k=1, budget=64
      "k3"             : baseline k=3, budget=128
      "cosession"      : k1_half(64) + cosession(64)
      "cosession_full" : k1_full(128) + cosession(128)
      "feat_combo"     : k1_half(64) + feature_edge AND combo(64)
      "feat_combo_full": k1_full(128) + feature_edge AND combo(128)
    """
    assert mode in ("k1", "k1_half", "k3",
                    "cosession", "cosession_full",
                    "feat_combo", "feat_combo_full")

    need_cosession = mode in ("cosession", "cosession_full")
    is_full        = mode in ("k1", "k3", "cosession_full", "feat_combo_full")
    nn             = NN if is_full else NN_HALF
    rule_budget    = NN[0] if is_full else PER_RULE_BUDGET

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    u2a         = defaultdict(list)   # uid → [(aid, date), ...]
    a2u         = defaultdict(list)   # aid → [uid, ...]
    a2uid_date  = defaultdict(list)   # aid → [(uid, date), ...]  (cosession)
    u2date_aids = defaultdict(lambda: defaultdict(list))           # (cosession)

    tx_ptr      = 0
    tx_arr_src  = tx_df[src_col].to_numpy()
    tx_arr_dst  = tx_df[dst_col].to_numpy()
    tx_arr_t    = tx_df["t_dat_unix"].to_numpy()
    tx_arr_date = tx_df["t_dat_date"].to_numpy()
    n_tx        = len(tx_df)

    user_scores      = []
    candidate_counts = []

    for seed_t in tqdm(unique_seed_times, desc=f"  [{mode}]"):

        while tx_ptr < n_tx and tx_arr_t[tx_ptr] <= seed_t:
            uid  = int(tx_arr_src[tx_ptr])
            aid  = int(tx_arr_dst[tx_ptr])
            date = tx_arr_date[tx_ptr]
            u2a[uid].append((aid, date))
            a2u[aid].append(uid)
            if need_cosession:
                a2uid_date[aid].append((uid, date))
                u2date_aids[uid][date].append(aid)
            tx_ptr += 1

        for _, row in gt_df[gt_df["seed_time_unix"] == seed_t].iterrows():
            user_id  = int(row[src_col])
            gt_items = row[dst_col]

            recent_txs = u2a.get(user_id, [])[-nn[0]:]
            r1 = set(aid for aid, _ in recent_txs)

            # ── k=1 ──────────────────────────────────────────────────────────
            if mode in ("k1", "k1_half"):
                reach = set(r1)

            # ── k=3 ──────────────────────────────────────────────────────────
            elif mode == "k3":
                co_users: set = set()
                for aid in r1:
                    co_users.update(a2u.get(aid, [])[-nn[2]:])
                reach = set(r1)
                for cu in co_users:
                    reach.update(a for a, _ in u2a.get(cu, [])[-nn[4]:])

            # ── cosession ────────────────────────────────────────────────────
            # 경로: r1 article → 해당 article 구매자 → 구매자 당일 basket
            elif mode in ("cosession", "cosession_full"):
                reach = set(r1)
                session_reach: set = set()
                for aid in r1:
                    for buyer_uid, buy_date in a2uid_date[aid][-CO_BUYER_K:]:
                        if buyer_uid == user_id:
                            continue
                        basket = u2date_aids[buyer_uid].get(buy_date, [])
                        session_reach.update(a for a in basket if a != aid)
                    if len(session_reach) >= rule_budget:
                        break
                reach |= set(list(session_reach)[:rule_budget])

            # ── feature edge (AND combo) ──────────────────────────────────────
            # 경로: r1 article → (product_type, index_group) 동일 articles
            elif mode in ("feat_combo", "feat_combo_full"):
                reach = set(r1)
                combos: set = set()
                for aid in r1:
                    combo = aid2combo.get(aid)
                    if combo:
                        combos.add(combo)

                feat_reach: set = set()
                for combo in combos:
                    feat_reach.update(combo2articles.get(combo, []))
                    if len(feat_reach) >= rule_budget:
                        break
                feat_reach -= r1  # r1 자신 제외
                reach |= set(list(feat_reach)[:rule_budget])

            candidate_counts.append(len(reach))
            user_scores.append(len(gt_items & reach) / len(gt_items))

    return {
        "score":          float(np.mean(user_scores)),
        "avg_candidates": float(np.mean(candidate_counts)),
    }

# ── 5. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN (full): {NN}")
print(f"NN (half): {NN_HALF}")
print(f"Feature combo: {ATTR_COMBO}")
print("=" * 65)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 65)

run_specs = [
    "k1", "k1_half", "k3",
    "cosession", "cosession_full",
    "feat_combo", "feat_combo_full",
]

results = {}
for mode in run_specs:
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
print(f"{'mode':<25} {'locality':>10} {'avg_cand':>12} {'k3 회수율':>10}")
print("-" * 65)
for mode in run_specs:
    r     = results[mode]
    recov = (r["score"] - k1) / gap * 100 if gap > 0 else 0
    print(f"{mode:<25} {r['score']:>10.4f} {r['avg_candidates']:>12.1f} {recov:>9.1f}%")