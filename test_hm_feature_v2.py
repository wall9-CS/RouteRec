"""
Feature Edge 조합 비교 테스트 v2
=================================
이전 조합 (product_type AND index_group) 대비 새 조합 테스트:
  조합 1: product_type_name AND colour_group_name  → 카테고리 + 색상
  조합 2: section_name AND colour_group_name       → 상위 카테고리 + 색상

비교 구조:
  k1                  : baseline k=1, budget=128    → 논문 val=0.045
  k3                  : baseline k=3, budget=128    → 논문 val=0.395
  feat_type_colour     : k1_half(64) + combo1(64)   총 ~128
  feat_type_colour_full: k1_full(128) + combo1(128) 총 ~256
  feat_sec_colour      : k1_half(64) + combo2(64)   총 ~128
  feat_sec_colour_full : k1_full(128) + combo2(128) 총 ~256
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────────
DATASET_NAME = "rel-hm"
TASK_NAME    = "user-item-purchase"

COMBOS = {
    "type_colour": ("product_type_name", "colour_group_name"),
    "sec_colour" : ("section_name",      "colour_group_name"),
}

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

# ── 2. Article Attribute Lookup 구축 ────────────────────────────────────────────
print("Building article attribute lookups...")
article_df = db.table_dict["article"].df.copy()

# combo_name → aid2combo, combo2articles
aid2combo_map       = {}   # combo_name → {aid: (val1, val2)}
combo2articles_map  = {}   # combo_name → {(val1, val2): [aid, ...]}

for combo_name, (col1, col2) in COMBOS.items():
    aid2combo       = {}
    combo2articles  = defaultdict(list)
    for _, row in article_df.iterrows():
        aid = int(row["article_id"])
        v1  = row.get(col1)
        v2  = row.get(col2)
        if pd.notna(v1) and pd.notna(v2):
            key = (v1, v2)
            aid2combo[aid]       = key
            combo2articles[key].append(aid)
    aid2combo_map[combo_name]      = aid2combo
    combo2articles_map[combo_name] = combo2articles

    pool_sizes = [len(v) for v in combo2articles.values()]
    print(f"  [{combo_name}] ({col1} AND {col2})")
    print(f"    unique combos: {len(combo2articles)}")
    print(f"    articles/combo — mean: {np.mean(pool_sizes):.1f}  "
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

# ── 4. 계산 함수 ────────────────────────────────────────────────────────────────
def run(gt_df: pd.DataFrame, tx_df: pd.DataFrame,
        mode: str, combo_name: str = None) -> dict:
    """
    mode:
      "k1"       : baseline k=1, budget=128
      "k3"       : baseline k=3, budget=128
      "feat"     : k1_half(64) + feature_edge combo(64)
      "feat_full": k1_full(128) + feature_edge combo(128)

    combo_name: "type_colour" | "sec_colour"  (feat / feat_full 시 필요)
    """
    assert mode in ("k1", "k3", "feat", "feat_full")
    if mode in ("feat", "feat_full"):
        assert combo_name in COMBOS

    is_full     = mode in ("k1", "k3", "feat_full")
    nn          = NN if is_full else NN_HALF
    rule_budget = NN[0] if is_full else PER_RULE_BUDGET

    aid2combo      = aid2combo_map.get(combo_name, {})
    combo2articles = combo2articles_map.get(combo_name, {})

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    u2a = defaultdict(list)   # uid → [(aid, date), ...]
    a2u = defaultdict(list)   # aid → [uid, ...]

    tx_ptr      = 0
    tx_arr_src  = tx_df[src_col].to_numpy()
    tx_arr_dst  = tx_df[dst_col].to_numpy()
    tx_arr_t    = tx_df["t_dat_unix"].to_numpy()
    n_tx        = len(tx_df)

    user_scores      = []
    candidate_counts = []

    for seed_t in tqdm(unique_seed_times,
                       desc=f"  [{mode}]" + (f"[{combo_name}]" if combo_name else "")):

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

            # ── feature edge (AND combo) ──────────────────────────────────────
            elif mode in ("feat", "feat_full"):
                reach = set(r1)
                combos: set = set()
                for aid in r1:
                    key = aid2combo.get(aid)
                    if key:
                        combos.add(key)

                feat_reach: set = set()
                for key in combos:
                    feat_reach.update(combo2articles.get(key, []))
                    if len(feat_reach) >= rule_budget:
                        break
                feat_reach -= r1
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
print("=" * 65)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 65)

run_specs = [
    # (result_key,             mode,        combo_name)
    ("k1",                     "k1",        None),
    ("k3",                     "k3",        None),
    ("feat_type_colour",       "feat",      "type_colour"),
    ("feat_type_colour_full",  "feat_full", "type_colour"),
    ("feat_sec_colour",        "feat",      "sec_colour"),
    ("feat_sec_colour_full",   "feat_full", "sec_colour"),
]

results = {}
for key, mode, combo_name in run_specs:
    print(f"\n[val] {key}")
    results[key] = run(val_df, tx_df, mode, combo_name=combo_name)
    r = results[key]
    print(f"  locality score  : {r['score']:.4f}")
    print(f"  avg candidates  : {r['avg_candidates']:.1f}")

# ── 6. 결과 요약 ────────────────────────────────────────────────────────────────
k1  = results["k1"]["score"]
k3  = results["k3"]["score"]
gap = k3 - k1

print("\n" + "=" * 65)
print(f"{'key':<30} {'locality':>10} {'avg_cand':>12} {'k3 회수율':>10}")
print("-" * 65)
for key, _, _ in run_specs:
    r     = results[key]
    recov = (r["score"] - k1) / gap * 100 if gap > 0 else 0
    print(f"{key:<30} {r['score']:>10.4f} {r['avg_candidates']:>12.1f} {recov:>9.1f}%")