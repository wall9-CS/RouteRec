"""
Variant + Co-session 조합 테스트
===================================
variant rule이 6~9% k3 회수율을 달성한 이후,
co_session shortcut을 함께 적용했을 때 추가 이득이 있는지 확인.

budget 설계 (각 rule 독립 할당):
  variant_cosession     : r1(64) + variant(64) + cosession(64)   총 최대 ~192
  variant_cosession_full: r1(128) + variant(128) + cosession(128) 총 최대 ~384

비교 대상:
  k1                    : baseline, budget=128
  k3                    : baseline, budget=128
  variant               : r1_half(64) + variant(64)
  variant_full          : r1_full(128) + variant(128)
  variant_cosession     : r1_half(64) + variant(64) + cosession(64)
  variant_cosession_full: r1_full(128) + variant(128) + cosession(128)

co_session 경로:
  r1 article → 해당 article 구매자 → 구매자의 당일 basket articles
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
CO_BUYER_K      = 8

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
tx_df["t_dat_date"] = tx_df["t_dat"].dt.date
tx_df = tx_df.sort_values("t_dat_unix").reset_index(drop=True)
print(f"  transactions: {len(tx_df):,} rows")

# ── 2. Product Code Variant Lookup ──────────────────────────────────────────────
print("Building lookups...")
article_df = db.table_dict["article"].df.copy()

aid2pcode:     dict = {}
pcode2articles: dict = defaultdict(list)

for _, row in article_df.iterrows():
    aid   = int(row["article_id"])
    pcode = row.get("product_code")
    if pd.notna(pcode):
        pcode = int(pcode)
        aid2pcode[aid] = pcode
        pcode2articles[pcode].append(aid)

variant_sizes = [len(v) for v in pcode2articles.values()]
print(f"  product_codes: {len(pcode2articles):,}  "
      f"variants/code — mean: {np.mean(variant_sizes):.1f}  "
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
    assert mode in ("k1", "k3",
                    "variant", "variant_full",
                    "variant_cosession", "variant_cosession_full")

    need_cosession = "cosession" in mode
    is_full        = mode in ("k1", "k3", "variant_full", "variant_cosession_full")
    nn             = NN if is_full else NN_HALF
    rule_budget    = NN[0] if is_full else PER_RULE_BUDGET

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    u2a         = defaultdict(list)
    a2u         = defaultdict(list)
    a2uid_date  = defaultdict(list)                       # cosession 전용
    u2date_aids = defaultdict(lambda: defaultdict(list))  # cosession 전용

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
            u2a[uid].append(aid)
            a2u[aid].append(uid)
            if need_cosession:
                a2uid_date[aid].append((uid, date))
                u2date_aids[uid][date].append(aid)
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

            # ── variant only ─────────────────────────────────────────────────
            elif mode in ("variant", "variant_full"):
                reach = set(r1)
                pcodes: set = set(
                    aid2pcode[aid] for aid in r1 if aid in aid2pcode
                )
                variant_reach: set = set()
                for pc in pcodes:
                    variant_reach.update(pcode2articles.get(pc, []))
                    if len(variant_reach) >= rule_budget:
                        break
                variant_reach -= r1
                reach |= set(list(variant_reach)[:rule_budget])

            # ── variant + cosession ───────────────────────────────────────────
            elif mode in ("variant_cosession", "variant_cosession_full"):
                reach = set(r1)

                # variant rule
                pcodes = set(
                    aid2pcode[aid] for aid in r1 if aid in aid2pcode
                )
                variant_reach = set()
                for pc in pcodes:
                    variant_reach.update(pcode2articles.get(pc, []))
                    if len(variant_reach) >= rule_budget:
                        break
                variant_reach -= r1
                reach |= set(list(variant_reach)[:rule_budget])

                # cosession rule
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

            candidate_counts.append(len(reach))
            user_scores.append(len(gt_items & reach) / len(gt_items))

    return {
        "score":          float(np.mean(user_scores)),
        "avg_candidates": float(np.mean(candidate_counts)),
    }

# ── 5. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN (full): {NN}  NN (half): {NN_HALF}")
print("=" * 65)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 65)

modes = ["k1", "k3", "variant", "variant_full",
         "variant_cosession", "variant_cosession_full"]

results = {}
for mode in modes:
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
print(f"{'mode':<30} {'locality':>10} {'avg_cand':>12} {'k3 회수율':>10}")
print("-" * 65)
for mode in modes:
    r     = results[mode]
    recov = (r["score"] - k1) / gap * 100 if gap > 0 else 0
    print(f"{mode:<30} {r['score']:>10.4f} {r['avg_candidates']:>12.1f} {recov:>9.1f}%")

# cosession 순수 기여 분리
vs  = results["variant"]["score"]
vsf = results["variant_full"]["score"]
vcs = results["variant_cosession"]["score"]
vcsf = results["variant_cosession_full"]["score"]
print(f"\n해석:")
print(f"  cosession 추가 기여 (half): {vcs  - vs:+.4f}  "
      f"({vcs:.4f} - {vs:.4f})")
print(f"  cosession 추가 기여 (full): {vcsf - vsf:+.4f}  "
      f"({vcsf:.4f} - {vsf:.4f})")