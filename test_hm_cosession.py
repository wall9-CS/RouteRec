"""
Co-session Shortcut Rule 테스트
================================
다음 네 가지를 비교:
  A) baseline k=1            (budget=128)  → 논문 val=0.045
  B) baseline k=1 half       (budget=64)   → budget 절반 손실 확인
  C) k=1 half + co_session   (각 64)       → shortcut 순수 기여 확인
  D) baseline k=3            (budget=128)  → 논문 val=0.395, 궁극 비교 대상

핵심 질문:
  co_session shortcut 하나로 k=3 CF 효과 중 얼마를 k=1 수준에서 대체할 수 있는가?
  C가 D에 얼마나 근접하느냐가 shortcut의 효과를 판단하는 기준.

co_session shortcut:
  r1의 각 article을 구매한 다른 user들이 그 날 같이 구매한 articles를 추가.
  경로: user → r1(article) → co_purchaser → co_purchaser의 당일 basket
  k=3이 필요했던 CF 경로를 k=1 수준으로 압축하는 효과.

Budget 설계:
  k=1 단독:      budget = 128  (NN[0])
  rule 2개 공유: budget = 64   (PER_RULE_BUDGET = NN[0] // 2)
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────────
DATASET_NAME = "rel-hm"
TASK_NAME    = "user-item-purchase"

NUM_NEIGHBORS   = 128
NN              = [int(NUM_NEIGHBORS // 2**i) for i in range(6)]  # [128, 64, 32, 16, 8, 4]
PER_RULE_BUDGET = NN[0] // 2                                       # 64
NN_HALF         = [PER_RULE_BUDGET // 2**i for i in range(6)]     # [64, 32, 16, 8, 4, 2]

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
tx_df["t_dat_date"] = tx_df["t_dat"].dt.date          # co_session용 날짜 컬럼
tx_df = tx_df.sort_values("t_dat_unix").reset_index(drop=True)
print(f"  transactions: {len(tx_df):,} rows")

# ── 2. GT 로드 ──────────────────────────────────────────────────────────────────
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

# ── 3. 통합 계산 함수 ───────────────────────────────────────────────────────────
def run(gt_df: pd.DataFrame, tx_df: pd.DataFrame, mode: str) -> dict:
    """
    mode:
      'k1'            : baseline k=1, budget=128
      'k1_half'       : baseline k=1, budget=64
      'cosession'     : k=1 half(64) + co_session shortcut(64)   총 budget=128
      'cosession_full': k=1 full(128) + co_session shortcut(128) 총 budget=256
      'k3'            : baseline k=3, budget=128  (궁극 비교 대상)
    """
    assert mode in ("k1", "k1_half", "cosession", "cosession_full", "k3")

    unique_seed_times = sorted(gt_df["seed_time_unix"].unique())

    # u2a        : uid → [(aid, date), ...]  시간순
    # a2u        : aid → [uid, ...]          시간순  (baseline k=3 co_purchaser 탐색용)
    # a2uid_date : aid → [(uid, date), ...]  시간순  (co_session: 구매자+날짜 동시 조회용)
    # u2date_aids: uid → {date → [aids]}             (co_session: 특정 날 basket 조회용)
    u2a         = defaultdict(list)
    a2u         = defaultdict(list)
    a2uid_date  = defaultdict(list)                        # co_session 전용
    u2date_aids = defaultdict(lambda: defaultdict(list))   # co_session 전용

    tx_ptr      = 0
    tx_arr_src  = tx_df[src_col].to_numpy()
    tx_arr_dst  = tx_df[dst_col].to_numpy()
    tx_arr_t    = tx_df["t_dat_unix"].to_numpy()
    tx_arr_date = tx_df["t_dat_date"].to_numpy()
    n_tx        = len(tx_df)

    user_scores      = []
    candidate_counts = []

    nn = NN if mode in ("k1", "k3", "cosession_full") else NN_HALF

    for seed_t in tqdm(unique_seed_times, desc=f"  [{mode}]"):

        # seed_t 이전 tx 증가적 추가
        while tx_ptr < n_tx and tx_arr_t[tx_ptr] <= seed_t:
            uid  = int(tx_arr_src[tx_ptr])
            aid  = int(tx_arr_dst[tx_ptr])
            date = tx_arr_date[tx_ptr]
            u2a[uid].append((aid, date))
            a2u[aid].append(uid)
            if mode in ("cosession", "cosession_full"):
                a2uid_date[aid].append((uid, date))   # article → (구매자, 날짜)
                u2date_aids[uid][date].append(aid)    # 구매자 → 날짜 → basket
            tx_ptr += 1

        for _, row in gt_df[gt_df["seed_time_unix"] == seed_t].iterrows():
            user_id  = int(row[src_col])
            gt_items = row[dst_col]

            recent_txs = u2a.get(user_id, [])[-nn[0]:]  # last nn[0]개 (aid, date)
            r1 = set(aid for aid, _ in recent_txs)

            # ── k=1: r1만 사용 ────────────────────────────────────────────────
            if mode in ("k1", "k1_half"):
                reach = set(r1)

            # ── k=3: co_purchaser까지 확장 ────────────────────────────────────
            elif mode == "k3":
                co_users: set = set()
                for aid in r1:
                    co_users.update(a2u.get(aid, [])[-nn[2]:])
                reach = set(r1)
                for cu in co_users:
                    reach.update(a for a, _ in u2a.get(cu, [])[-nn[4]:])

            # ── cosession: k=1 half(64) + co_session shortcut(64)  총 128 ──────
            elif mode == "cosession":
                reach = set(r1)
                session_reach: set = set()
                CO_BUYER_K = 8

                for aid in r1:
                    buyers = a2uid_date[aid][-CO_BUYER_K:]
                    for buyer_uid, buy_date in buyers:
                        if buyer_uid == user_id:
                            continue
                        basket = u2date_aids[buyer_uid].get(buy_date, [])
                        session_reach.update(a for a in basket if a != aid)
                    if len(session_reach) >= PER_RULE_BUDGET:
                        break
                reach |= set(list(session_reach)[:PER_RULE_BUDGET])

            # ── cosession_full: k=1 full(128) + co_session shortcut(128) 총 256
            elif mode == "cosession_full":
                reach = set(r1)
                session_reach = set()
                CO_BUYER_K = 8

                for aid in r1:
                    buyers = a2uid_date[aid][-CO_BUYER_K:]
                    for buyer_uid, buy_date in buyers:
                        if buyer_uid == user_id:
                            continue
                        basket = u2date_aids[buyer_uid].get(buy_date, [])
                        session_reach.update(a for a in basket if a != aid)
                    if len(session_reach) >= NN[0]:
                        break
                reach |= set(list(session_reach)[:NN[0]])

            candidate_counts.append(len(reach))
            user_scores.append(len(gt_items & reach) / len(gt_items))

    return {
        "score":           float(np.mean(user_scores)),
        "avg_candidates":  float(np.mean(candidate_counts)),
    }

# ── 4. 실행 ─────────────────────────────────────────────────────────────────────
print(f"\nNN schedule (full):      {NN}")
print(f"NN schedule (half):      {NN_HALF}")
print(f"co_session budget:       {PER_RULE_BUDGET}")
print("=" * 60)
print("논문 target: val k=1=0.045  k=3=0.395")
print("=" * 60)

results = {}
for mode in ["k1", "k1_half", "cosession", "cosession_full", "k3"]:
    print(f"\n[val] mode = {mode}")
    results[mode] = run(val_df, tx_df, mode)
    r = results[mode]
    print(f"  locality score  : {r['score']:.4f}")
    print(f"  avg candidates  : {r['avg_candidates']:.1f}")

# ── 5. 결과 요약 ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"{'mode':<25} {'locality':>10} {'avg_cand':>12}")
print("-" * 47)
for mode, res in results.items():
    print(f"{mode:<25} {res['score']:>10.4f} {res['avg_candidates']:>12.1f}")

k1  = results["k1"]["score"]
k1h = results["k1_half"]["score"]
cs  = results["cosession"]["score"]
csf = results["cosession_full"]["score"]
k3  = results["k3"]["score"]
print("-" * 47)
print(f"\n해석:")
print(f"  budget 절반으로 인한 손실:           {k1h - k1:+.4f}  (k1_half - k1)")
print(f"  co_session 순수 기여 (half):         {cs  - k1h:+.4f}  (cosession - k1_half)")
print(f"  co_session 순수 기여 (full):         {csf - k1:+.4f}  (cosession_full - k1)")
print(f"  k=3 대비 gap (cosession half):       {cs  - k3:+.4f}  (cosession - k3)")
print(f"  k=3 대비 gap (cosession full):       {csf - k3:+.4f}  (cosession_full - k3)")
print(f"  k=3 효과 회수 (cosession half):      {(cs  - k1) / (k3 - k1) * 100:.1f}%")
print(f"  k=3 효과 회수 (cosession full):      {(csf - k1) / (k3 - k1) * 100:.1f}%")