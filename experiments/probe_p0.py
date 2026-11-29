"""P0 探针 v2：全局热度 vs 用户时刻近期热度（内存友好版）。

逐用户按需取热度行，不构造 (用户 × 物品) 大矩阵。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path('data/processed/IS')
N_USERS, N_ITEMS = 50985, 25848
OUT = Path('results/diag')

train = pd.read_parquet(D / 'train.parquet',
                        columns=['user_idx', 'item_idx', 'timestamp'])
val = pd.read_parquet(D / 'val.parquet', columns=['user_idx', 'item_idx', 'timestamp'])


def month_id(ts):
    d = pd.to_datetime(np.asarray(ts), unit='s')
    return np.asarray(d.year.astype(int) * 12 + d.month.astype(int) - 1)


m = month_id(train['timestamp'].to_numpy())
m0 = int(m.min())
n_months = int(m.max()) - m0 + 1

# C[k, i] = 月份 < m0+k 之前的累计交互数，float32 省内存
C = np.zeros((n_months + 1, N_ITEMS), dtype=np.float32)
np.add.at(C, (m - m0 + 1, train['item_idx'].to_numpy()), 1.0)
np.cumsum(C, axis=0, out=C)
GLOBAL = C[-1]

tau_month = month_id(train.groupby('user_idx')['timestamp'].max()
                     .reindex(range(N_USERS)).to_numpy())
tau_k = np.clip(tau_month - m0, 0, n_months).astype(np.int64)

shield = {}
for u, i in zip(train.user_idx.to_numpy(), train.item_idx.to_numpy()):
    shield.setdefault(int(u), []).append(int(i))

val_t = (val.drop_duplicates('user_idx').set_index('user_idx')['item_idx']
         .astype(int).reindex(range(N_USERS)).to_numpy())

g_rank = np.empty(N_ITEMS, dtype=np.int32)
g_rank[np.argsort(-GLOBAL, kind='stable')] = np.arange(N_ITEMS)
deg = np.bincount(train['user_idx'].to_numpy(), minlength=N_USERS)


def heat_row(u, W):
    """用户 u 的局部热度（φ ∈ [0,1]）；W=None 时用全局热度。"""
    if W is None:
        v = GLOBAL
    else:
        hi, lo = tau_k[u], max(0, tau_k[u] - W)
        v = C[hi] - C[lo]
    v = np.log1p(v)
    mx = v.max()
    return v / mx if mx > 0 else v


def ranks_for(W):
    ranks = np.empty(N_USERS, dtype=np.float64)
    for u in range(N_USERS):
        s = heat_row(u, W).copy()
        t = int(val_t[u])
        sh = shield.get(u)
        if sh:
            s[np.asarray(sh, dtype=np.int64)] = -np.inf
        st = s[t]
        better = int((s > st).sum())
        eq = (s == st)
        eq[t] = False
        if eq.any():
            ei = np.nonzero(eq)[0]
            better += int((g_rank[ei] < g_rank[t]).sum())
        ranks[u] = 1 + better
    return ranks


WS = [None, 3, 6, 12, 24, 48]
ranks_by = {}
print('=== 纯热度排序（验证集）===', flush=True)
for W in WS:
    r = ranks_for(W)
    ranks_by[W] = r
    tag = '全局热度' if W is None else f'W={W}月'
    print(f'{tag:10s} R@20={(r<=20).mean():.5f} R@100={(r<=100).mean():.5f} '
          f'N@20={np.mean(np.where(r<=20, 1/np.log2(r+1), 0)):.5f}', flush=True)

LAYERS = [('0-4', 0, 4), ('5-9', 5, 9), ('10-29', 10, 29), ('>=30', 30, 10 ** 9)]
print(f'\n{"layer":>7s} {"n":>6s} {"全局":>9s} {"W=6":>9s} {"W=12":>9s} {"W=12/全局":>10s}', flush=True)
layers = {}
for lname, lo, hi in LAYERS:
    sel = (deg >= lo) & (deg <= hi)
    g = float((ranks_by[None][sel] <= 100).mean())
    w6 = float((ranks_by[6][sel] <= 100).mean())
    w12 = float((ranks_by[12][sel] <= 100).mean())
    ratio = w12 / g if g > 0 else float('nan')
    layers[lname] = {'n': int(sel.sum()), 'global': g, 'W6': w6, 'W12': w12, 'ratio': ratio}
    print(f'{lname:>7s} {int(sel.sum()):>6d} {g:>9.5f} {w6:>9.5f} {w12:>9.5f} {ratio:>10.2f}',
          flush=True)

out = {'summary': {('global' if W is None else f'W{W}'): {
    'R@20': float((r <= 20).mean()), 'R@100': float((r <= 100).mean()),
    'N@20': float(np.mean(np.where(r <= 20, 1 / np.log2(r + 1), 0)))}
    for W, r in ranks_by.items()}, 'layers': layers}
(OUT / 'p0_probe.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
print('\n-> results/diag/p0_probe.json')