"""编码商品文本并构建语义 kNN 图（CPU/GPU 均可，约 10-20 分钟）。

产出：
  artifacts_static/IS/item_text_emb.npy    (25848, 384)，行号 = processed item_idx
  artifacts_static/IS/item_knn_k10.npz     稀疏 kNN 图（对称化，只保留 cos>0）
  artifacts_static/IS/knn_stats.json       覆盖统计

文本 = title + brand + category + features 拼接。
"""
import json
import os
from pathlib import Path

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

REPO = Path('/root/autodl-tmp/deeptime-rec')
OUT = REPO / 'artifacts_static' / 'IS'
OUT.mkdir(parents=True, exist_ok=True)

meta = pd.read_parquet(REPO / 'data' / 'processed' / 'IS' / 'item_meta.parquet')
train = pd.read_parquet(REPO / 'data' / 'processed' / 'IS' / 'train.parquet',
                        columns=['item_idx'])
# item_meta 的行顺序即 item_idx 顺序（0..25847）——先验证
print('item_meta 行数', len(meta), flush=True)

def build_text(row):
    parts = []
    for col in ('title', 'brand', 'category'):
        v = row.get(col)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    feats = row.get('features')
    if isinstance(feats, list):
        parts.extend(str(x).strip() for x in feats[:8] if str(x).strip())
    elif isinstance(feats, str) and feats.strip():
        parts.append(feats.strip()[:400])
    return ' | '.join(parts)[:1000]

texts = [build_text(meta.iloc[i]) for i in range(len(meta))]
print('样例:', texts[0][:150], flush=True)
empty = sum(1 for t in texts if len(t) < 10)
print(f'空/极短文本: {empty}', flush=True)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').to(dev).eval()
print('device', dev, flush=True)

embs = []
B = 256
with torch.no_grad():
    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
        out = model(**enc)
        # mean pooling + L2
        mask = enc['attention_mask'].unsqueeze(-1).float()
        e = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        embs.append(F.normalize(e, dim=-1).cpu().numpy())
        if (i // B) % 20 == 0:
            print(f'  {i}/{len(texts)}', flush=True)

E = np.vstack(embs).astype(np.float32)
print('emb', E.shape, flush=True)
np.save(OUT / 'item_text_emb.npy', E)

# ---------------------------------------------------------------- kNN
K = 10
import faiss
index = faiss.IndexFlatIP(E.shape[1])
index.add(E)
sim, nbr = index.search(E, K + 1)          # 含自身
print('knn shape', sim.shape, flush=True)

rows = np.repeat(np.arange(len(E)), K)
cols = nbr[:, 1:].ravel()
vals = sim[:, 1:].ravel()
keep = vals > 0                            # 只保留正相似

import scipy.sparse as sp
S = sp.coo_matrix((vals[keep], (rows[keep], cols[keep])),
                  shape=(len(E), len(E))).tocsr()
S = S.maximum(S.T)                         # 对称化
S.setdiag(0)
S.eliminate_zeros()
print(f'S nnz={S.nnz} 平均邻居={S.nnz / len(E):.2f}', flush=True)

sp.save_npz(OUT / 'item_knn_k10.npz', S)

# 覆盖统计
item_deg = np.bincount(train.item_idx.to_numpy(), minlength=len(E))
long_tail = item_deg < 10
nbr_count = np.diff(S.indptr)
stats = {
    'n_items': int(len(E)),
    'k': K,
    'avg_neighbors': float(nbr_count.mean()),
    'items_with_zero_neighbors': int((nbr_count == 0).sum()),
    'long_tail_items': int(long_tail.sum()),
    'long_tail_with_neighbors': int((nbr_count[long_tail] > 0).sum()),
    'long_tail_coverage': float((nbr_count[long_tail] > 0).mean()),
    'mean_similarity': float(S.data.mean()),
}
print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
(OUT / 'knn_stats.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))
print('-> ', OUT)