"""Local MiniLM loader and optional legacy embedding/visualisation helpers."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


class Embedding:

    def __init__(self, out_dir, con, seed=42):
        self.con = con
        self.out_dir = out_dir
        self.seed = seed

    def _load_model(self):
        """Open a local model only. The CLI has a separate download action."""
        path = Path(os.getenv('MODEL_DIR', 'models/all-MiniLM-L6-v2'))
        if not (path / 'config.json').is_file():
            raise FileNotFoundError(f'No MiniLM model in {path}. Set MODEL_DIR or run make download.')
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", device)
        model = SentenceTransformer(
            str(path),
            device=device,
            local_files_only=True
        )
        model.max_seq_length = 128
        if device == "cuda":
            model.half()  # fp16: faster, less VRAM
        return model

    def embed_items(self, limit=None, batch_size=256, chunk=20000):
        """Embeds ALL items of item_features.parquet from scratch."""
        src = f"'{self.out_dir}/item_features.parquet'"
        n = self.con.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
        if limit:
            n = min(n, limit)
        print(f"items to embed: {n:,}")

        model = self._load_model()

        os.makedirs(f"{self.out_dir}/emb", exist_ok=True)
        emb = np.lib.format.open_memmap(
            f"{self.out_dir}/emb/item_emb.npy", mode="w+",
            dtype=np.float16, shape=(n, 384))

        res = self.con.execute(f"""
            SELECT parent_asin, item_text FROM {src}
            ORDER BY parent_asin {f'LIMIT {limit}' if limit else ''}
        """)
        ids, i = [], 0
        while True:
            rows = res.fetchmany(chunk)
            if not rows:
                break
            ids.extend(r[0] for r in rows)
            vec = model.encode([r[1] for r in rows], batch_size=batch_size,
                               normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            emb[i:i + len(rows)] = vec.astype(np.float16)
            i += len(rows)
            print(f"embedded {i:,}/{n:,}")
        emb.flush()
        np.save(f"{self.out_dir}/emb/item_ids.npy", np.array(ids))

    def embed_missing(self, batch_size=256, chunk=20000):
        """Reuse the Phase 2 embeddings. Item text does not change over time,
        so only items that are in item_features.parquet but NOT yet embedded
        are encoded, then appended. Always look vectors up by id, never by position."""
        d = f"{self.out_dir}/emb"
        old_ids = np.load(f"{d}/item_ids.npy", allow_pickle=True)
        old_emb = np.load(f"{d}/item_emb.npy", mmap_mode="r")
        have = set(old_ids.tolist())

        rows_all = self.con.execute(f"""
            SELECT parent_asin, item_text
            FROM '{self.out_dir}/item_features.parquet'
            ORDER BY parent_asin
        """).fetchall()
        todo = [r for r in rows_all if r[0] not in have]
        print(f"already embedded: {len(have):,} | missing: {len(todo):,}")
        if not todo:
            return

        model = self._load_model()
        n_old, n_new = len(old_ids), len(todo)
        new_emb = np.lib.format.open_memmap(
            f"{d}/item_emb_new.npy", mode="w+",
            dtype=np.float16, shape=(n_old + n_new, 384))
        for s in range(0, n_old, 200000):          # copy old vectors in blocks
            new_emb[s:s + 200000] = old_emb[s:s + 200000]
        for s in range(0, n_new, chunk):
            part = todo[s:s + chunk]
            vec = model.encode([r[1] for r in part], batch_size=batch_size,
                               normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            new_emb[n_old + s:n_old + s + len(part)] = vec.astype(np.float16)
            print(f"embedded {s + len(part):,}/{n_new:,}")
        new_emb.flush()
        del new_emb, old_emb
        new_ids = np.array(list(old_ids) + [r[0] for r in todo])
        os.replace(f"{d}/item_emb_new.npy", f"{d}/item_emb.npy")
        np.save(f"{d}/item_ids.npy", new_ids)

    def embed_dataset_items(self, batch_size=256, chunk=20000):
        """Phase 3: embed ONLY the items that appear in pair_dataset.parquet.
        Writes emb/dataset_emb.npy (float16, normalized) and emb/dataset_ids.npy."""
        D = f"'{self.out_dir}/pair_dataset.parquet'"
        where = f"""
            FROM '{self.out_dir}/item_features.parquet' f
            WHERE f.parent_asin IN (SELECT item_a FROM {D} UNION SELECT item_b FROM {D})
        """
        n = self.con.execute(f"SELECT COUNT(*) {where}").fetchone()[0]
        print(f"dataset items to embed: {n:,}")
        model = self._load_model()

        os.makedirs(f"{self.out_dir}/emb", exist_ok=True)
        emb = np.lib.format.open_memmap(
            f"{self.out_dir}/emb/dataset_emb.npy", mode="w+",
            dtype=np.float16, shape=(n, 384))
        res = self.con.execute(
            f"SELECT f.parent_asin, f.item_text {where} ORDER BY f.parent_asin")
        ids, i = [], 0
        while True:
            rows = res.fetchmany(chunk)
            if not rows:
                break
            ids.extend(r[0] for r in rows)
            vec = model.encode([r[1] for r in rows], batch_size=batch_size,
                               normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            emb[i:i + len(rows)] = vec.astype(np.float16)
            i += len(rows)
            print(f"embedded {i:,}/{n:,}")
        emb.flush()
        np.save(f"{self.out_dir}/emb/dataset_ids.npy", np.array(ids))

    def pca_plot(self, sample=50000, top_cats=8):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        emb = np.load(f"{self.out_dir}/emb/item_emb.npy", mmap_mode="r")
        ids = np.load(f"{self.out_dir}/emb/item_ids.npy", allow_pickle=True)
        rng = np.random.default_rng(self.seed)
        idx = np.sort(rng.choice(len(ids), size=min(sample, len(ids)), replace=False))
        X = np.asarray(emb[idx], dtype=np.float32)

        cat = self.con.execute(f"""
            SELECT parent_asin, main_category
            FROM '{self.out_dir}/meta_clean.parquet'
        """).df().drop_duplicates("parent_asin").set_index("parent_asin")["main_category"]
        labels = cat.reindex(ids[idx]).fillna("Unknown").values
        top = pd.Series(labels).value_counts().head(top_cats).index
        labels = np.where(np.isin(labels, top), labels, "Other")

        os.makedirs("reports", exist_ok=True)
        # (a) how many components are needed
        full = PCA(n_components=100, random_state=self.seed).fit(X)
        cum = full.explained_variance_ratio_.cumsum()
        plt.figure(figsize=(6, 4))
        plt.plot(range(1, 101), cum)
        plt.xlabel("components")
        plt.ylabel("cumulative explained variance")
        plt.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig("reports/pca_variance.png", dpi=150)
        plt.close()
        for k in (2, 10, 50, 100):
            print(f"{k} components explain {cum[k - 1]:.1%} of variance")

        # (b) 2D scatter colored by category
        Z = PCA(n_components=2, random_state=self.seed).fit_transform(X)
        plt.figure(figsize=(9, 7))
        for c in sorted(set(labels)):
            m = labels == c
            plt.scatter(Z[m, 0], Z[m, 1], s=2, alpha=.4, label=c)
        plt.legend(markerscale=6, fontsize=8)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.tight_layout()
        plt.savefig("reports/pca_2d.png", dpi=150)
        plt.close()

    def embed(self):
        if os.path.exists(f"{self.out_dir}/emb/item_emb.npy"):
            self.embed_missing()      # reuse Phase 2 vectors, add only new items
        else:
            self.embed_items()
        self.pca_plot()
