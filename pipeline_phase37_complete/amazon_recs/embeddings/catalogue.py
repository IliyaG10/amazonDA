"""Build a searchable training-period catalogue, checkpoint vectors, then fit PCA."""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from amazon_recs.data.convert import connect, write_json
from amazon_recs.workflow.artifacts import (ARRAYS, CATALOGUE, EMB, INDEX, check_embeddings,
                                positive, stamp, training_inputs)

CHUNK = 4096
DIM = 384
PROGRESS = EMB / 'progress.json'


def encoder_spec():
    name = os.getenv('ENCODER', 'minilm')
    if name == 'hash':
        return {'name': name, 'dim': DIM}
    if name != 'minilm':
        raise ValueError('Use ENCODER=minilm or ENCODER=hash (smoke tests only).')
    folder = Path(os.getenv('MODEL_DIR', 'models/all-MiniLM-L6-v2'))
    if not (folder / 'config.json').exists():
        raise FileNotFoundError(f'MiniLM missing in {folder}. Run make download or set MODEL_DIR, then make embed.')
    files = {str(p.relative_to(folder)): stamp(p) for p in folder.rglob('*')
             if p.is_file() and '.cache' not in p.parts and p.suffix in {'.json', '.txt', '.safetensors', '.bin'}}
    return {'name': name, 'dim': DIM, 'files': files}


def encoder(con, name):
    if name == 'hash':
        from sklearn.feature_extraction.text import HashingVectorizer
        print('Offline hash encoder for smoke testing only; not MiniLM.')
        vectorizer = HashingVectorizer(n_features=DIM, analyzer='char_wb', ngram_range=(3, 5), dtype=np.float32)
        return lambda texts: vectorizer.transform(texts).toarray()
    from .minilm import Embedding
    model = Embedding('parquet', con)._load_model()
    if model.get_sentence_embedding_dimension() != DIM:
        raise ValueError('Expected all-MiniLM-L6-v2 (384 dimensions).')
    batch = positive('BATCH_SIZE', 128)
    return lambda texts: model.encode(texts, batch_size=batch, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)


def catalogue(con):
    # Membership depends only on training reviews and metadata, not future pair endpoints.
    tmp = CATALOGUE.with_suffix('.partial')
    con.execute(f"""COPY (
        SELECT row_number() OVER (ORDER BY i.parent_asin) - 1 AS rid,
               i.parent_asin, i.cat, i.holdout, i.ntitle, i.initial, m.title, m.subtitle, m.product_type,
               lower(concat_ws(' ', m.title, m.subtitle)) AS searchable,
               f.log_reviews AS popularity, f.item_text
        FROM 'parquet/items_split.parquet' i
        JOIN 'parquet/meta_clean.parquet' m USING (parent_asin)
        JOIN 'parquet/item_features.parquet' f USING (parent_asin)
        WHERE i.cat <> 'Other' ORDER BY rid
    ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)""")
    tmp.replace(CATALOGUE)


def vectors(con, config):
    if PROGRESS.exists():
        state = json.loads(PROGRESS.read_text(encoding='utf-8'))
        if state['config'] != config:
            raise RuntimeError('Interrupted embedding has different inputs. Use another RUN_DIR.')
        if stamp(CATALOGUE) != state['catalogue']:
            raise RuntimeError('Catalogue modified during embedding. Use another RUN_DIR.')
    else:
        catalogue(con)
        state = dict(config=config, catalogue=stamp(CATALOGUE), completed=0)
    start = state['completed']
    n, width = con.execute(f"SELECT count(*), max(length(parent_asin)) FROM '{CATALOGUE}'").fetchone()
    if not n:
        raise ValueError('Empty catalogue: check MIN_REVIEWS and MIN_CAT_ITEMS.')
    print(f'Catalogue: {n:,} products; reusing {start:,} vectors')
    mode = 'r+' if start else 'w+'
    ids = np.lib.format.open_memmap(EMB / ARRAYS[0], mode=mode, dtype=f'<U{width}', shape=(n,))
    emb = np.lib.format.open_memmap(EMB / ARRAYS[1], mode=mode, dtype=np.float16, shape=(n, DIM))
    if start < n:
        encode = encoder(con, config['encoder']['name'])
        cur = con.execute(f"SELECT parent_asin,item_text FROM '{CATALOGUE}' WHERE rid >= ? ORDER BY rid", [start])
        while start < n:
            rows = cur.fetchmany(CHUNK)
            if not rows:
                raise RuntimeError('Unexpected end of catalogue.')
            end = start + len(rows)
            ids[start:end] = [r[0] for r in rows]
            emb[start:end] = encode([r[1] for r in rows])
            if not np.isfinite(emb[start:end]).all():
                raise ValueError('Encoder produced non-finite values.')
            ids.flush()
            emb.flush()
            state['completed'] = start = end
            write_json(PROGRESS, state)
            print(f'Embedded {end:,}/{n:,}')
    return emb


def project(con, emb):
    # A bounded uniform sample of training items; item holdouts are transform-only.
    ix = con.execute(f"SELECT rid FROM '{CATALOGUE}' WHERE initial AND NOT holdout "
                     "ORDER BY hash(parent_asin), rid LIMIT 50000").fetchnumpy()['rid']
    if len(ix) < 2:
        raise ValueError('Need at least two non-holdout items to fit PCA.')
    k = min(64, len(ix) - 1)
    pca = PCA(n_components=k, random_state=42).fit(np.asarray(emb[np.sort(ix)], dtype=np.float32))
    out = np.lib.format.open_memmap(EMB / ARRAYS[2], mode='w+', dtype=np.float32, shape=(len(emb), k))
    for i in range(0, len(emb), CHUNK):
        out[i:i+CHUNK] = pca.transform(np.asarray(emb[i:i+CHUNK], dtype=np.float32))
    out.flush()
    print(f'PCA: {k} components fitted on {len(ix):,} training items')


def main():
    config = dict(build=training_inputs(), encoder=encoder_spec())
    if INDEX.exists():
        state = check_embeddings()
        if state['encoder'] != config['encoder']:
            raise RuntimeError('Encoder changed. Use another RUN_DIR to protect saved models.')
        print('Reusing catalogue, embeddings and PCA.')
        return
    EMB.mkdir(exist_ok=True)
    with connect() as con:
        emb = vectors(con, config)
        project(con, emb)
    files = {p.name: stamp(p) for p in [CATALOGUE, *(EMB / name for name in ARRAYS)]}
    write_json(INDEX, dict(**config, files=files, rows=len(emb)))
    PROGRESS.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
