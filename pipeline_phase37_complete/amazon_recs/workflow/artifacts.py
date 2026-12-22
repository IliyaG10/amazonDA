"""File contracts shared by the CLI stages. All paths are inside RUN_DIR."""
import json
import os
from pathlib import Path

ROOT = Path('parquet')
EMB = ROOT / 'emb'
CATALOGUE = EMB / 'catalogue.parquet'
INDEX = EMB / 'ready.json'
ARRAYS = ('dataset_ids.npy', 'dataset_emb.npy', 'dataset_pca.npy')
MODELS = {'c': ROOT / 'modelc_final.joblib', 'c2': ROOT / 'modelc2_hard.joblib',
          'd': ROOT / 'modeld_same.joblib', 'e': ROOT / 'modele_partner.joblib',
          'mp': ROOT / 'modelmp_validation.joblib', 'linear': ROOT / 'modality_controls.joblib'}


def positive(key, default, maximum=None):
    n = int(os.getenv(key, default))
    if n < 1 or (maximum is not None and n > maximum):
        raise ValueError(f'{key} must be positive' + (f' and <= {maximum}' if maximum else ''))
    return n


def stamp(path):
    s = path.stat()
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def training_inputs():
    manifest = ROOT / 'build.json'
    if not manifest.exists():
        raise FileNotFoundError('Missing build manifest. Run make data in a fresh RUN_DIR.')
    state = json.loads(manifest.read_text(encoding='utf-8'))
    inputs = {}
    for name in ('items_split', 'meta_clean', 'item_features', 'cutoffs', 'sessions_train',
                 'reviews_clean', 'pairs_train'):
        path = ROOT / (name + '.parquet')
        if path.name not in state['done'] or not path.exists() or stamp(path) != state['done'][path.name]:
            raise RuntimeError(f'{path} missing or changed. Check RUN_DIR and make data.')
        inputs[name] = stamp(path)
    return dict(inputs=inputs, policy=state['pair_policy'], version=2)


def check_embeddings():
    if not INDEX.is_file():
        raise FileNotFoundError('No finished catalogue. Run make data or make embed.')
    state = json.loads(INDEX.read_text(encoding='utf-8'))
    if state['build'] != training_inputs():
        raise RuntimeError('Embedding inputs changed. Use a fresh RUN_DIR.')
    for p in [CATALOGUE, *(EMB / name for name in ARRAYS)]:
        if not p.is_file() or state['files'].get(p.name) != stamp(p):
            raise RuntimeError(f'Incomplete or modified catalogue: {p}. Use a fresh RUN_DIR.')
    return state


def model_stamp(path):
    import sklearn
    meta = dict(index=stamp(INDEX), model=stamp(path), sklearn=sklearn.__version__)
    if path in (MODELS['e'], MODELS['mp']):
        import lightgbm
        meta['lightgbm'] = lightgbm.__version__
    return meta


def save_model(path, model):
    """Preserve the original joblib format. CLI additionally checks a sidecar."""
    import joblib
    from amazon_recs.data.convert import write_json
    path = Path(path)
    temp = path.with_suffix('.partial')
    joblib.dump(model, temp)
    temp.replace(path)
    if INDEX.exists():
        write_json(path.with_suffix('.json'), model_stamp(path))


def check_models(names, cross):
    for name in names:
        key = cross if name == 'cross' else 'd'
        path = MODELS[key]
        meta = path.with_suffix('.json')
        command = f'make train-{key}' if key in ('c2', 'e') else f'make train TASK={name}'
        if key == 'mp':
            command = 'make phase36'
        if not path.is_file() or not meta.is_file():
            raise FileNotFoundError(f'Missing saved model {key.upper()}. Run {command} in this RUN_DIR.')
        if json.loads(meta.read_text(encoding='utf-8')) != model_stamp(path):
            raise RuntimeError(f'{path} does not match the catalogue or library versions. Run {command}.')


def load_suggester(env, graph, name, cross):
    import joblib
    from amazon_recs.models.suggest import Suggester
    key = cross if name == 'cross' else 'd'
    model = joblib.load(MODELS[key])  # load only experiments that you created and trust
    if key == 'e':
        from amazon_recs.models.partner import PartnerSuggester
        return PartnerSuggester(env, graph, model)
    if key == 'mp':
        from amazon_recs.models.matched import MatchedSuggester
        return MatchedSuggester(env, graph, model)
    if key == 'c2':
        from amazon_recs.models.hard_ranker import HardSuggester
        return HardSuggester(env, graph, model)
    return Suggester(env, graph, model['full'] if key == 'd' else model, same=key == 'd')


def status(run):
    paths = [ROOT / 'build.json', ROOT / 'items_split.parquet', ROOT / 'pair_dataset.parquet',
             CATALOGUE, INDEX, *MODELS.values(), *sorted(p.relative_to(run) for p in run.glob('reports/test_*.csv'))]
    for path in paths:
        p = run / path
        print(f'{p.stat().st_size:>14,} B  {path}' if p.is_file() else f'         missing  {path}')
