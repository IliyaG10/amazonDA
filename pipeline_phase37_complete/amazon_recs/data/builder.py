"""Resumable Phase 3 build. Each working directory represents one experiment."""
import json
from pathlib import Path

from .convert import Converter, write_json, signature
from .cleaner import Cleaner
from .feature_builder import FeatureBuilder

STAGES = ('convert', 'clean', 'features', 'pairs', 'split', 'dataset')


class Builder:
    def __init__(self, raw_dir=None, seed=42, memory_limit=None, threads=None, *,
                 cutoffs=None, min_reviews=5, min_cat_items=1000,
                 text_mode='enriched', pair_policy='baseline', **options):
        if min_reviews < 1 or min_cat_items < 1:
            raise ValueError('Minimum review and category counts must be positive')
        if pair_policy not in ('baseline', 'confidence') or text_mode not in ('baseline', 'enriched'):
            raise ValueError('Invalid pair policy or text mode')
        self.converter = Converter(raw_dir, seed, memory_limit, threads, **options)
        self.seed = seed
        self.con, self.out_dir, self.rev_dir, self.meta_dir = self.converter.protector_loc()
        self.cleaner = Cleaner(self.con, self.meta_dir, self.rev_dir, self.out_dir, text_mode=text_mode)
        self.feature_builder = FeatureBuilder(self.con, self.meta_dir, self.out_dir)
        self.root = Path(self.out_dir)
        self.manifest = self.root / 'build.json'
        self.config = dict(version=2, sources=self.converter.sources, converter=self.converter.settings,
                           seed=seed, cutoffs=list(cutoffs) if cutoffs is not None else None,
                           min_reviews=min_reviews, min_cat_items=min_cat_items,
                           text_mode=text_mode, pair_policy=pair_policy)

    def _start(self):
        self.converter.make_file()
        if self.manifest.exists():
            self.state = json.loads(self.manifest.read_text(encoding='utf-8'))
            if {k: v for k, v in self.state.items() if k != 'done'} != self.config:
                raise ValueError('Inputs or build settings changed. Use a fresh working directory '
                                 'with the same --cache-dir. Existing run left intact.')
            for name, info in self.state['done'].items():
                p = self.root / name
                if not p.is_file() or self._stamp(p) != info:
                    raise ValueError(f'{p} changed or is missing. Start a fresh run to avoid stale features.')
        else:
            if any(self.root.iterdir()) or any(Path('reports').iterdir()):
                raise ValueError('Existing untracked parquet/ or reports/. Start in a fresh working directory.')
            self.state = dict(self.config, done={})
            write_json(self.manifest, self.state)

    @staticmethod
    def _stamp(path):
        stat = signature(path)
        return {k: stat[k] for k in ('size', 'mtime_ns')}

    def _step(self, stem, action, *args, **kwargs):
        name = stem + '.parquet'
        if name in self.state['done']:
            print('reuse', name, flush=True)
            return
        print('build', name, flush=True)
        path = self.root / name
        # Interrupted COPY may have left a nonempty file; only the manifest
        # (written AFTER a successful read of its footer) marks completion.
        path.unlink(missing_ok=True)
        action(*args, **kwargs)
        rows = self.con.execute('SELECT count(*) FROM read_parquet(?)', [str(path)]).fetchone()[0]
        print(f'{name}: {rows:,} rows', flush=True)
        self.state['done'][name] = self._stamp(path)
        write_json(self.manifest, self.state)

    def report(self):
        print(self.con.execute(f"""
            SELECT main_category, COUNT(*) AS items,
                   ROUND(AVG(has_price::INT), 2) AS share_with_price,
                   COUNT(subtitle) AS with_subtitle, COUNT(product_type) AS with_type
            FROM '{self.out_dir}/item_features.parquet'
            GROUP BY main_category ORDER BY items DESC LIMIT 50
        """).df().to_string(index=False))

    def build(self, stop_after='pairs'):
        if stop_after not in STAGES:
            raise ValueError(stop_after)
        self._start()
        self.converter.parquet_converter()
        if stop_after == 'convert':
            return
        self._step('cutoffs', self.cleaner.compute_cutoffs, fixed=self.config['cutoffs'])
        self._step('reviews_clean', self.cleaner.clean_reviews)
        self._step('meta_clean', self.cleaner.clean_meta)
        if stop_after == 'clean':
            return
        fb = self.feature_builder
        self._step('item_features', fb.build_features, self.config['min_reviews'])
        self.report()
        if stop_after == 'features':
            return
        for period, min_s in (('train', 3), ('val', 2), ('test', 2)):
            self._step('sessions_' + period, fb.build_sessions, period)
            self._step('pairs_' + period, fb.build_pairs, period, min_sessions=min_s)
        self._step('pairs_filtered', fb.filter_pairs)
        if stop_after == 'pairs':
            return
        from .split import Splitter
        sp = Splitter(self.con, self.out_dir, seed=self.seed, min_cat_items=self.config['min_cat_items'])
        self._step('items_split', sp.build_items, return_frame=False)
        periods_ok = sp.time_proof()
        if stop_after == 'split':
            return
        if not periods_ok:
            raise ValueError('Need three populated, disjoint time periods for training and evaluation.')
        count = self.con.execute("SELECT COUNT(DISTINCT cat) FROM 'parquet/items_split.parquet' "
                                 "WHERE cat <> 'Other'").fetchone()[0]
        if count < 2:
            raise ValueError('Cross-category labels need at least two eligible categories. '
                             'Check main_category, --min-cat-items, and review overlap. '
                             'For a single-category sample use --stop-after split.')
        from .labels import LabelBuilder
        self._step('pair_dataset', lambda: LabelBuilder(self.con, self.out_dir, seed=self.seed).build())

    def builder_var(self):
        return self.con, self.seed, self.out_dir
