"""Run a single recommendation workflow action in an isolated experiment."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

from .workflow.artifacts import check_embeddings, check_models, status

BUILD_ACTIONS = ('split', 'prepare', 'data')
LOOKUP_ACTIONS = ('search', 'find', 'suggest')
ACTIONS = (*BUILD_ACTIONS, 'embed', 'train', 'train-c2', 'train-e', 'phase36', 'phase37', 'test', 'compare', *LOOKUP_ACTIONS, 'status')


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=ACTIONS)
    parser.add_argument('text', nargs='*', help='Title for search/find or parent ASIN for suggest')
    parser.add_argument('--run-dir', type=Path, default=os.getenv('RUN_DIR', 'runs/main'),
                        help='Experiment folder (default: RUN_DIR or runs/main)')
    args = parser.parse_intermixed_args(argv)
    if args.text and args.action not in LOOKUP_ACTIONS:
        parser.error('Only search, find and suggest take a product argument.')
    return args


@contextmanager
def experiment(run):
    """Resolve external paths before entering the run. Restore them on exit."""
    previous = Path.cwd()
    defaults = {'RAW_DIR': 'amazon_raw', 'CACHE_DIR': 'raw_cache',
                'MODEL_DIR': 'models/all-MiniLM-L6-v2', 'AMAZON_TEMP': '', 'CUTOFFS_FROM': '',
                'PHASE37_OUT': 'reports/phase37'}
    original = {key: os.environ.get(key) for key in defaults}
    try:
        for key, default in defaults.items():
            value = original[key] or default
            if value:
                os.environ[key] = str(Path(value).expanduser().resolve())
        os.chdir(run)
        yield
    finally:
        os.chdir(previous)
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def prepare(action):
    """Translate the launcher settings to the data builder's public arguments."""
    from .data.prepare import main as build

    env = os.environ
    options = [
        '--raw-dir', env['RAW_DIR'], '--cache-dir', env['CACHE_DIR'],
        '--buckets', env.get('BUCKETS', '16'), '--min-reviews', env.get('MIN_REVIEWS', '5'),
        '--min-cat-items', env.get('MIN_CAT_ITEMS', '1000'),
        '--pair-policy', env.get('PAIR_POLICY', 'confidence'),
        '--text-mode', env.get('TEXT_MODE', 'enriched'),
        '--stop-after', 'split' if action == 'split' else 'dataset',
    ]
    if env.get('CUTOFFS_FROM') and env.get('CUTOFFS'):
        raise ValueError('Set either CUTOFFS_FROM or CUTOFFS, not both.')
    if env.get('CUTOFFS_FROM'):
        options.extend(['--cutoffs-from', env['CUTOFFS_FROM']])
    elif env.get('CUTOFFS'):
        options.extend(['--cutoffs', *env['CUTOFFS'].split()])
    if env.get('COMPACT') == '1':
        options.append('--compact')
    build(options)


def run_action(action, text):
    if action in BUILD_ACTIONS:
        prepare(action)
        if action != 'data':
            return
    if action in ('data', 'embed'):
        from .embeddings.catalogue import main as embed
        return embed()

    check_embeddings()
    if action in LOOKUP_ACTIONS:
        from .workflow.lookup import select_product
        direct = action == 'suggest'
        query = text or os.getenv('ASIN' if direct else 'Q', '')
        asin = select_product(query, direct=direct, search_only=action == 'search')
        if not asin:
            return

    task, cross = os.getenv('TASK', 'both'), os.getenv('CROSS', 'c')
    if cross == 'mp' and action not in (*LOOKUP_ACTIONS, 'phase36', 'phase37'):
        raise ValueError('MP is validation-only. Use phase36, phase37 or a lookup, not test or compare.')
    if task not in ('both', 'cross', 'same') or cross not in ('c', 'c2', 'e', 'mp'):
        raise ValueError('Use TASK=both|cross|same and CROSS=c|c2|e (mp for lookup only).')
    names = ['cross', 'same'] if task == 'both' else [task]
    if action in ('phase36', 'phase37'):
        for key in (('c', 'c2', 'mp') if action == 'phase37' else ('c', 'c2')):
            check_models(['cross'], key)
    elif action == 'train-c2':
        check_models(['cross'], 'c')
    elif action == 'compare':
        for key in ('c', 'c2', 'e'):
            check_models(['cross'], key)
    elif action not in ('train', 'train-e'):
        check_models(names, cross)

    if action == 'phase37':
        # Isolate DuckDB spill as well as reports from the read-only experiment.
        from .workflow.eligible_validation import phase37
        return phase37(Path(os.environ['PHASE37_OUT']))

    from .models.suggest import Env
    # Ranker training and lookup never open the combined sampled-label dataset.
    context = Env(pair_role=None)
    try:
        if action == 'phase36':
            from .workflow.matched_training import phase36
            phase36(context)
        elif action == 'train-e':
            from .workflow.partner_training import train_e
            train_e(context)
        elif action in ('train', 'train-c2'):
            from .workflow.training import train, train_c2
            if action == 'train':
                train(context, names)
            else:
                train_c2(context)
        elif action in ('test', 'compare'):
            from .workflow.evaluation import evaluate
            if action == 'compare':
                evaluate(context, ['cross'], ('c', 'c2', 'e'))
            else:
                evaluate(context, names, [cross])
        else:
            from .workflow.lookup import recommend
            recommend(context, names, cross, asin)
    finally:
        context.con.close()


def main(argv=None):
    args = parse_args(argv)
    run = args.run_dir.expanduser().resolve()
    print('Experiment:', run)
    if args.action == 'status':
        return status(run)
    try:
        if args.action in BUILD_ACTIONS:
            run.mkdir(parents=True, exist_ok=True)
        if not run.is_dir():
            raise FileNotFoundError('Experiment missing. Run make data first or check RUN_DIR.')
        with experiment(run):
            run_action(args.action, ' '.join(args.text))
    except ModuleNotFoundError as exc:
        raise SystemExit(f'{exc}. Activate your environment and run make setup.') from None
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f'Error: {exc}') from None
    except (KeyboardInterrupt, EOFError):
        raise SystemExit('Cancelled.') from None
