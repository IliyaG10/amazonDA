"""Product lookup only needs DuckDB; recommendations require a saved ranker."""
import os
import re
import sys

from amazon_recs.data.convert import connect
from .artifacts import CATALOGUE, load_suggester, positive


def matches(con, text, limit):
    # Literal substrings, not LIKE or regex supplied by the user. Tokens may be
    # separated by other words, e.g. 'ThinkPad laptop T14' vs 'ThinkPad T14'.
    words = list(dict.fromkeys(re.findall(r'[^\W_]+', text.lower())))
    if not words or len(words) > 24:
        raise ValueError('Enter a title, model number or parent ASIN (1–24 words).')
    terms = ' AND '.join('contains(searchable, ?)' for _ in words)
    return con.execute(f"""
        SELECT parent_asin, cat, title, subtitle FROM '{CATALOGUE}'
        WHERE lower(parent_asin) = ? OR ({terms})
        ORDER BY (lower(parent_asin) = ?) DESC, (lower(title) = ?) DESC,
                 contains(lower(title), ?) DESC, contains(searchable, ?) DESC,
                 popularity DESC, parent_asin LIMIT ?
    """, [text.lower(), *words, *([text.lower()] * 4), limit]).fetchall()


def select_product(text, *, direct=False, search_only=False):
    text = text.strip()
    if not text:
        if sys.stdin.isatty():
            text = input('Parent ASIN: ' if direct else 'Product title or model: ').strip()
        if not text:
            raise ValueError('Supply ASIN=... for suggest or Q="product name" for search/find.')
    with connect() as con:
        if direct:
            row = con.execute(f"SELECT parent_asin FROM '{CATALOGUE}' WHERE lower(parent_asin) = ?",
                              [text.lower()]).fetchone()
            if not row:
                raise ValueError(f'Unknown parent ASIN: {text}. Try make search Q="...".')
            return row[0]
        rows = matches(con, text, positive('MATCHES', 10, 100))
    if not rows:
        print('No catalogue matches. Try fewer words or check the category/review filters.')
        return None
    for i, (asin, cat, title, subtitle) in enumerate(rows, 1):
        name = ' '.join(title.split())[:140]
        extra = ' — ' + ' '.join(subtitle.split())[:90] if subtitle and subtitle != title else ''
        print(f'{i:2}. {asin}  [{cat}] {name}{extra}')
    if search_only:
        return None
    pick = os.getenv('PICK', '').strip()
    if not pick and (len(rows) == 1 or rows[0][0].lower() == text.lower()):
        pick = '1'
    if not pick:
        if not sys.stdin.isatty():
            raise ValueError('Multiple matches: set PICK=1 (or another row number) or use make suggest ASIN=...')
        pick = input('Select a match [1], or q to quit: ').strip() or '1'
    if pick.lower() == 'q':
        return None
    if not pick.isdecimal() or not 1 <= int(pick) <= len(rows):
        raise ValueError(f'PICK must be between 1 and {len(rows)}.')
    return rows[int(pick) - 1][0]


def recommend(env, names, cross, asin):
    # MP is validation-only even when the standard lookup default is 'latest'.
    snapshot = 'val' if cross == 'mp' else os.environ.get('SNAPSHOT', 'latest')
    if snapshot not in ('latest', 'test', 'val'):
        raise ValueError('SNAPSHOT must be latest, test or val.')
    k = positive('K', 5, 100)
    graph = env.snapshot(snapshot)
    print(f'\nSelected {asin} | snapshot: {snapshot} | scores are for ranking, not purchase probabilities.')
    for name in names:
        sug = load_suggester(env, graph, name, cross)
        label = f'Cross-category recommendations ({cross.upper()})' if name == 'cross' else 'Similar items (D, same category)'
        print(f'\n{label}')
        frame = sug.suggest(asin, k)
        if frame.empty:
            print('No eligible candidates after filtering.')
        for row in frame.itertuples():
            print(f'{row.rank:2}. {row.asin}  [{row.category}] {" ".join(row.title.split())}'
                  f'  | score={row.score:.3f} | {row.found_by}')
