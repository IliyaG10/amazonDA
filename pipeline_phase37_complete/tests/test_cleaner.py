"""Regression test for an interrupted build, duplicate keys and temporal cutoffs.

Run `python -m unittest discover -s tests -p test_cleaner.py` from the project root.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from amazon_recs.data.builder import Builder


class CleaningTest(unittest.TestCase):
    def test_resume_and_preserve_records(self):
        with tempfile.TemporaryDirectory() as temp:
            original = Path.cwd()
            try:
                os.chdir(temp)
                self.check_run()
            finally:
                os.chdir(original)

    def check_run(self):
        raw = Path('raw')
        raw.mkdir()

        def write(name, rows):
            (raw / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))

        item = dict(parent_asin='P', title='Original', description=['notes'])
        write('meta_a.jsonl', [item, dict(item, title='', parent_asin='bad')])
        write('meta_b.jsonl', [dict(item, title='Chosen', main_category='Office',
                                    subtitle='Desk', images=[{'url': 'test'}])])
        review = dict(user_id='U', parent_asin='P', timestamp=100, verified_purchase=False,
                      rating=3, text='first', helpful_vote=1)
        write('a.jsonl', [review, dict(review, user_id='V', timestamp=199),
                          dict(review, user_id='W', timestamp=200), dict(review, text='  ', timestamp=10)])
        write('b.jsonl', [dict(review, verified_purchase=True, text='winner', subtitle='note'),
                          dict(review, verified_purchase=None, text='unknown'),
                          dict(review, user_id='V', timestamp=210, verified_purchase=True),
                          dict(review, user_id='Z', timestamp=99), dict(review, user_id=' ', timestamp=42)])

        def build(threads):
            return Builder(raw_dir=raw, threads=threads, buckets=2, cutoffs=(100, 200), memory_limit='256MB')

        pq = Path('parquet')
        first = build(2)
        try:
            with patch.object(first.cleaner, 'clean_reviews', side_effect=RuntimeError('interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    first.build('clean')
        finally:
            first.con.close()
        saved = [*Path('raw_cache').rglob('*.parquet'), pq / 'cutoffs.parquet']
        self.assertGreater(len(saved), 1)
        stamps = {path: path.stat().st_mtime_ns for path in saved}
        work = pq / '_dedup'
        (work / 'pending').mkdir(parents=True)
        (work / 'pending' / 'invalid.parquet').write_bytes(b'partial')
        (work / 'part_0.partial').write_bytes(b'partial')
        second = build(1)
        try:
            second.build('clean')
            self.assertEqual(stamps, {path: path.stat().st_mtime_ns for path in saved})
            con = second.con
            self.assertEqual(con.execute("""SELECT user_id, timestamp, text, subtitle, period
                FROM 'parquet/reviews_clean.parquet' ORDER BY user_id""").fetchall(), [
                ('U', 100, 'winner', 'note', 'val'), ('V', 199, 'first', None, 'val'),
                ('W', 200, 'first', None, 'test'), ('Z', 99, 'first', None, 'train')])
            self.assertEqual(con.execute("""SELECT title, subtitle, images, main_category
                FROM 'parquet/meta_clean.parquet'""").fetchall(), [
                ('Chosen', 'Desk', '[{"url":"test"}]', 'Office')])
            self.assertFalse(work.exists())
            self.assertFalse((pq / '_dedup_meta').exists())
        finally:
            second.con.close()
