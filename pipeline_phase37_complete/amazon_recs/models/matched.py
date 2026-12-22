"""Phase 3.6: sampling within real C2 pools. Indices below are local to a pool."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from amazon_recs.workflow.artifacts import positive
from amazon_recs.workflow.retrieval import not_seen
from .hard_ranker import HardSuggester

BUDGET = 20
STRICT = np.log(2.0)
RELAXED = np.log(4.0)


class MatchedSuggester(HardSuggester):
    """Same features as C2. Only use the pre-validation graph for this experiment."""

    def score_block(self, X):
        return self.model.predict(X, num_threads=positive('AMAZON_THREADS', 2))

    def retrieve(self, Q, exclude=None):
        if exclude is None:
            from amazon_recs.workflow.evaluation import history_keys
            exclude = history_keys(self.env, self.G, 'val')
        return super().retrieve(Q, exclude=exclude)


@dataclass
class Pool:
    r: dict
    pos: np.ndarray
    neg: np.ndarray
    cat: np.ndarray
    pop: np.ndarray
    deg: np.ndarray

    @property
    def items(self):
        return self.r['cands']

    def matches(self, p, *, relax=False):
        """Prefer tight same-category count and degree matches, then shared sources."""
        n = self.neg
        dp = np.abs(self.pop[n] - self.pop[p])
        dd = np.abs(self.deg[n] - self.deg[p])
        gap = np.maximum(dp, dd)
        ok = ((self.cat[n] == self.cat[p]) & ((self.deg[n] == 0) == (self.deg[p] == 0))
              & (gap <= (RELAXED if relax else STRICT) + 1e-6))
        ix = np.flatnonzero(ok)
        src = self.r['src']
        disjoint = (src[n[ix]] & src[p]) == 0
        # The last key has highest priority. Resolve exact ties by catalogue id.
        order = np.lexsort((self.items[n[ix]], (dp + dd)[ix], disjoint, gap[ix] > STRICT + 1e-6))
        return n[ix[order]], gap[ix[order]]


def pool(env, graph, r, truth, forbidden):
    """Exclude weak observed links and holdouts from the unlabelled side only."""
    S, q, c = env.S, r['q'], r['cands']
    hit = np.isin(c, sorted(truth))
    ok = ~env.hold[c] & (S.catidx[c] >= 0) & (S.catidx[c] != S.catidx[q])
    ok &= (c != q) & (env.ntitle[c] != env.ntitle[q])
    neg = ok & ~hit & not_seen(S.key(q, c), forbidden)
    return Pool(r, np.flatnonzero(hit & ok), np.flatnonzero(neg), S.catidx[c],
                S.pop[c], np.log1p(graph.deg[env.node_of_row[c]]))


def sample(g, cos, rng, matched, counts):
    """Keep all retrieved positives. Allocate at most 20 distinct negatives per query."""
    chosen = {}

    def take(order, quota, tag):
        added = 0
        for i in order:
            if added >= quota:
                break
            if i not in chosen:
                chosen[i] = tag
                added += 1

    if matched:
        # Round-robin across positives, not just the most popular one. Exhaust
        # strict matches across the group before considering any relaxed match.
        queues = []
        for p in rng.permutation(g.pos):
            ix, gap = g.matches(p, relax=True)
            queues.append((ix, gap))
        for tight, tag in ((True, 'strict'), (False, 'relaxed')):
            pending = [iter(ix[(gap <= STRICT + 1e-6) == tight]) for ix, gap in queues]
            while pending and len(chosen) < BUDGET // 2:
                more = []
                for it in pending:
                    i = next((i for i in it if i not in chosen), None)
                    if i is not None:
                        chosen[i] = tag
                        more.append(it)
                    if len(chosen) == BUDGET // 2:
                        break
                pending = more

    # Unmatched control uses the same relative 40/40/20 mix on all 20 slots.
    hard = 4 if matched else 8
    n, graph = g.neg, g.r['g']
    take(n[np.argsort(-cos[n], kind='stable')], hard, 'semantic')
    gn = n[graph[n] > 0]
    take(gn[np.argsort(-graph[gn], kind='stable')], hard, 'graph')
    random_order = rng.permutation(n)
    take(random_order, hard // 2, 'random')
    take(random_order, BUDGET - len(chosen), 'backfill')
    counts.update(chosen.values())
    return np.r_[g.pos, np.array(list(chosen), dtype=np.int64)]


def reciprocal(groups, seed):
    """Greedy disjoint pairs of groups with naturally retrieved, eligible crosses.

    For (a,x+) and (b,y+), require (a,y?) AND (b,x?) to be in their own
    unlabelled sets. Return (group, positive index, negative index) twice.
    No looking across time windows, no injecting missing products.
    """
    owners = defaultdict(list)
    eligible = []
    for i, g in enumerate(groups):
        for p in g.pos:
            owners[int(g.items[p])].append((i, p))
        eligible.append({int(g.items[n]): n for n in g.neg})
    used = set()
    for i in np.random.default_rng(seed).permutation(len(groups)):
        if i in used:
            continue
        g = groups[i]
        best = None
        for y, n in eligible[i].items():
            for j, other_p in owners.get(y, ()):
                if j == i or j in used:
                    continue
                other = groups[j]
                for p in g.pos:
                    x = int(g.items[p])
                    other_n = eligible[j].get(x)
                    if other_n is None or len({g.r['q'], other.r['q'], x, y}) != 4:
                        continue
                    gap = abs(g.pop[n] - g.pop[p]) + abs(g.deg[n] - g.deg[p])
                    # Prefer comparable alternatives, but an eligible reciprocal
                    # pair across categories is also useful. Not a matched slot.
                    key = (g.cat[n] != g.cat[p], gap, j, p, n, other_p, other_n)
                    if best is None or key < best:
                        best = key
        if best is not None:
            _, _, j, p, n, other_p, other_n = best
            used.update((i, j))
            yield (int(i), int(p), int(n)), (j, int(other_p), int(other_n))


def selections(groups, S, seed):
    """Same query cohort and row budgets for both samplers, plus paired constraints."""
    counts = {'ordinary': Counter(), 'matched': Counter()}
    selected = []
    for g in groups:
        # As in C2, compute similarity over the original full retrieval output.
        cos = S.E[g.items] @ S.E[g.r['q']]
        rng = np.random.default_rng([seed, g.r['q']])
        ordinary = sample(g, cos, rng, False, counts['ordinary'])
        matched = sample(g, cos, rng, True, counts['matched'])
        assert len(ordinary) == len(matched)
        # Shared row permutation avoids always putting positives first in
        # LambdaRank's initially tied lists. The class sequence is identical.
        perm = rng.permutation(len(ordinary))
        selected.append(dict(ordinary=ordinary[perm], matched=matched[perm]))
    rng = np.random.default_rng(seed)
    for left, right in reciprocal(groups, seed):
        for i, p, n in (left, right):
            selected[i]['cross'] = rng.permutation([p, n])
    return selected, counts
