"""Базовые алгоритмы: популярность, сезон, ровесники, интересы покупателя, ALS и ItemKNN."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .evaluate import AGE_BANDS, SEXES, Dataset, build_requests, evaluate, load_dataset, to_day

VALIDATION = ('2025-04-27', '2025-10-24')
TEST = ('2025-10-24', '2026-04-23')


class PopularityState:
    """Счётчики с затуханием, обновляются каждый день только прошедшими покупками."""

    def __init__(self, data: Dataset, half_life: float | None, window: int | None = None):
        self.data, self.half_life, self.window = data, half_life, window
        self.counts = np.zeros(data.n_items)
        self.day = None

    def advance(self, day: int):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        if self.window:
            start = np.searchsorted(data.item_days, day - self.window)
            self.counts = np.bincount(data.item_ids[start:end], minlength=data.n_items).astype(float)
        elif self.half_life is None:
            self.counts = np.bincount(data.item_ids[:end], minlength=data.n_items).astype(float)
        else:
            weights = 0.5 ** ((day - data.item_days[:end]) / self.half_life)
            self.counts = np.bincount(data.item_ids[:end], weights=weights, minlength=data.n_items)
        self.day = day
        return self.counts


class Popularity:
    def __init__(self, data, name, half_life=None, window=None):
        self.name = name
        self.state = PopularityState(data, half_life, window)

    def begin_day(self, day):
        self.state.advance(day)

    def score(self, request):
        return self.state.counts


class SeasonalPopularity:
    """Свежая популярность с поправкой на подъём или спад типа товара на ближайшие недели (по прошлым годам)."""

    def __init__(self, data: Dataset, half_life: float, beta: float, fit_until: int, category='tpg2'):
        self.name = f'seasonal_hl{half_life:g}_b{beta:g}'
        self.state = PopularityState(data, half_life)
        self.beta = beta
        codes = data.categories[category]
        self.codes = codes
        n_types = codes.max() + 2
        mask = data.item_days < fit_until
        weeks = ((data.item_days[mask] + 5) // 7) % 52  # неделя года с точностью достаточной для индекса
        types = codes[data.item_ids[mask]] + 1
        table = np.zeros((n_types, 52))
        np.add.at(table, (types, weeks), 1)
        table = (table + np.roll(table, 1, axis=1) + np.roll(table, -1, axis=1) + 1) / 3
        self.share = table / table.sum(axis=0, keepdims=True)

    def begin_day(self, day):
        self.state.advance(day)
        week = ((day + 5) // 7) % 52
        ahead = self.share[:, (week + 1) % 52]
        recent = self.share[:, [(week - lag) % 52 for lag in range(4)]].mean(axis=1)
        factor = np.clip(ahead / recent, 0.5, 2.0) ** self.beta
        self.multiplier = factor[self.codes + 1]

    def score(self, request):
        return self.state.counts * self.multiplier


class Cohort:
    """Что покупают ровесники сейчас, плюс вес прошлых людей того же возраста через тип товара."""

    def __init__(self, data: Dataset, half_life: float, smoothing: float, lam: float = 1.0, category='tpg2'):
        self.name = f'cohort_hl{half_life:g}_k{smoothing:g}_l{lam:g}'
        self.data, self.half_life, self.smoothing, self.lam = data, half_life, smoothing, lam
        self.codes = data.categories[category] + 1
        self.n_types = self.codes.max() + 1
        self.segments = len(SEXES) * len(AGE_BANDS)
        self.line_segment = data.sex * len(AGE_BANDS) + data.age

    def begin_day(self, day):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        weights = 0.5 ** ((day - data.item_days[:end]) / self.half_life)
        items, segments = data.item_ids[:end], self.line_segment[:end]
        self.total = np.bincount(items, weights=weights, minlength=data.n_items)
        self.global_share = self.total / max(self.total.sum(), 1e-9)
        self.current = np.bincount(segments * data.n_items + items, weights=weights,
                                   minlength=self.segments * data.n_items).reshape(self.segments, data.n_items)
        # Прошлые покупатели в этом возрасте: сами модели уже сняты с продажи, поэтому только доля типа.
        types = self.codes[items]
        history = np.bincount(segments * self.n_types + types, minlength=self.segments * self.n_types).reshape(self.segments, self.n_types).astype(float)
        self.type_share = (history + 1e-3) / (history + 1e-3).sum(axis=1, keepdims=True)
        now_by_type = np.bincount(self.codes, weights=self.total, minlength=self.n_types)
        self.item_within_type = self.total / np.maximum(now_by_type[self.codes], 1e-9)

    def probabilities(self, sex: int, age: int) -> np.ndarray:
        by_sex = sex * len(AGE_BANDS)
        same_sex = self.current[by_sex:by_sex + len(AGE_BANDS)].sum(axis=0)
        parent = (same_sex + self.smoothing * self.global_share) / (same_sex.sum() + self.smoothing)
        row = self.current[by_sex + age]
        now = (row + self.smoothing * parent) / (row.sum() + self.smoothing)
        if self.lam >= 1:
            return now
        past = self.type_share[by_sex + age][self.codes] * self.item_within_type
        return self.lam * now + (1 - self.lam) * past

    def score(self, request):
        return self.probabilities(request.sex, request.age)


class Affinity:
    """Основа × подъём типа и бренда у покупателя относительно всех покупателей."""

    def __init__(self, data: Dataset, base, gamma_type: float, gamma_brand: float, recency: float, smoothing: float = 2.0):
        self.name = f'{base.name}+aff_t{gamma_type:g}_b{gamma_brand:g}_r{recency:g}'
        self.data, self.base = data, base
        self.gamma_type, self.gamma_brand, self.recency, self.smoothing = gamma_type, gamma_brand, recency, smoothing
        self.types = data.categories['tpg2'] + 1
        self.brands = data.categories['brand'] + 1

    def begin_day(self, day):
        self.base.begin_day(day)
        data = self.data
        end = np.searchsorted(data.item_days, day)
        self.type_global = (np.bincount(self.types[data.item_ids[:end]], minlength=self.types.max() + 1) + 1.0)
        self.type_global /= self.type_global.sum()
        self.brand_global = (np.bincount(self.brands[data.item_ids[:end]], minlength=self.brands.max() + 1) + 1.0)
        self.brand_global /= self.brand_global.sum()

    def _lift(self, keys, weights, baseline, gamma):
        own = np.bincount(keys, weights=weights, minlength=len(baseline))
        return ((own + self.smoothing * baseline) / (weights.sum() + self.smoothing) / baseline) ** gamma

    def score(self, request):
        scores = self.base.score(request)
        if not len(request.history_items):
            return scores
        weights = 0.5 ** ((request.day - request.history_days) / self.recency)
        type_lift = self._lift(self.types[request.history_items], weights, self.type_global, self.gamma_type)
        brand_lift = self._lift(self.brands[request.history_items], weights, self.brand_global, self.gamma_brand)
        return scores * type_lift[self.types] * brand_lift[self.brands]


def interactions(data: Dataset, until: int) -> sparse.csr_matrix:
    mask = (data.item_days < until) & (data.customers >= 0)
    matrix = sparse.csr_matrix((np.ones(mask.sum(), dtype=np.float32), (data.customers[mask], data.item_ids[mask])),
                               shape=(data.n_customers, data.n_items))
    matrix.sum_duplicates()
    matrix.data = np.minimum(matrix.data, 3.0)
    return matrix


class ALS:
    def __init__(self, data: Dataset, until: int, factors=64, iterations=15, regularization=0.1, alpha=20.0):
        from implicit.als import AlternatingLeastSquares
        self.name = f'als_f{factors}_a{alpha:g}'
        self.n_items = data.n_items
        self.matrix = interactions(data, until)
        self.model = AlternatingLeastSquares(factors=factors, iterations=iterations, regularization=regularization, alpha=alpha, random_state=42, use_gpu=False)
        self.model.fit(self.matrix, show_progress=False)
        self.factors = self.model.item_factors

    def begin_day(self, day):
        pass

    def score(self, request):
        if not len(request.history_items):
            return np.zeros(self.n_items)
        items = np.unique(request.history_items)
        row = sparse.csr_matrix((np.ones(len(items), dtype=np.float32), (np.zeros(len(items), dtype=np.int32), items)), shape=(1, self.n_items))
        user = self.model.recalculate_user(0, row)
        return self.factors @ np.asarray(user).ravel()


class ItemKNN:
    """Косинус совместных покупок, замороженный на границе обучения."""

    def __init__(self, data: Dataset, until: int, neighbours=200):
        self.name = f'itemknn_n{neighbours}'
        matrix = interactions(data, until)
        matrix.data = np.ones_like(matrix.data)
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        co = (matrix.T @ matrix).tocsr()
        co.setdiag(0)
        co.eliminate_zeros()
        inverse = sparse.diags(1 / np.sqrt(np.maximum(counts, 1)))
        similarity = (inverse @ co @ inverse).tocsr()
        rows, cols, values = [], [], []
        for item in range(similarity.shape[0]):
            start, end = similarity.indptr[item], similarity.indptr[item + 1]
            order = np.argsort(-similarity.data[start:end])[:neighbours]
            rows.append(np.full(len(order), item))
            cols.append(similarity.indices[start:end][order])
            values.append(similarity.data[start:end][order])
        self.similarity = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=similarity.shape)
        self.n_items = data.n_items

    def begin_day(self, day):
        pass

    def score(self, request):
        if not len(request.history_items):
            return np.zeros(self.n_items)
        items = np.unique(request.history_items[-30:])
        return np.asarray(self.similarity[items].sum(axis=0)).ravel()


def run(scorer, data, requests, known):
    started = time.time()
    result = evaluate(data, requests, scorer, known)
    return {'name': scorer.name, 'seconds': round(time.time() - started, 1), 'segments': result}


def show(row):
    parts = [f"{name}: R@10 {values['recall@10'] * 100:.2f} N@10 {values['ndcg@10'] * 100:.2f}" for name, values in sorted(row['segments'].items()) if name in ('warm', 'new_customer', 'anonymous')]
    print(f"{row['name']:<52} {row['seconds']:>7}s  " + ' | '.join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/baselines'))
    parser.add_argument('--tuning-requests', type=int, default=8000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_dataset(args.prepared)
    print('items', data.n_items, 'customers', data.n_customers, 'lines', len(data.item_ids), flush=True)
    val_start, val_end, test_start, test_end = to_day(VALIDATION[0]), to_day(VALIDATION[1]), to_day(TEST[0]), to_day(TEST[1])

    # --- настройка на validation, test не используется ---
    val = build_requests(data, val_start, val_end, limit_per_segment=args.tuning_requests)
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < val_start]] = True
    tuning = []

    def trial(scorer):
        row = run(scorer, data, val, known)
        tuning.append(row)
        show(row)
        return row

    def best(rows, segment='warm', metric='ndcg@10'):
        return max(rows, key=lambda r: r['segments'][segment][metric])

    pops = [trial(Popularity(data, 'pop_all'))]
    pops += [trial(Popularity(data, f'pop_window{w}', window=w)) for w in (7, 14, 28, 56)]
    pops += [trial(Popularity(data, f'pop_decay{h}', half_life=h)) for h in (7, 14, 28, 56)]
    best_half_life = max((r for r in pops if r['name'].startswith('pop_decay')), key=lambda r: r['segments']['anonymous']['ndcg@10'])
    half_life = float(best_half_life['name'].removeprefix('pop_decay'))
    print('best half life', half_life, flush=True)
    seasonal = [trial(SeasonalPopularity(data, half_life, b, val_start)) for b in (0.5, 1.0, 2.0)]
    best_beta = float(best(seasonal, 'anonymous')['name'].rsplit('_b', 1)[1])
    cohorts = [trial(Cohort(data, half_life, k)) for k in (20, 100, 500)]
    best_k = float(best(cohorts, 'new_customer')['name'].split('_k')[1].split('_l')[0])
    lambdas = [trial(Cohort(data, half_life, best_k, lam)) for lam in (0.9, 0.7, 0.5)]
    all_lambda = cohorts + lambdas
    chosen = best(all_lambda, 'new_customer')
    best_lambda = float(chosen['name'].rsplit('_l', 1)[1])
    print('best cohort', chosen['name'], flush=True)
    affinities = []
    for gamma_type in (0.25, 0.5, 1.0):
        for gamma_brand in (0.0, 0.25, 0.5, 1.0):
            for recency in (365, 1095):
                affinities.append(trial(Affinity(data, Cohort(data, half_life, best_k, best_lambda), gamma_type, gamma_brand, recency)))
    best_affinity = best(affinities)
    print('best affinity', best_affinity['name'], flush=True)
    parts = best_affinity['name'].rsplit('+aff_', 1)[1]
    gamma_type = float(parts.split('_')[0][1:])
    gamma_brand = float(parts.split('_')[1][1:])
    recency = float(parts.split('_')[2][1:])
    val_als = [trial(ALS(data, val_start, factors=f, alpha=a)) for f, a in ((32, 20), (64, 20), (64, 5))]
    best_als = best(val_als)['name']
    factors, alpha = int(best_als.split('_f')[1].split('_')[0]), float(best_als.split('_a')[1])
    trial(ItemKNN(data, val_start))

    # --- итоговый test: параметры зафиксированы, обучение на всём до начала test ---
    test = build_requests(data, test_start, test_end)
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < test_start]] = True
    print('test requests', len(test), flush=True)
    finals = []
    for scorer in (Popularity(data, 'pop_all'), Popularity(data, 'pop_window28', window=28), Popularity(data, f'pop_decay{half_life:g}', half_life=half_life),
                   SeasonalPopularity(data, half_life, best_beta, test_start), Cohort(data, half_life, best_k, best_lambda),
                   Affinity(data, Cohort(data, half_life, best_k, best_lambda), gamma_type, gamma_brand, recency),
                   ALS(data, test_start, factors=factors, alpha=alpha), ItemKNN(data, test_start)):
        row = run(scorer, data, test, known)
        finals.append(row)
        show(row)
    (args.output / 'tuning.json').write_text(json.dumps(tuning, ensure_ascii=False, indent=1), encoding='utf-8')
    (args.output / 'test.json').write_text(json.dumps(finals, ensure_ascii=False, indent=1), encoding='utf-8')
    rows = []
    for row in finals:
        for segment, values in row['segments'].items():
            rows.append({'method': row['name'], 'segment': segment, **values})
    pd.DataFrame(rows).to_csv(args.output / 'test.csv', index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
