"""Сравнение способов выдачи без обучения нейросети: сезонность, окна популярности, магазин, размер.

Выбор идёт на двух периодах настройки, летнем и зимнем. Итоговый тест здесь не используется.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import PopularityState
from .evaluate import AGE_BANDS, SEXES, Dataset, build_requests, evaluate, load_dataset, to_day
from .signals import ONE_SIZE, build_size_profile, normalize_size

WINDOWS = {'summer': ('2025-04-27', '2025-10-24'), 'winter': ('2024-10-24', '2025-04-27')}


def month_of(days: np.ndarray | int):
    return (pd.Timestamp('2000-01-01') + pd.to_timedelta(days, unit='D')).month - 1


class Base:
    """Основа: свежая популярность; потомки меняют множитель."""

    def __init__(self, data: Dataset, name: str, half_life: float = 14.0):
        self.data, self.name = data, name
        self.state = PopularityState(data, half_life)

    def begin_day(self, day):
        self.state.advance(day)
        self.day = day
        self.prepare(day)

    def prepare(self, day):
        pass

    def score(self, request):
        return self.state.counts


class MultiScale(Base):
    def __init__(self, data, name, half_life, long_half_life, weight):
        super().__init__(data, name, half_life)
        self.long = PopularityState(data, long_half_life)
        self.weight = weight

    def prepare(self, day):
        self.long.advance(day)

    def score(self, request):
        short = self.state.counts / max(self.state.counts.sum(), 1e-9)
        long = self.long.counts / max(self.long.counts.sum(), 1e-9)
        return (1 - self.weight) * short + self.weight * long


class CollectionMonth(Base):
    """Коллекция товара (ВЕСНА, ОСЕНЬ) и текущий месяц: мягкий множитель или жёсткое исключение. Считается только по прошлому."""

    def __init__(self, data, name, beta=1.0, hard_share=None, half_life=14.0):
        super().__init__(data, name, half_life)
        self.beta, self.hard_share = beta, hard_share
        self.season = data.categories['season'] + 1
        self.months = month_of(data.item_days)

    def prepare(self, day):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        n_season = self.season.max() + 1
        table = np.bincount(self.season[data.item_ids[:end]] * 12 + self.months[:end], minlength=n_season * 12).reshape(n_season, 12).astype(float) + 1.0
        month = month_of(day)
        share = table[:, month] / table[:, month].sum()
        share_all = table.sum(axis=1) / table.sum()
        lift = share / share_all
        lift[0] = 1.0  # неизвестный сезон не трогаем
        self.multiplier = np.clip(lift, 0.2, 3.0)[self.season] ** self.beta
        self.excluded = None
        if self.hard_share is not None:
            excluded = share < self.hard_share
            excluded[0] = False
            self.excluded = excluded[self.season]

    def score(self, request):
        scores = self.state.counts * self.multiplier
        if self.excluded is not None:
            scores = np.where(self.excluded, -np.inf, scores)
        return scores


class TypeWeekIndex(Base):
    """Длинная память о товаре, поправленная на сезонный индекс типа: что обычно покупают в эту неделю года."""

    def __init__(self, data, name, half_life=56.0, beta=1.0, category='tpg2'):
        super().__init__(data, name, half_life)
        self.beta = beta
        self.codes = data.categories[category] + 1
        self.weeks = ((data.item_days + 5) // 7) % 52

    def prepare(self, day):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        n = self.codes.max() + 1
        table = np.bincount(self.codes[data.item_ids[:end]] * 52 + self.weeks[:end], minlength=n * 52).reshape(n, 52).astype(float)
        table = table + np.roll(table, 1, axis=1) + np.roll(table, -1, axis=1) + 1.0
        share = table / table.sum(axis=0, keepdims=True)
        week = ((day + 5) // 7) % 52
        index = share[:, week] / share.mean(axis=1)
        self.multiplier = np.clip(index, 0.1, 5.0)[self.codes] ** self.beta

    def score(self, request):
        return self.state.counts * self.multiplier


class LastYearBlend(Base):
    """Смесь свежей популярности и того, что покупали в эти же недели год назад, с запасом вперёд."""

    def __init__(self, data, name, weight=0.3, half_life=14.0, ahead=21, behind=7):
        super().__init__(data, name, half_life)
        self.weight, self.ahead, self.behind = weight, ahead, behind

    def prepare(self, day):
        data = self.data
        start, end = np.searchsorted(data.item_days, [day - 365 - self.behind, day - 365 + self.ahead])
        counts = np.bincount(data.item_ids[start:end], minlength=data.n_items).astype(float)
        self.last_year = counts / max(counts.sum(), 1.0)

    def score(self, request):
        recent = self.state.counts / max(self.state.counts.sum(), 1e-9)
        return (1 - self.weight) * recent + self.weight * self.last_year


class StoreBlend(Base):
    """Популярность в магазине покупателя со сглаживанием к общей: близкая замена региону."""

    def __init__(self, data, name, smoothing=50.0, half_life=14.0):
        super().__init__(data, name, half_life)
        self.smoothing = smoothing
        self.n_stores = int(data.stores.max()) + 1

    def prepare(self, day):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        weights = 0.5 ** ((day - data.item_days[:end]) / self.state.half_life)
        known = data.stores[:end] >= 0
        keys = data.stores[:end][known] * data.n_items + data.item_ids[:end][known]
        self.table = np.bincount(keys, weights=weights[known], minlength=self.n_stores * data.n_items).reshape(self.n_stores, data.n_items)
        self.share = self.state.counts / max(self.state.counts.sum(), 1e-9)

    def score(self, request):
        if request.store < 0:
            return self.share
        row = self.table[request.store]
        return (row + self.smoothing * self.share) / (row.sum() + self.smoothing)


class SeasonTracker:
    """Что выдача предлагает по месяцам: доля коллекций и типов сравнивается с реальными покупками."""

    def __init__(self, data: Dataset):
        self.data = data
        self.recommended = defaultdict(Counter)
        self.bought = defaultdict(Counter)
        self.types = data.items.tpg1.to_numpy(dtype=object)
        self.seasons = data.items.season.to_numpy(dtype=object)

    def __call__(self, request, top, target):
        month = int(month_of(request.day)) + 1
        for item in top:
            self.recommended[month][('season', self.seasons[item])] += 1
            self.recommended[month][('type', self.types[item])] += 1
        for item in target:
            self.bought[month][('season', self.seasons[item])] += 1
            self.bought[month][('type', self.types[item])] += 1

    def report(self, kinds=('Шорты', 'Куртки', 'Шлёпанцы', 'Головные уборы', 'Плавание')) -> dict:
        result = {}
        for month in sorted(self.recommended):
            total_r = sum(n for (kind, _), n in self.recommended[month].items() if kind == 'type') or 1
            total_b = sum(n for (kind, _), n in self.bought[month].items() if kind == 'type') or 1
            row = {}
            for name in kinds:
                row[name] = {'recommended': round(self.recommended[month][('type', name)] / total_r, 4), 'bought': round(self.bought[month][('type', name)] / total_b, 4)}
            result[month] = row
        return result


def scorers(data: Dataset):
    yield Base(data, 'pop_hl14')
    for half_life in (7, 10, 21):
        yield Base(data, f'pop_hl{half_life}', half_life)
    yield MultiScale(data, 'multi_14_90_w0.2', 14, 90, 0.2)
    yield MultiScale(data, 'multi_14_90_w0.4', 14, 90, 0.4)
    for beta in (0.25, 0.5, 1.0):
        yield CollectionMonth(data, f'collection_soft_b{beta}', beta=beta)
    for share in (0.1, 0.2):
        yield CollectionMonth(data, f'collection_hard_{share}', hard_share=share)
    for half_life, beta in ((56, 0.5), (56, 1.0), (28, 0.5), (28, 1.0), (14, 0.5)):
        yield TypeWeekIndex(data, f'type_week_hl{half_life}_b{beta}', half_life, beta)
    yield TypeWeekIndex(data, 'tpg1_week_hl28_b0.5', 28, 0.5, 'tpg1')
    for weight in (0.1, 0.25, 0.5):
        yield LastYearBlend(data, f'last_year_w{weight}', weight)
    if data.stores is not None:
        for smoothing in (10, 50, 200, 1000):
            yield StoreBlend(data, f'store_k{smoothing}', smoothing)


def run_seasonality(data: Dataset, output: Path, limit: int):
    rows = []
    for window, (start, end) in WINDOWS.items():
        start_day, end_day = to_day(start), to_day(end)
        requests = build_requests(data, start_day, end_day, limit_per_segment=limit)
        known = np.zeros(data.n_items, dtype=bool)
        known[data.item_ids[data.item_days < start_day]] = True
        for scorer in scorers(data):
            started = time.time()
            segments = evaluate(data, requests, scorer, known)
            row = {'window': window, 'name': scorer.name, 'seconds': round(time.time() - started, 1)}
            for segment in ('warm', 'new_customer', 'anonymous', 'online'):
                if segment in segments:
                    row[f'{segment}_recall'] = segments[segment]['recall@10']
                    row[f'{segment}_ndcg'] = segments[segment]['ndcg@10']
                    row[f'{segment}_new_recall'] = segments[segment].get('new_item_recall@10')
                    row[f'{segment}_coverage'] = segments[segment]['coverage_items']
            rows.append(row)
            print(window, scorer.name, row['seconds'], ' '.join(f"{s[:4]} {row.get(s + '_recall', 0) * 100:.2f}/{row.get(s + '_ndcg', 0) * 100:.2f}" for s in ('warm', 'new_customer', 'anonymous')), flush=True)
            (output / 'seasonality.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    return rows


def run_season_tracking(data: Dataset, output: Path, limit: int):
    """Прямой вопрос: сколько шорт и курток предлагает выдача по месяцам и сколько их покупают."""
    result = {}
    start, end = to_day('2024-10-24'), to_day('2025-10-24')
    requests = build_requests(data, start, end, limit_per_segment=limit)
    for scorer in (Base(data, 'pop_hl14'), Base(data, 'pop_all', None), CollectionMonth(data, 'collection_soft_b0.5', beta=0.5), CollectionMonth(data, 'collection_hard_0.2', hard_share=0.2)):
        tracker = SeasonTracker(data)
        evaluate(data, requests, scorer, None, on_result=tracker)
        result[scorer.name] = tracker.report()
        print('tracked', scorer.name, flush=True)
    (output / 'season_tracking.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')


def run_size(data: Dataset, output: Path):
    """Можно ли фильтровать по размеру: попадает ли фактически купленный размер в набор вероятных."""
    skus = pd.read_parquet(output.parent.parent / 'data' / 'prepared' / 'skus.parquet', columns=['product_id', 'size_rb']).set_index('product_id').size_rb.to_dict()
    tpg1 = data.items.tpg1.to_numpy(dtype=object)
    gender = data.items.gender.to_numpy(dtype=object)
    start, end = to_day('2024-10-24'), to_day('2025-10-24')
    keys = {'tpg1': lambda item: tpg1[item], 'tpg1_gender': lambda item: (tpg1[item], gender[item])}
    lines = defaultdict(list)
    results = {}
    order = np.flatnonzero(data.customers >= 0)
    for position in order:
        customer, item, day = data.customers[position], data.item_ids[position], data.item_days[position]
        size = normalize_size(skus.get(data.product_ids[position]))
        lines[customer].append((int(day), int(item), size))
    for key_name, key in keys.items():
        for coverage in (0.5, 0.8, 1.0):
            for min_lines in (2, 3, 5):
                total = with_profile = hit = set_sizes = 0
                for history in lines.values():
                    for index, (day, item, size) in enumerate(history):
                        if not start <= day < end or not size or size in ONE_SIZE:
                            continue
                        total += 1
                        earlier = [(d, s) for d, i, s in history[:index] if d < day and s and s not in ONE_SIZE and key(i) == key(item)]
                        if len(earlier) < min_lines:
                            continue
                        weights = Counter()
                        for d, s in earlier:
                            weights[s] += 0.5 ** ((day - d) / 730)
                        probable, covered, overall = [], 0.0, sum(weights.values())
                        for value, weight in weights.most_common():
                            probable.append(value)
                            covered += weight / overall
                            if covered >= coverage:
                                break
                        with_profile += 1
                        set_sizes += len(probable)
                        hit += size in probable
                row = {'key': key_name, 'coverage': coverage, 'min_lines': min_lines, 'sized_lines': total, 'with_profile': with_profile,
                       'share_with_profile': round(with_profile / max(total, 1), 4), 'size_in_set': round(hit / max(with_profile, 1), 4), 'avg_set_size': round(set_sizes / max(with_profile, 1), 2)}
                results[f'{key_name}_c{coverage}_m{min_lines}'] = row
                print(row, flush=True)
    (output / 'size.json').write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/experiments'))
    parser.add_argument('--limit', type=int, default=12000)
    parser.add_argument('--stage', choices=['seasonality', 'tracking', 'size', 'all'], default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_dataset(args.prepared)
    if args.stage in ('size', 'all'):
        run_size(data, args.output)
    if args.stage in ('tracking', 'all'):
        run_season_tracking(data, args.output, args.limit)
    if args.stage in ('seasonality', 'all'):
        run_seasonality(data, args.output, args.limit)


if __name__ == '__main__':
    main()
