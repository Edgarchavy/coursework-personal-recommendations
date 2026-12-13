"""Уточняющие замеры: ещё более свежая популярность, настоящий запрет несезонных типов и размер с учётом диапазонов."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import Cohort
from .evaluate import build_requests, evaluate, load_dataset, to_day
from .experiments import WINDOWS, Base, SeasonTracker, TypeWeekIndex
from .signals import ONE_SIZE, fits, normalize_size


class TypeSeasonFilter(Base):
    """Запрет типа товара, если сейчас его покупают намного реже обычного для него (индекс ниже порога)."""

    def __init__(self, data, name, threshold, half_life=7.0):
        super().__init__(data, name, half_life)
        self.threshold = threshold
        self.codes = data.categories['tpg2'] + 1
        self.weeks = ((data.item_days + 5) // 7) % 52

    def prepare(self, day):
        data = self.data
        end = np.searchsorted(data.item_days, day)
        n = self.codes.max() + 1
        table = np.bincount(self.codes[data.item_ids[:end]] * 52 + self.weeks[:end], minlength=n * 52).reshape(n, 52).astype(float)
        table = table + np.roll(table, 1, axis=1) + np.roll(table, -1, axis=1) + 1.0
        share = table / table.sum(axis=0, keepdims=True)
        index = share[:, ((day + 5) // 7) % 52] / share.mean(axis=1)
        self.excluded = (index < self.threshold)[self.codes]

    def score(self, request):
        return np.where(self.excluded, -np.inf, self.state.counts)


def run_size(data, output: Path, prepared: Path):
    skus = pd.read_parquet(prepared / 'skus.parquet', columns=['product_id', 'size_rb']).set_index('product_id').size_rb.to_dict()
    tpg1, gender = data.items.tpg1.to_numpy(dtype=object), data.items.gender.to_numpy(dtype=object)
    start, end = to_day('2024-10-24'), to_day('2025-10-24')
    lines = defaultdict(list)
    for position in np.flatnonzero(data.customers >= 0):
        lines[data.customers[position]].append((int(data.item_days[position]), int(data.item_ids[position]), normalize_size(skus.get(data.product_ids[position]))))
    results = {}
    for min_lines in (2, 3, 5):
        for tolerance in (0.0, 1.0, 2.0):
            total = with_profile = hit = spread = 0
            for history in lines.values():
                for index, (day, item, size) in enumerate(history):
                    if not start <= day < end or not size or size in ONE_SIZE:
                        continue
                    total += 1
                    key = (tpg1[item], gender[item])
                    earlier = [(d, s) for d, i, s in history[:index] if d < day and s and s not in ONE_SIZE and (tpg1[i], gender[i]) == key]
                    if len(earlier) < min_lines:
                        continue
                    weights = Counter()
                    for d, s in earlier:
                        weights[s] += 0.5 ** ((day - d) / 730)
                    probable, covered, overall = [], 0.0, sum(weights.values())
                    for value, weight in weights.most_common():
                        probable.append(value)
                        covered += weight / overall
                        if covered >= 0.8:
                            break
                    with_profile += 1
                    spread += len(probable)
                    hit += fits(size, probable, tolerance)
            row = {'min_lines': min_lines, 'tolerance': tolerance, 'sized_lines': total, 'with_profile': with_profile, 'share_with_profile': round(with_profile / max(total, 1), 4), 'fits': round(hit / max(with_profile, 1), 4), 'avg_set': round(spread / max(with_profile, 1), 2)}
            results[f'm{min_lines}_t{tolerance}'] = row
            print(row, flush=True)
    (output / 'size_ranges.json').write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding='utf-8')


def run_freshest(data, output: Path):
    """Край сетки: популярность за считаные дни и ровесники с тем же затуханием."""
    rows = []
    for window, (start, end) in WINDOWS.items():
        requests = build_requests(data, to_day(start), to_day(end), limit_per_segment=12000)
        known = np.zeros(data.n_items, dtype=bool)
        known[data.item_ids[data.item_days < to_day(start)]] = True
        for scorer in [Base(data, f'pop_hl{h}', h) for h in (1, 2, 3)] + [Cohort(data, h, 500) for h in (2, 3, 5)]:
            segments = evaluate(data, requests, scorer, known)
            rows.append({'window': window, 'name': scorer.name, 'segments': {k: {m: v.get(m) for m in ('recall@10', 'ndcg@10', 'coverage_items')} for k, v in segments.items()}})
            print(window, scorer.name, ' '.join(f"{name[:4]} {segments[name]['recall@10'] * 100:.2f}/{segments[name]['ndcg@10'] * 100:.2f}" for name in ('warm', 'new_customer', 'anonymous', 'online')), flush=True)
            (output / 'freshest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


def main():
    prepared, output = Path('data/prepared'), Path('artifacts/experiments')
    data = load_dataset(prepared)
    if sys.argv[1:] == ['freshest']:
        run_freshest(data, output)
        return
    run_size(data, output, prepared)
    rows = []
    for window, (start, end) in WINDOWS.items():
        requests = build_requests(data, to_day(start), to_day(end), limit_per_segment=12000)
        known = np.zeros(data.n_items, dtype=bool)
        known[data.item_ids[data.item_days < to_day(start)]] = True
        scorers = [Base(data, f'pop_hl{h}', h) for h in (3, 5, 7)]
        scorers += [TypeSeasonFilter(data, f'type_filter_{t}', t) for t in (0.1, 0.2, 0.3, 0.5)]
        scorers += [Cohort(data, 7.0, k) for k in (100, 500, 2000)]
        for scorer in scorers:
            tracker = SeasonTracker(data)
            segments = evaluate(data, requests, scorer, known, on_result=tracker)
            row = {'window': window, 'name': scorer.name, 'segments': {k: {m: v.get(m) for m in ('recall@10', 'ndcg@10', 'coverage_items', 'new_item_recall@10')} for k, v in segments.items()}, 'tracking': tracker.report()}
            rows.append(row)
            print(window, scorer.name, ' '.join(f"{s[:4]} {segments[s]['recall@10'] * 100:.2f}/{segments[s]['ndcg@10'] * 100:.2f}" for s in ('warm', 'new_customer', 'anonymous', 'online')), flush=True)
            (output / 'experiments2.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
