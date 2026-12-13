"""Большое сравнение на двух периодах настройки: нейросеть, сезон, свежесть данных, возраст весов, места в выдаче.

Итоговый тест использует только этап final, один раз для выбранной схемы. Результаты пишутся после каждого прогона, повторный запуск пропускает готовое.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import TEST, Affinity, Cohort
from .evaluate import TOP_K, ActiveCatalog, Dataset, build_requests, evaluate, load_dataset, to_day
from .experiments import Base, SeasonTracker, month_of
from .neural import DEFAULTS, NeuralScorer, paired_bootstrap, train_model
from .signals import complementary_types, detect_trends

WINDOWS = {'summer': ('2025-04-27', '2025-10-24'), 'winter': ('2024-10-24', '2025-04-27')}
BASE = {'use_ids': False}
VARIANTS = {
    'no_ids': {},
    'no_ids_no_text': {'use_text': False},
    'no_ids_no_calendar': {'use_calendar': False},
    'no_ids_season_prior': {'use_season_prior': True},
    'no_ids_last_year': {'use_last_year': True},
    'no_ids_long_pop': {'use_long_popularity': True},
    'no_ids_all_season': {'use_season_prior': True, 'use_last_year': True, 'use_long_popularity': True},
    'no_ids_hl7': {'half_life': 7.0},
    'no_ids_hl3': {'half_life': 3.0},
    'no_ids_hl7_long': {'half_life': 7.0, 'use_long_popularity': True},
}
FRESHNESS_LAGS = (1, 7, 30, 90)
FRESHNESS_KINDS = ('history', 'popularity', 'cohort', 'catalog', 'all')
WEIGHT_AGES = (0, 30, 90, 180)
AGE_WINDOWS = {'march': '2025-03-01', 'september': '2025-09-01'}
AGE_WINDOW_DAYS = 30


class Results:
    def __init__(self, path: Path):
        self.path = path
        self.rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

    def __contains__(self, key):
        return key in self.rows

    def save(self, key, value):
        self.rows[key] = value
        self.path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=1), encoding='utf-8')
        print(key, summary(value), flush=True)


def summary(value) -> str:
    segments = value.get('segments', value) if isinstance(value, dict) else {}
    parts = []
    for name in ('warm', 'new_customer', 'online'):
        if name in segments:
            parts.append(f"{name[:4]} {segments[name]['recall@10'] * 100:.2f}/{segments[name]['ndcg@10'] * 100:.2f}")
    return ' | '.join(parts)


def requests_for(data: Dataset, start: int, end: int, limit: int | None):
    requests = build_requests(data, start, end, limit_per_segment=limit)
    return [r for r in requests if r.customer >= 0]  # без данных о покупателе нейросеть не применяется


def known_items(data: Dataset, day: int) -> np.ndarray:
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < day]] = True
    return known


def fit(data, until, config, device):
    started = time.time()
    model, info = train_model(data, until, config, device, log=lambda _: None)
    weights = {name: round(float(model.extra_weights[i]), 3) for i, name in enumerate(model.extra_names)}
    meta = {'train_seconds': round(time.time() - started, 1), 'half_life_days': round(info['history'][-1]['half_life_days'], 1), 'popularity_weight': round(info['history'][-1]['popularity_weight'], 3),
            'sex_weight': round(info['history'][-1]['sex_popularity_weight'], 3), 'age_weight': round(info['history'][-1]['age_popularity_weight'], 3), 'extra_weights': weights}
    return model, info, meta


def run_variants(data, device, output, limit, seeds):
    results = Results(output / 'variants.json')
    for name, change in VARIANTS.items():
        for window, (start, end) in WINDOWS.items():
            for seed in (seeds if name in ('no_ids', 'no_ids_hl7', 'no_ids_hl7_long') else seeds[:1]):
                key = f'{name}/{window}/s{seed}'
                if key in results:
                    continue
                config = {**DEFAULTS, **BASE, **change, 'seed': seed}
                start_day, end_day = to_day(start), to_day(end)
                model, info, meta = fit(data, start_day, config, device)
                requests = requests_for(data, start_day, end_day, limit)
                segments = evaluate(data, requests, NeuralScorer(key, model, info, device, config['history']), known_items(data, start_day))
                results.save(key, {'segments': segments, **meta})
                del model, info
                torch.cuda.empty_cache()
    return results


def run_freshness(data, device, output, limit, config):
    """Что будет, если один вид данных устареет на L дней, а остальные останутся свежими."""
    results = Results(output / 'freshness.json')
    for window, (start, end) in WINDOWS.items():
        start_day, end_day = to_day(start), to_day(end)
        requests = requests_for(data, start_day, end_day, limit)
        known = known_items(data, start_day)
        needed = [f'{window}/{kind}/{lag}' for kind in FRESHNESS_KINDS for lag in FRESHNESS_LAGS] + [f'{window}/fresh'] + [f'{window}/recent/{lag}' for lag in FRESHNESS_LAGS]
        if all(key in results for key in needed):
            continue
        model, info, meta = fit(data, start_day, config, device)
        scorer = NeuralScorer('fresh', model, info, device, config['history'])
        if f'{window}/fresh' not in results:
            results.save(f'{window}/fresh', {'segments': evaluate(data, requests, scorer, known), **meta})
        for kind in FRESHNESS_KINDS:
            for lag in FRESHNESS_LAGS:
                key = f'{window}/{kind}/{lag}'
                if key in results:
                    continue
                scorer.lags = {'history': 0, 'popularity': 0, 'cohort': 0}
                if kind == 'all':
                    scorer.lags = {'history': lag, 'popularity': lag, 'cohort': lag}
                elif kind != 'catalog':
                    scorer.lags[kind] = lag
                segments = evaluate(data, requests, scorer, known, catalog_lag=lag if kind in ('catalog', 'all') else 0)
                results.save(key, {'segments': segments})
        run_recent(data, scorer, results, window, start_day, end_day)
        del model, info
        torch.cuda.empty_cache()


def run_recent(data, scorer, results, window, start_day, end_day):
    """Только визиты сразу после покупки: что теряется и как часто показываем купленное, если история отстаёт на L дней."""
    warm = [r for r in requests_for(data, start_day, end_day, None) if r.segment == 'warm']
    catalog = ActiveCatalog(data)
    for lag in FRESHNESS_LAGS:
        key = f'{window}/recent/{lag}'
        if key in results:
            continue
        subset = [r for r in warm if r.history_days[-1] >= r.day - lag]
        row = {'requests': len(subset)}
        for name, value in (('fresh', 0), ('stale', lag)):
            scorer.lags = {'history': value, 'popularity': 0, 'cohort': 0}
            row[name] = evaluate(data, subset, scorer)['warm']
        shown, current = 0, None
        for request in subset:
            if request.day != current:
                current = request.day
                mask = catalog.mask(current)
                scorer.begin_day(current)
            cut = np.searchsorted(request.history_days, request.day - lag)
            scores = np.asarray(scorer.score(request), dtype=np.float64).copy()
            scores[~mask] = -np.inf
            scores[request.history_items[:cut]] = -np.inf
            top = np.argpartition(-scores, TOP_K)[:TOP_K]
            shown += bool(np.isin(top, request.history_items[cut:]).any())
        row['just_bought_shown'] = shown / max(len(subset), 1)
        row['segments'] = {'warm': row['stale']}
        results.save(key, row)
    scorer.lags = {'history': 0, 'popularity': 0, 'cohort': 0}


def run_weight_age(data, device, output, limit, config):
    """Настоящее переобучение: одни и те же 30 дней оцениваются моделями разного возраста, остальные данные свежие."""
    results = Results(output / 'weight_age.json')
    for window, start in AGE_WINDOWS.items():
        start_day = to_day(start)
        end_day = start_day + AGE_WINDOW_DAYS
        requests = requests_for(data, start_day, end_day, None)
        for age in WEIGHT_AGES:
            key = f'{window}/{age}'
            if key in results:
                continue
            until = start_day - age
            model, info, meta = fit(data, until, config, device)
            segments = evaluate(data, requests, NeuralScorer(key, model, info, device, config['history']), known_items(data, until))
            results.save(key, {'segments': segments, **meta})
            del model, info
            torch.cuda.empty_cache()


class Selector:
    """Выдача поверх оценок модели: квоты разнообразия и места под сопутствующие, всплески и другие цвета."""

    def __init__(self, data, scorer, name, diversity=False, complements=None, slots_complement=0, trends=False, slots_trend=0, other_colors=False, slots_color=0, blend=None, blend_weight=0.0):
        self.data, self.scorer, self.name = data, scorer, name
        self.diversity, self.complements, self.slots_complement = diversity, complements, slots_complement
        self.trends, self.slots_trend, self.other_colors, self.slots_color = trends, slots_trend, other_colors, slots_color
        self.blend, self.blend_weight = blend, blend_weight
        items = data.items
        self.models = pd.factorize(items.model_id)[0]
        self.types = items.tpg2.to_numpy(dtype=object)
        self.brands = items.brand.to_numpy(dtype=object)
        self.by_type = defaultdict(list)
        for index, value in enumerate(self.types):
            self.by_type[value].append(index)
        self.by_model = defaultdict(list)
        for index, value in enumerate(self.models):
            self.by_model[value].append(index)
        self.trending = []

    def begin_day(self, day):
        self.scorer.begin_day(day)
        if self.blend is not None:
            self.blend.begin_day(day)
        if self.trends and (self.trending == [] or day % 7 == 0 or not hasattr(self, 'frame')):
            data = self.data
            end = np.searchsorted(data.item_days, day)
            start = np.searchsorted(data.item_days, day - 40)
            frame = pd.DataFrame({'customer_id': data.customers[start:end], 'day': data.item_days[start:end], 'tpg2': self.types[data.item_ids[start:end]]})
            frame = frame[frame.customer_id >= 0]
            self.trending = [row['type'] for row in detect_trends(frame, day)]
            self.frame = True

    def score(self, request):
        scores = self.scorer.score(request)
        if self.blend is None:
            return scores
        other = self.blend.score(request)
        # Смешиваем ранги: шкалы нейросети и статистики несопоставимы.
        ranks = np.empty(len(scores))
        ranks[np.argsort(-scores)] = np.arange(len(scores))
        other_ranks = np.empty(len(other))
        other_ranks[np.argsort(-np.asarray(other))] = np.arange(len(other))
        return (1 - self.blend_weight) / (60 + ranks) + self.blend_weight / (60 + other_ranks)

    def select(self, request, scores):
        order = np.argsort(-scores)[:600]
        order = order[np.isfinite(scores[order])]
        chosen, models, type_count, brand_count = [], set(), defaultdict(int), defaultdict(int)
        for index in order:
            index = int(index)
            if self.diversity:
                if self.models[index] in models or type_count[self.types[index]] >= 3 or brand_count[self.brands[index]] >= 5:
                    continue
                models.add(self.models[index])
                type_count[self.types[index]] += 1
                brand_count[self.brands[index]] += 1
            chosen.append(index)
            if len(chosen) >= TOP_K:
                break
        extra = []
        recent = request.history_items[request.history_days >= request.day - 90].tolist() if len(request.history_items) else []
        if self.slots_complement and recent and self.complements:
            wanted = []
            for item in recent[::-1]:
                wanted += [name for name, _ in self.complements.get(self.types[item], [])[:2]]
            extra += self._best(wanted, scores, chosen + extra, self.slots_complement)
        if self.slots_trend and self.trending:
            extra += self._best(self.trending[:3], scores, chosen + extra, self.slots_trend)
        if self.slots_color and len(request.history_items):
            last = request.history_items[-20:].tolist()
            candidates = [other for item in last for other in self.by_model[self.models[item]] if np.isfinite(scores[other])]
            extra += sorted(set(candidates) - set(chosen) - set(extra), key=lambda i: -scores[i])[:self.slots_color]
        if extra:
            chosen = chosen[:TOP_K - len(extra)] + extra
        return chosen

    def _best(self, types, scores, taken, count):
        result = []
        seen_types = set()
        for name in types:
            if name in seen_types:
                continue
            seen_types.add(name)
            candidates = [i for i in self.by_type.get(name, []) if np.isfinite(scores[i]) and i not in taken and i not in result]
            if candidates:
                result.append(max(candidates, key=lambda i: scores[i]))
            if len(result) >= count:
                break
        return result


def run_postprocess(data, device, output, limit, config):
    results = Results(output / 'postprocess.json')
    for window, (start, end) in WINDOWS.items():
        start_day, end_day = to_day(start), to_day(end)
        requests = requests_for(data, start_day, end_day, limit)
        known = known_items(data, start_day)
        model, info, meta = fit(data, start_day, config, device)
        scorer = NeuralScorer('neural', model, info, device, config['history'])
        frame = pd.DataFrame({'basket_id': data.baskets[data.item_days < start_day], 'tpg2': data.items.tpg2.to_numpy(dtype=object)[data.item_ids[data.item_days < start_day]]})
        complements = complementary_types(frame)
        affinity = Affinity(data, Cohort(data, 7.0, 500.0), 0.5, 0.5, 1095.0)
        variants = {
            'plain': {},
            'diversity': {'diversity': True},
            'complement_1': {'diversity': True, 'complements': complements, 'slots_complement': 1},
            'complement_2': {'diversity': True, 'complements': complements, 'slots_complement': 2},
            'trend_1': {'diversity': True, 'trends': True, 'slots_trend': 1},
            'trend_2': {'diversity': True, 'trends': True, 'slots_trend': 2},
            'colors_1': {'diversity': True, 'other_colors': True, 'slots_color': 1},
            'colors_2': {'diversity': True, 'other_colors': True, 'slots_color': 2},
            'blend_affinity_0.25': {'blend': affinity, 'blend_weight': 0.25},
            'blend_affinity_0.5': {'blend': affinity, 'blend_weight': 0.5},
            'blend_cohort_0.25': {'blend': Cohort(data, 7.0, 500.0), 'blend_weight': 0.25},
            'blend_cohort_0.5': {'blend': Cohort(data, 7.0, 500.0), 'blend_weight': 0.5},
        }
        for name, options in variants.items():
            key = f'{window}/{name}'
            if key in results:
                continue
            selector = Selector(data, scorer, name, **options)
            tracker = SeasonTracker(data)
            results.save(key, {'segments': evaluate(data, requests, selector, known, on_result=tracker), 'tracking': tracker.report()})
        run_cold(data, scorer, results, window, start_day, end_day, limit)
        del model, info, scorer
        torch.cuda.empty_cache()


def run_cold(data, scorer, results, window, start_day, end_day, limit, horizon=14):
    """Настоящий новый товар: первая продажа в этот день. Можно ли поднять его среди новинок без статистики продаж?"""
    key = f'{window}/cold_items'
    if key in results:
        return
    first_sale = np.full(data.n_items, 10**9)
    np.minimum.at(first_sale, data.item_ids, data.item_days)
    requests = [r for r in requests_for(data, start_day, end_day, None) if r.segment == 'warm']
    rng = np.random.default_rng(42)
    types = data.categories['tpg2']
    hits, random_hits, type_hits, total, pool_sizes = 0, 0.0, 0, 0, []
    current = None
    for request in requests:
        pool = np.flatnonzero((first_sale >= request.day) & (first_sale < request.day + horizon))
        target = [item for item in request.target if first_sale[item] == request.day]
        if not target or len(pool) < 11:
            continue
        if request.day != current:
            scorer.begin_day(request.day)
            current = request.day
        scores = scorer.score(request)[pool]
        top = pool[np.argsort(-scores)[:TOP_K]]
        total += len(target)
        hits += len(set(top.tolist()) & set(target))
        random_hits += len(target) * TOP_K / len(pool)
        own_types = np.bincount(types[request.history_items] + 1, minlength=types.max() + 2) if len(request.history_items) else np.zeros(types.max() + 2)
        by_type = own_types[types[pool] + 1] + rng.random(len(pool)) * 0.5
        type_top = pool[np.argsort(-by_type)[:TOP_K]]
        type_hits += len(set(type_top.tolist()) & set(target))
        pool_sizes.append(len(pool))
    results.save(key, {'targets': total, 'neural_recall': hits / max(total, 1), 'random_recall': random_hits / max(total, 1), 'type_history_recall': type_hits / max(total, 1), 'median_pool': float(np.median(pool_sizes)) if pool_sizes else None})


class InterestTracker:
    """Сезонный товар и его покупатели: доля в выдаче и в покупках отдельно для тех, кто уже брал такое, и для остальных."""

    GROUPS = {'Шорты': ('tpg1', 'Шорты'), 'Куртки': ('tpg1', 'Куртки'), 'Плавание': ('tpg1', 'Плавание'), 'Футбол': ('sport', 'футбол'), 'Туризм': ('sport', 'туризм'), 'Лыжи': ('sport', 'горные лыжи,сноубординг')}

    def __init__(self, data):
        self.flags = {name: data.items[column].to_numpy(dtype=object) == value for name, (column, value) in self.GROUPS.items()}
        self.rows = defaultdict(lambda: np.zeros(4))

    def __call__(self, request, top, target):
        month = int(month_of(request.day)) + 1
        period = 'cold' if month in (11, 12, 1, 2) else 'warm' if month in (5, 6, 7, 8) else None
        if period is None:
            return
        for name, flag in self.flags.items():
            fan = int(flag[request.history_items].sum()) >= 2
            self.rows[period, name, fan] += (1, flag[top].sum() / max(len(top), 1), flag[target].sum() / max(len(target), 1), flag[top].any())

    def report(self) -> dict:
        return {f'{period}/{name}/{"fan" if fan else "other"}': {'requests': int(row[0]), 'share_recommended': round(row[1] / row[0], 4), 'share_bought': round(row[2] / row[0], 4), 'lists_with_group': round(row[3] / row[0], 4)} for (period, name, fan), row in sorted(self.rows.items())}


def run_interest(data, device, output, limit, config):
    results = Results(output / 'interest.json')
    for window, (start, end) in WINDOWS.items():
        if window in results:
            continue
        start_day, end_day = to_day(start), to_day(end)
        requests = [r for r in requests_for(data, start_day, end_day, limit) if r.segment == 'warm']
        model, info, meta = fit(data, start_day, config, device)
        tracker = InterestTracker(data)
        evaluate(data, requests, NeuralScorer(window, model, info, device, config['history']), on_result=tracker)
        results.save(window, tracker.report())
        del model, info
        torch.cuda.empty_cache()


def segment_flags(details, flags) -> dict:
    segments = np.array([row[0] for row in details])
    return {'warm': segments == 'warm', 'new_customer': segments == 'new_customer', 'anonymous': segments == 'anonymous', 'online': np.array(flags, dtype=bool)}


def measured(data, requests, scorer, known):
    """Метрики по сегментам и построчные значения для парного сравнения."""
    details, online = [], []
    tracker = SeasonTracker(data)

    def on_result(request, top, target):
        online.append(request.online)
        tracker(request, top, target)

    segments = evaluate(data, requests, scorer, known, details, on_result)
    return {'segments': segments, 'tracking': tracker.report()}, {'recall': np.array([row[1] for row in details]), 'ndcg': np.array([row[2] for row in details]), 'flags': segment_flags(details, online)}


def compare(first, second) -> dict:
    result = {}
    for name, chosen in first['flags'].items():
        if chosen.any():
            result[name] = {metric: paired_bootstrap(first[metric][chosen], second[metric][chosen]) for metric in ('recall', 'ndcg')}
    return result


def run_final(data, device, output, config):
    """Единственный прогон выбранной схемы на нетронутом периоде: все запросы без выборки, все сравнения парные."""
    results = Results(output / 'final_test.json')
    start_day, end_day = to_day(TEST[0]), to_day(TEST[1])
    everyone = build_requests(data, start_day, end_day)
    known = known_items(data, start_day)
    identified = [r for r in everyone if r.customer >= 0]
    anonymous = [r for r in everyone if r.customer < 0]
    raw = {}
    simple = [Base(data, 'pop_hl3', 3.0), Cohort(data, 7.0, 500.0), Affinity(data, Cohort(data, 7.0, 500.0), 0.5, 0.5, 1095.0)]
    for scorer in simple:
        row, raw[scorer.name] = measured(data, identified, scorer, known)
        results.save(scorer.name, row)
        results.save(f'{scorer.name}/anonymous', measured(data, anonymous, scorer, known)[0])
    model, info, meta = fit(data, start_day, config, device)
    results.save('training', meta)
    scorer = NeuralScorer('neural', model, info, device, config['history'])
    affinity = Affinity(data, Cohort(data, 7.0, 500.0), 0.5, 0.5, 1095.0)
    frame = pd.DataFrame({'basket_id': data.baskets[data.item_days < start_day], 'tpg2': data.items.tpg2.to_numpy(dtype=object)[data.item_ids[data.item_days < start_day]]})
    complements = complementary_types(frame)
    plans = {'neural': {}, 'neural_blend': {'blend': affinity, 'blend_weight': 0.25}, 'neural_diversity': {'diversity': True}, 'neural_list': {'blend': affinity, 'blend_weight': 0.25, 'diversity': True, 'complements': complements, 'slots_complement': 1, 'other_colors': True, 'slots_color': 1}}
    for name, options in plans.items():
        row, raw[name] = measured(data, identified, Selector(data, scorer, name, **options) if options else scorer, known)
        results.save(name, row)
    pairs = {}
    for neural_name in plans:
        for other in simple:
            pairs[f'{neural_name}_vs_{other.name}'] = compare(raw[neural_name], raw[other.name])
    pairs['neural_blend_vs_neural'] = compare(raw['neural_blend'], raw['neural'])
    pairs['neural_list_vs_neural'] = compare(raw['neural_list'], raw['neural'])
    results.save('pairs', pairs)
    warm = [r for r in identified if r.segment == 'warm']
    for lag in (1, 7):
        subset = [r for r in warm if r.history_days[-1] >= r.day - lag]
        scorer.lags = {'history': 0, 'popularity': 0, 'cohort': 0}
        fresh_row, fresh = measured(data, subset, scorer, known)
        scorer.lags = {'history': lag, 'popularity': 0, 'cohort': 0}
        stale_row, stale = measured(data, subset, scorer, known)
        results.save(f'recent/{lag}', {'requests': len(subset), 'fresh': fresh_row['segments']['warm'], 'stale': stale_row['segments']['warm'], 'difference': compare(fresh, stale)['warm']})
    for lag in (1, 7):
        scorer.lags = {'history': 0, 'popularity': lag, 'cohort': 0}
        row, stale = measured(data, identified, scorer, known)
        results.save(f'popularity/{lag}', {'segments': row['segments'], 'difference': compare(raw['neural'], stale)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/study'))
    parser.add_argument('--limit', type=int, default=12000)
    parser.add_argument('--stage', choices=['variants', 'freshness', 'age', 'post', 'interest', 'final'], required=True)
    parser.add_argument('--config', default='{}', help='Выбранная конфигурация для этапов после сравнения вариантов')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = load_dataset(args.prepared)
    config = {**DEFAULTS, **BASE, **json.loads(args.config)}
    if args.stage == 'variants':
        run_variants(data, device, args.output, args.limit, seeds=[42, 7, 123])
    if args.stage == 'freshness':
        run_freshness(data, device, args.output, args.limit, config)
    if args.stage == 'age':
        run_weight_age(data, device, args.output, args.limit, config)
    if args.stage == 'post':
        run_postprocess(data, device, args.output, args.limit, config)
    if args.stage == 'interest':
        run_interest(data, device, args.output, args.limit, config)
    if args.stage == 'final':
        run_final(data, device, args.output, config)


if __name__ == '__main__':
    main()
