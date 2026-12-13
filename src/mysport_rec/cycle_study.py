"""Проверка «цикла покупки» на зимах: опускать ли тип, который тот же человек купил меньше цикла назад.

Варианты выбираются на зиме 2024/25 (модель обучена до 24.10.2024), выбранный один раз проверяется на зиме 2025/26.
Выдача повторяет сервис: нейросеть, смесь с интересами покупателя, запрет типа на 30 дней, квоты разнообразия.

    python -m mysport_rec.cycle_study --stage choose
    python -m mysport_rec.cycle_study --stage confirm --variant <имя>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import Affinity, Cohort
from .cycles import GROWING, CycleRules, default_cycles, repeat_profile
from .evaluate import Request, build_requests, evaluate, load_dataset, to_day
from .experiments import SeasonTracker
from .neural import DEFAULTS, NeuralScorer
from .signals import type_repeat_rates
from .study import BASE, Results, Selector, compare, fit, known_items, segment_flags

WINDOWS = {'choose': ('2024-10-24', '2025-03-01'), 'confirm': ('2025-10-24', '2026-03-01')}
CONFIG = {'use_ids': False, 'half_life': 7.0, 'use_long_popularity': True}  # схема рабочей модели
WINTER_JACKETS = ('Куртка утеплённая', 'Куртка-пуховик')
OUTERWEAR = {'Куртка утеплённая': 365, 'Куртка-пуховик': 365, 'Ветровка': 365, 'Куртка-софтшелл': 365, 'Ботинки': 365, 'Сапоги': 365}
SAME_TYPE_DAYS, SAME_TYPE_PENALTY, REPEAT_ALLOWED_RATE, BLEND_WEIGHT = 30, np.log(5.0), 0.15, 0.25  # как в service.py


class ServiceLike:
    """Оценки как в сервисе до правил админки: порядок из смеси, значения из нейросети, затем запреты."""

    def __init__(self, name, data, neural, affinity, repeat_rates, cycles: CycleRules | None):
        self.name, self.data, self.neural, self.affinity, self.cycles = name, data, neural, affinity, cycles
        self.types = data.items.tpg2.to_numpy(dtype=object)
        self.repeat_rates = repeat_rates
        self.by_type = pd.Series(np.arange(len(self.types))).groupby(self.types).apply(np.asarray).to_dict()

    def begin_day(self, day):
        self.neural.begin_day(day)
        self.affinity.begin_day(day)

    def score(self, request: Request) -> np.ndarray:
        neural = np.asarray(self.neural.score(request), dtype=np.float64)
        if not len(request.history_items):
            return neural
        interests = np.asarray(self.affinity.score(request), dtype=np.float64)
        ranks, other = np.empty(len(neural)), np.empty(len(neural))
        ranks[np.argsort(-neural)] = np.arange(len(neural))
        other[np.argsort(-interests)] = np.arange(len(neural))
        mixed = (1 - BLEND_WEIGHT) / (60 + ranks) + BLEND_WEIGHT / (60 + other)
        scores = np.empty(len(neural))
        scores[np.argsort(-mixed)] = np.sort(neural)[::-1]
        base = scores.copy()
        for item, day in zip(request.history_items.tolist(), request.history_days.tolist()):
            type_name = self.types[item]
            if request.day - day <= SAME_TYPE_DAYS and self.repeat_rates.get(type_name, 0) < REPEAT_ALLOWED_RATE:
                related = self.by_type.get(type_name)
                if related is not None:
                    scores[related] = base[related] - SAME_TYPE_PENALTY
        if self.cycles is not None:
            scores = self.cycles.apply(scores, request.history_days, request.history_items, request.day)
        return scores


class JacketTracker:
    """Покупатели, купившие зимнюю куртку (не подростковую) за год до запроса: сколько курток им показали и угадали ли."""

    def __init__(self, data):
        self.types = data.items.tpg2.to_numpy(dtype=object)
        self.genders = data.items.gender.to_numpy(dtype=object)
        self.jacket = np.isin(self.types, WINTER_JACKETS)
        self.rows = []

    def __call__(self, request, top, target):
        if not len(request.history_items):
            return
        recent = (request.history_days >= request.day - 365)
        bought = request.history_items[recent]
        own = [item for item in bought.tolist() if self.jacket[item] and self.genders[item] not in GROWING]
        if not own:
            return
        target_jacket = bool(self.jacket[target].any())
        self.rows.append((int(self.jacket[top].sum()), target_jacket, float(np.isin(top, target).sum() / len(target))))

    def report(self) -> dict:
        if not self.rows:
            return {}
        shown, bought, recall = (np.array(column) for column in zip(*self.rows))
        return {'requests': len(self.rows), 'jackets_in_top_mean': round(float(shown.mean()), 3), 'with_jacket_share': round(float((shown > 0).mean()), 3),
                'bought_jacket_share': round(float(bought.mean()), 3), 'recall@10': round(float(recall.mean()), 4)}


def sizes_of_lines(data, prepared: Path) -> np.ndarray:
    skus = pd.read_parquet(prepared / 'skus.parquet', columns=['product_id', 'size_rb']).set_index('product_id').size_rb
    return pd.Series(data.product_ids).map(skus).to_numpy(dtype=object)


def variants(data, start_day, prepared: Path) -> dict:
    """Наборы типов и сила. Умолчания по данным считаются только по покупкам до начала периода."""
    before = data.item_days < start_day
    lines = pd.DataFrame({'customer_id': np.where(data.customers[before] >= 0, data.customers[before], np.nan), 'day': data.item_days[before],
                          'tpg2': data.items.tpg2.to_numpy(dtype=object)[data.item_ids[before]], 'gender': data.items.gender.to_numpy(dtype=object)[data.item_ids[before]],
                          'size': sizes_of_lines(data, prepared)[before]})
    from_data = default_cycles(repeat_profile(lines, start_day))
    return {
        'none': ({}, 0.0),
        'outerwear_log2': (OUTERWEAR, float(np.log(2.0))),
        'outerwear_log5': (OUTERWEAR, float(np.log(5.0))),
        'outerwear_log20': (OUTERWEAR, float(np.log(20.0))),
        'data_log2': (from_data, float(np.log(2.0))),
        'data_log5': (from_data, float(np.log(5.0))),
    }, lines


def run(stage: str, variant: str | None, prepared: Path, output: Path, limit: int | None):
    data = load_dataset(prepared)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = Results(output / f'cycles_{stage}.json')
    start, end = WINDOWS[stage]
    start_day, end_day = to_day(start), to_day(end)
    plans, lines = variants(data, start_day, prepared)
    if stage == 'confirm':
        plans = {name: plans[name] for name in ('none', variant)}
    config = {**DEFAULTS, **BASE, **CONFIG}
    model, info, meta = fit(data, start_day, config, device)
    results.save('training', meta)
    neural = NeuralScorer('neural', model, info, device, config['history'])
    affinity = Affinity(data, Cohort(data, 7.0, 500.0), 0.5, 0.5, 1095.0)
    repeat_rates = type_repeat_rates(lines.dropna(subset=['customer_id']))
    requests = [r for r in build_requests(data, start_day, end_day, limit_per_segment=limit) if r.customer >= 0 and len(r.history_items)]
    known = known_items(data, start_day)
    types, genders = data.items.tpg2.to_numpy(dtype=object), data.items.gender.to_numpy(dtype=object)
    raw = {}
    for name, (cycles, strength) in plans.items():
        rules = CycleRules(types, genders, cycles, strength) if strength else None
        selector = Selector(data, ServiceLike(name, data, neural, affinity, repeat_rates, rules), name, diversity=True)
        jackets = JacketTracker(data)
        row, raw[name] = measured_with(data, requests, selector, known, jackets)
        row['jackets'] = jackets.report()
        row['cycle_types'] = len(cycles)
        results.save(name, row)
    results.save('pairs', {name: compare(raw[name], raw['none']) for name in raw if name != 'none'})


def measured_with(data, requests, scorer, known, extra):
    """measured из study, плюс свой учёт курток."""
    details, online = [], []
    tracker = SeasonTracker(data)

    def on_result(request, top, target):
        online.append(request.online)
        tracker(request, top, target)
        extra(request, top, target)

    segments = evaluate(data, requests, scorer, known, details, on_result)
    return {'segments': segments, 'tracking': tracker.report()}, {'recall': np.array([row[1] for row in details]), 'ndcg': np.array([row[2] for row in details]), 'flags': segment_flags(details, online)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/study'))
    parser.add_argument('--stage', choices=list(WINDOWS), required=True)
    parser.add_argument('--variant', help='для confirm: выбранный вариант')
    parser.add_argument('--limit', type=int, default=20000, help='запросов на сегмент; 0 — все')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.stage, args.variant, args.prepared, args.output, args.limit or None)


if __name__ == '__main__':
    main()
