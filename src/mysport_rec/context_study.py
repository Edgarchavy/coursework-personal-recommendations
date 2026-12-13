"""Блок «С этим покупают» на карточке товара: угадывает ли он, что ещё лежит в том же чеке.

Запрос — чек из двух и более моделей. Товар на карточке — самая дорогая позиция чека: ради неё, скорее всего, и пришли.
Цель — остальные модели того же чека. Блок — 6 товаров, как на сайте. Статистика считается только по чекам до начала периода.
Варианты выбираются на периоде настройки, выбранный один раз проверяется на итоговом тесте.

    python -m mysport_rec.context_study --stage choose
    python -m mysport_rec.context_study --stage confirm --variant <имя>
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

from .baselines import TEST, VALIDATION
from .evaluate import ACTIVE_DAYS, Request, load_dataset, to_day
from .experiments import Base
from .neural import DEFAULTS, NeuralScorer, paired_bootstrap
from .signals import co_purchases, complementary_types
from .study import BASE, fit

WINDOWS = {'choose': VALIDATION, 'confirm': TEST}
CONFIG = {'use_ids': False, 'half_life': 7.0, 'use_long_popularity': True}
BLOCK = 6
MAX_BASKET = 10  # большие чеки — опт или семья на весь сезон, связь товаров в них слабая


def basket_requests(data, prepared: Path, start: int, end: int, limit: int | None, seed: int = 42):
    """Чеки периода: товар на карточке, цели, покупатель и его история до дня чека."""
    lines = pd.read_parquet(prepared / 'purchases.parquet', columns=['basket_id', 'item_id', 'event_time', 'unit_price', 'customer_id'])
    lines = lines[lines.item_id.isin(data.item_index)]
    lines['day'] = (pd.to_datetime(lines.event_time) - pd.Timestamp('2000-01-01')).dt.days
    lines = lines[(lines.day >= start) & (lines.day < end)]
    lines['item'] = lines.item_id.map(data.item_index)
    models = pd.factorize(data.items.model_id)[0]
    lines['model'] = models[lines.item.to_numpy()]
    customer_index = {value: position for position, value in enumerate(data.customer_ids)}
    requests = []
    for basket, group in lines.groupby('basket_id', sort=False):
        group = group.drop_duplicates('item')
        if group.model.nunique() < 2 or group.model.nunique() > MAX_BASKET:
            continue
        anchor = group.sort_values('unit_price', ascending=False).iloc[0]
        target = group[group.model != anchor['model']]['item'].to_numpy(dtype=np.int64)
        customer = customer_index.get(anchor['customer_id'], -1) if isinstance(anchor['customer_id'], str) else -1
        day = int(anchor['day'])
        if customer >= 0:
            cut = np.searchsorted(data.history_days[customer], day)
            days = np.asarray(data.history_days[customer][:cut], dtype=np.int32)
            items = np.asarray(data.history_items[customer][:cut], dtype=np.int32)
        else:
            days = items = np.empty(0, dtype=np.int32)
        requests.append((Request(day, customer, 0, 0, False, days, items, target), int(anchor['item'])))
    if limit and len(requests) > limit:
        chosen = np.random.default_rng(seed).permutation(len(requests))[:limit]
        requests = [requests[i] for i in sorted(chosen)]
    requests.sort(key=lambda pair: pair[0].day)
    return requests


def fix_profiles(data, requests):
    """Пол и возраст покупателя берутся из строк данных, как в build_requests."""
    first_row = {}
    for position, customer in enumerate(data.customers):
        if customer >= 0 and customer not in first_row:
            first_row[customer] = position
    result = []
    for request, anchor in requests:
        if request.customer >= 0:
            row = first_row[request.customer]
            request = Request(request.day, request.customer, int(data.sex[row]), int(data.age[row]), False, request.history_days, request.history_items, request.target)
        result.append((request, anchor))
    return result


class CoPurchase:
    """Обёртка над signals.co_purchases для проверки: статистика только по чекам до начала периода."""

    def __init__(self, data, until: int, models, decay_days: float | None = None):
        self.neighbours = co_purchases(data.baskets, data.item_ids, data.item_days, until, models, decay_days, MAX_BASKET)


class Methods:
    def __init__(self, data, until, neural=None):
        self.data, self.neural = data, neural
        items = data.items
        self.models = pd.factorize(items.model_id)[0]
        self.types = items.tpg2.to_numpy(dtype=object)
        self.brands = items.brand.to_numpy(dtype=object)
        mask = data.item_days < until
        frame = pd.DataFrame({'basket_id': data.baskets[mask], 'tpg2': self.types[data.item_ids[mask]]})
        self.complements = complementary_types(frame)
        self.by_type = defaultdict(list)
        for index, value in enumerate(self.types):
            self.by_type[value].append(index)
        self.by_type = {key: np.array(value) for key, value in self.by_type.items()}
        self.popularity = Base(data, 'pop7', 7.0)
        self.cooc = CoPurchase(data, until, self.models)
        self.cooc_recent = CoPurchase(data, until, self.models, decay_days=365.0)
        self.day = None

    def begin_day(self, day):
        if day != self.day:
            self.day = day
            self.popularity.begin_day(day)
            start, end = np.searchsorted(self.data.item_days, [day - ACTIVE_DAYS, day])
            self.active = np.zeros(self.data.n_items, dtype=bool)
            self.active[self.data.item_ids[start:end]] = True
            if self.neural is not None:
                self.neural.begin_day(day)

    def _allowed(self, anchor, request):
        allowed = self.active.copy()
        allowed[self.models == self.models[anchor]] = False
        if len(request.history_items):
            allowed[request.history_items] = False
        return allowed

    def _by_types(self, types, order_score, allowed, per_type=1, taken=None):
        result, taken = [], list(taken or [])
        used_models = {self.models[i] for i in taken}
        for type_name in types:
            candidates = self.by_type.get(type_name)
            if candidates is None:
                continue
            candidates = candidates[allowed[candidates]]
            added = 0
            for index in candidates[np.argsort(-order_score[candidates])]:
                if self.models[index] in used_models:
                    continue
                result.append(int(index)); used_models.add(self.models[index]); added += 1
                if added >= per_type or len(taken) + len(result) >= BLOCK:
                    break
            if len(taken) + len(result) >= BLOCK:
                break
        return result

    def _cooc(self, source, anchor, allowed, order_score=None):
        if anchor not in source.neighbours:
            return []
        others, score, counts = source.neighbours[anchor]
        keep = allowed[others] & (counts >= 2)
        others, score = others[keep], score[keep]
        if order_score is not None and len(others):
            # Совместные покупки отбирают кандидатов, модель упорядочивает их под покупателя.
            ranks = np.empty(len(others)); ranks[np.argsort(-score)] = np.arange(len(others))
            mine = np.empty(len(others)); mine[np.argsort(-order_score[others])] = np.arange(len(others))
            score = 1 / (10 + ranks) + 1 / (10 + mine)
        result, used = [], set()
        for index in others[np.argsort(-score)]:
            if self.models[index] in used:
                continue
            result.append(int(index)); used.add(self.models[index])
            if len(result) >= BLOCK:
                break
        return result

    def run(self, name, request, anchor):
        allowed = self._allowed(anchor, request)
        popular = np.asarray(self.popularity.score(request), dtype=np.float64)
        types = [type_name for type_name, _ in self.complements.get(self.types[anchor], [])]
        personal = None
        if self.neural is not None and name.endswith('personal'):
            personal = np.asarray(self.neural.score(request), dtype=np.float64)
        if name == 'types_popular':  # как сейчас в сервисе: по одному самому популярному товару каждого сопутствующего типа
            chosen = self._by_types(types, popular, allowed)
        elif name == 'types_popular_2':  # как в старой таблице: по два товара из трёх типов
            chosen = self._by_types(types[:3], popular, allowed, per_type=2)
        elif name == 'types_personal':
            chosen = self._by_types(types, personal, allowed)
        elif name in ('cooc', 'cooc_recent'):
            chosen = self._cooc(self.cooc if name == 'cooc' else self.cooc_recent, anchor, allowed)
        elif name == 'cooc_personal':
            chosen = self._cooc(self.cooc_recent, anchor, allowed, personal)
        else:
            raise ValueError(name)
        if len(chosen) < BLOCK:  # добор: сопутствующие типы по популярности, затем просто популярное
            chosen += self._by_types(types, popular if personal is None else personal, allowed & ~np.isin(np.arange(len(allowed)), chosen), per_type=BLOCK, taken=chosen)
        if len(chosen) < BLOCK:
            rest = np.flatnonzero(allowed & ~np.isin(np.arange(len(allowed)), chosen))
            chosen += [int(i) for i in rest[np.argsort(-popular[rest])][:BLOCK - len(chosen)]]
        return chosen[:BLOCK]


def evaluate_methods(data, requests, methods: Methods, names):
    rows = {name: {'hit': [], 'recall': [], 'identified': [], 'items': set()} for name in names}
    for request, anchor in requests:
        methods.begin_day(request.day)
        target_models = set(methods.models[request.target].tolist())
        for name in names:
            chosen = methods.run(name, request, anchor)
            hit_models = target_models & {methods.models[i] for i in chosen}
            row = rows[name]
            row['hit'].append(float(bool(hit_models)))
            row['recall'].append(len(hit_models) / len(target_models))
            row['identified'].append(request.customer >= 0)
            row['items'].update(chosen)
    return rows


def summary(rows) -> dict:
    result = {}
    for name, row in rows.items():
        hit, recall, known = (np.array(row[key]) for key in ('hit', 'recall', 'identified'))
        result[name] = {'requests': int(len(hit)), 'hit@6': round(float(hit.mean()), 4), 'recall@6': round(float(recall.mean()), 4),
                        'hit@6_card': round(float(hit[known].mean()), 4) if known.any() else None, 'hit@6_anonymous': round(float(hit[~known].mean()), 4) if (~known).any() else None,
                        'coverage_items': len(row['items'])}
    return result


def run(stage, variant, prepared: Path, output: Path, limit: int | None):
    started = time.time()
    data = load_dataset(prepared)
    start, end = to_day(WINDOWS[stage][0]), to_day(WINDOWS[stage][1])
    requests = fix_profiles(data, basket_requests(data, prepared, start, end, limit))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {**DEFAULTS, **BASE, **CONFIG}
    model, info, meta = fit(data, start, config, device)
    neural = NeuralScorer('neural', model, info, device, config['history'])
    methods = Methods(data, start, neural)
    names = ['types_popular', 'types_popular_2', 'types_personal', 'cooc', 'cooc_recent', 'cooc_personal']
    if stage == 'confirm':
        names = ['types_popular', variant]
    rows = evaluate_methods(data, requests, methods, names)
    result = {'stage': stage, 'window': WINDOWS[stage], 'training': meta, 'seconds': round(time.time() - started), 'methods': summary(rows), 'pairs': {}}
    for name in names[1:]:
        result['pairs'][f'{name}_vs_types_popular'] = {metric: paired_bootstrap(np.array(rows[name][metric]), np.array(rows['types_popular'][metric])) for metric in ('hit', 'recall')}
    (output / f'context_{stage}.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(result['methods'], ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/study'))
    parser.add_argument('--stage', choices=list(WINDOWS), required=True)
    parser.add_argument('--variant')
    parser.add_argument('--limit', type=int, default=30000, help='чеков в выборке; 0 — все')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.stage, args.variant, args.prepared, args.output, args.limit or None)


if __name__ == '__main__':
    main()
