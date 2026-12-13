"""Сборка личного списка покупателя с историей: места, квоты, размер, возвраты, магазин покупателя, несколько моделей.

Каждый запрос считается один раз: оценки модели и смесь с интересами общие, варианты отличаются сборкой списка
или историей покупателя. Цели у всех вариантов одни и те же — товары визита, которых покупатель раньше не брал,
поэтому сравнения парные. Варианты выбираются на периоде настройки, выбранный один раз проверяется на итоговом тесте.

Наличие на прошлые даты неизвестно, поэтому «есть размер покупателя» считается по размерам товара, проданным
за последние 60 дней, — так же, как список кандидатов.

    python -m mysport_rec.list_study --stage choose
    python -m mysport_rec.list_study --stage ensemble
    python -m mysport_rec.list_study --stage confirm --options '{"complement": "cooc"}'
    python -m mysport_rec.list_study --stage profile --profiles premium-demo     # профиль правил: точность, цена, бренды
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import TEST, VALIDATION, Affinity, Cohort
from .cycles import CycleRules
from .cycle_study import OUTERWEAR, sizes_of_lines
from .evaluate import ACTIVE_DAYS, AGE_BANDS, SEXES, TOP_K, Request, build_requests, day_number, load_dataset, to_day
from .neural import DEFAULTS, NeuralScorer, paired_bootstrap
from .signals import ONE_SIZE, build_size_profile, co_purchases, complementary_types, fits, normalize_size, type_repeat_rates
from .rules import cycle_settings
from .study import BASE, Results, fit

WINDOWS = {'choose': VALIDATION, 'confirm': TEST}
CONFIG = {'use_ids': False, 'half_life': 7.0, 'use_long_popularity': True}  # схема рабочей модели
# Как в service.py на 25.11.2026.
SAME_TYPE_DAYS, SAME_TYPE_PENALTY, REPEAT_ALLOWED_RATE, BLEND_WEIGHT = 30, np.log(5.0), 0.15, 0.25
SIZE_CANDIDATES, SLOT_COLOR_HISTORY, SLOT_COMPLEMENT_DAYS = 300, 20, 90
CYCLE_STRENGTH = float(np.log(5.0))
NEVER = 10**9
CURRENT = dict(complement='types', complement_slots=1, color=True, size_penalty=float(np.log(2.0)), type_quota=3, brand_quota=5,
               history='full', store=0.0, ensemble=False)
VARIANTS = {
    'current': {},
    'no_complement': {'complement': 'none'},
    'cooc_1': {'complement': 'cooc'},
    'cooc_2': {'complement': 'cooc', 'complement_slots': 2},
    'no_color': {'color': False},
    'size_0': {'size_penalty': 0.0},
    'size_log4': {'size_penalty': float(np.log(4.0))},
    'size_hide': {'size_penalty': float('inf')},
    'type_quota_2': {'type_quota': 2},
    'type_quota_4': {'type_quota': 4},
    'no_quotas': {'type_quota': 99, 'brand_quota': 99},
    'returns_clean': {'history': 'clean'},
    'store_0.1': {'store': 0.1},
    'store_0.25': {'store': 0.25},
}
SEEDS = (42, 7, 123)


def history_positions(data) -> list[np.ndarray]:
    """Номера строк покупок каждого покупателя в порядке времени — параллельно data.history_items."""
    positions = np.flatnonzero(data.customers >= 0)
    order = positions[np.argsort(data.customers[positions], kind='stable')]
    bounds = np.flatnonzero(np.diff(data.customers[order])) + 1
    groups = np.split(order, bounds)
    result = [np.empty(0, dtype=np.int64) for _ in range(data.n_customers)]
    for group in groups:
        if len(group):
            result[int(data.customers[group[0]])] = group
    return result


def return_days(data, prepared: Path) -> np.ndarray:
    """День возврата каждой строки покупки (NEVER — не возвращали). Возврат относится к последней покупке того же SKU тем же покупателем."""
    result = np.full(len(data.item_ids), NEVER, dtype=np.int64)
    returns = pd.read_parquet(prepared / 'returns.parquet', columns=['customer_id', 'product_id', 'event_time']).dropna(subset=['customer_id'])
    code = {customer: index for index, customer in enumerate(data.customer_ids)}
    returns = returns.assign(customer=returns.customer_id.map(code), day=day_number(returns.event_time)).dropna(subset=['customer'])
    returns['customer'] = returns.customer.astype(np.int64)
    lines = pd.DataFrame({'pos': np.arange(len(data.item_ids)), 'customer': data.customers.astype(np.int64), 'product': data.product_ids, 'day': data.item_days.astype(np.int64)})
    lines = lines[lines.customer >= 0]
    matched = pd.merge_asof(returns.rename(columns={'product_id': 'product'}).sort_values('day'), lines.sort_values('day'), on='day', by=['customer', 'product'], direction='backward')
    matched = matched.dropna(subset=['pos'])
    np.minimum.at(result, matched.pos.astype(np.int64).to_numpy(), matched.day.astype(np.int64).to_numpy())
    return result


class Context:
    """Всё, что считается раз в день и одинаково для вариантов."""

    def __init__(self, data, prepared: Path, start_day: int):
        self.data = data
        items = data.items
        self.types = items.tpg2.to_numpy(dtype=object)
        self.tpg1 = items.tpg1.to_numpy(dtype=object)
        self.brands = items.brand.to_numpy(dtype=object)
        self.models = pd.factorize(items.model_id)[0]
        self.by_type = pd.Series(np.arange(len(self.types))).groupby(self.types).apply(np.asarray).to_dict()
        self.by_model = defaultdict(list)
        for index, model in enumerate(self.models):
            self.by_model[model].append(index)
        self.positions = history_positions(data)
        self.returned = return_days(data, prepared)
        self.sizes = np.array([normalize_size(size) for size in sizes_of_lines(data, prepared)], dtype=object)
        before = data.item_days < start_day
        lines = pd.DataFrame({'customer_id': np.where(data.customers[before] >= 0, data.customers[before], np.nan), 'day': data.item_days[before],
                              'tpg2': self.types[data.item_ids[before]], 'basket_id': data.baskets[before]})
        self.repeat_rates = type_repeat_rates(lines.dropna(subset=['customer_id']))
        self.complements = complementary_types(lines)
        self.together = co_purchases(data.baskets, data.item_ids, data.item_days, start_day, self.models)
        self.cycles = CycleRules(self.types, items.gender.to_numpy(dtype=object), OUTERWEAR, CYCLE_STRENGTH)
        self.n_stores = int(data.stores.max()) + 1

    def begin_day(self, day: int):
        data = self.data
        start, end = np.searchsorted(data.item_days, [day - ACTIVE_DAYS, day])
        self.active = np.zeros(data.n_items, dtype=bool)
        self.active[data.item_ids[start:end]] = True
        # Размеры, продававшиеся за 60 дней, — замена остатков на прошлую дату.
        frame = pd.DataFrame({'item': data.item_ids[start:end], 'size': self.sizes[start:end]}).dropna()
        frame = frame[~frame['size'].isin(ONE_SIZE)].drop_duplicates()
        self.sold_sizes = frame.groupby('item')['size'].apply(list).to_dict()
        stores = data.stores[start:end]
        keep = stores >= 0
        weights = 0.5 ** ((day - data.item_days[start:end][keep]) / 7.0)
        self.store_popularity = np.bincount(stores[keep] * data.n_items + data.item_ids[start:end][keep], weights=weights,
                                            minlength=self.n_stores * data.n_items).reshape(self.n_stores, data.n_items)

    def size_status(self, item: int, probable: dict) -> str:
        sizes = self.sold_sizes.get(item)
        if not sizes:
            return 'sizeless'
        if not probable:
            return 'unknown'
        return 'matches' if any(fits(size, probable) for size in sizes) else 'other_size'


def ranks_of(values: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(values))
    ranks[np.argsort(-values)] = np.arange(len(values))
    return ranks


class Scorer:
    """Оценки как в сервисе: смесь рангов нейросети и интересов, порядок из смеси, значения из нейросети, затем подавление и цикл."""

    def __init__(self, context: Context, neurals: list[NeuralScorer], affinity: Affinity):
        self.context, self.neurals, self.affinity = context, neurals, affinity

    def begin_day(self, day):
        for neural in self.neurals:
            neural.begin_day(day)
        self.affinity.begin_day(day)

    def history(self, request: Request, mode: str) -> tuple[Request, np.ndarray]:
        if request.customer < 0:
            return request, np.empty(0, dtype=np.int64)
        positions = self.context.positions[request.customer][:len(request.history_items)]
        if mode == 'clean':
            keep = self.context.returned[positions] >= request.day  # возврат после дня запроса ещё неизвестен
            request = Request(request.day, request.customer, request.sex, request.age, request.online, request.history_days[keep], request.history_items[keep], request.target, request.store)
            positions = positions[keep]
        return request, positions

    def scores(self, request: Request, ensemble: bool, store_weight: float, positions: np.ndarray, cycles: CycleRules | None = None) -> tuple[np.ndarray, dict]:
        context = self.context
        cycles = cycles or context.cycles
        if request.customer < 0:  # без карты — как в сервисе: что сейчас покупают покупатели без карты
            return np.log(self.affinity.base.probabilities(SEXES.index('unknown'), AGE_BANDS.index('unknown')) + 1e-9), {}
        neurals = self.neurals if ensemble else self.neurals[:1]
        neural = np.mean([np.asarray(model.score(request), dtype=np.float64) for model in neurals], axis=0)
        if not len(request.history_items):
            return neural, {}
        interests = np.asarray(self.affinity.score(request), dtype=np.float64)
        mixed = (1 - BLEND_WEIGHT - store_weight) / (60 + ranks_of(neural)) + BLEND_WEIGHT / (60 + ranks_of(interests))
        if store_weight:
            stores = self.context.data.stores[positions]
            stores = stores[stores >= 0]
            if len(stores):
                home = Counter(stores.tolist()).most_common(1)[0][0]
                mixed = mixed + store_weight / (60 + ranks_of(context.store_popularity[home]))
            else:
                mixed = mixed + store_weight / (60 + ranks_of(interests))
        scores = np.empty(len(neural))
        scores[np.argsort(-mixed)] = np.sort(neural)[::-1]
        base = scores.copy()
        for item, day in zip(request.history_items.tolist(), request.history_days.tolist()):
            type_name = context.types[item]
            if request.day - day <= SAME_TYPE_DAYS and context.repeat_rates.get(type_name, 0) < REPEAT_ALLOWED_RATE:
                related = context.by_type.get(type_name)
                if related is not None:
                    scores[related] = base[related] - SAME_TYPE_PENALTY
        lowered = cycles.items(request.history_days, request.history_items, request.day)
        scores = cycles.apply(scores, request.history_days, request.history_items, request.day)
        return scores, lowered


class RuleApplier:
    """Правила профиля как в сервисе: множители в пределах, порог соответствия, «не показывать», свой бренд покупателя.

    Маски правил без условия own_brand считаются один раз; own_brand — на каждый запрос по брендам его истории.
    """

    def __init__(self, rules, catalog, today):
        from dataclasses import replace
        from .rules import EXCLUDE, LIMITS, rule_mask
        self.rules, self.catalog, self.limits, self.exclude = rules, catalog, LIMITS, EXCLUDE
        self.items = []
        for rule in rules.rules:
            if not rule.active(today):
                continue
            plain = replace(rule, match={key: value for key, value in rule.match.items() if key != 'own_brand'})
            self.items.append((rule, rule_mask(plain, catalog, rules.groups)))
        self.brands = catalog.brand.astype(str)
        days, strength = cycle_settings(rules, catalog)
        self.cycles = CycleRules(catalog.tpg2, catalog.gender, days, strength)

    def apply(self, scores: np.ndarray, scenario: str, own: set) -> tuple[np.ndarray, np.ndarray]:
        if not self.rules.enabled:
            return scores, np.ones(len(scores))
        factor, hidden = np.ones(len(scores)), np.zeros(len(scores), dtype=bool)
        mine = np.isin(self.brands, list(own)) if own else np.zeros(len(scores), dtype=bool)
        for rule, mask in self.items:
            if 'scenarios' in rule.match and scenario not in rule.match['scenarios']:
                continue
            if 'own_brand' in rule.match:
                mask = mask & (mine == bool(rule.match['own_brand']))
            if rule.multiplier == self.exclude:
                hidden |= mask
            else:
                factor[mask] *= rule.multiplier
        factor = np.clip(factor, *self.limits)
        finite = np.isfinite(scores) & ~hidden
        best = scores[finite].max() if finite.any() else 0.0
        lift = np.where((factor > 1) & (scores < best + np.log(self.rules.relevance_floor)), 1.0, factor)
        result = scores + np.log(lift)
        result[hidden] = -np.inf
        return result, lift


def prepare_order(context: Context, request: Request, scores: np.ndarray, positions: np.ndarray) -> tuple[list[int], set]:
    """Лучшие 600 кандидатов и те из лучших 300, у кого нет размера покупателя, — общие для вариантов с одной историей."""
    order = np.argpartition(-scores, 600)[:600]
    order = order[np.argsort(-scores[order])]
    order = [int(i) for i in order if np.isfinite(scores[i])]
    rows = [(int(day), context.tpg1[item], context.sizes[position]) for day, item, position in zip(request.history_days, request.history_items, positions)]
    profile = build_size_profile(rows, today=request.day)
    other_size = {index for index in order[:SIZE_CANDIDATES] if context.size_status(index, profile.probable(context.tpg1[index])) == 'other_size'}
    return order, other_size


def assemble(context: Context, request: Request, scores: np.ndarray, lowered: dict, prepared: tuple, options: dict, lift: np.ndarray | None = None) -> tuple[list[int], dict]:
    """Список из 10 как в сервисе: поправка на размер у лучших 300, квоты с добором, места под другой цвет и сопутствующий."""
    order, other_size = prepared
    boost_limit = options.get('boost_limit', TOP_K)
    boosted = 0
    if options['size_penalty']:
        head = order[:SIZE_CANDIDATES]
        adjusted = {index: scores[index] - (options['size_penalty'] if index in other_size else 0.0) for index in head}
        head = [index for index in head if np.isfinite(adjusted[index])]
        order = sorted(head, key=lambda index: -adjusted[index]) + order[SIZE_CANDIDATES:]
    chosen, taken, models, brands, types = [], set(), set(), defaultdict(int), defaultdict(int)
    for use_type, use_brand in ((True, True), (False, True), (False, False)):
        for index in order:
            if len(chosen) >= TOP_K:
                break
            if index in taken or context.models[index] in models:
                continue
            if use_brand and brands[context.brands[index]] >= options['brand_quota']:
                continue
            if use_type and types[context.types[index]] >= options['type_quota']:
                continue
            is_boosted = lift is not None and lift[index] > 1
            if is_boosted and boosted >= boost_limit:  # квота поднятых правилами не ослабляется, как в сервисе
                continue
            boosted += int(is_boosted)
            chosen.append(index)
            taken.add(index)
            models.add(context.models[index])
            brands[context.brands[index]] += 1
            types[context.types[index]] += 1
        if len(chosen) >= TOP_K:
            break
    extra, sources = [], {}

    def usable(index):
        return np.isfinite(scores[index]) and index not in taken and context.models[index] not in models and index not in lowered

    def take(index, source):
        extra.append(index)
        taken.add(index)
        models.add(context.models[index])
        sources[index] = source

    if options['color']:
        recent = request.history_items[-SLOT_COLOR_HISTORY:].tolist()
        candidates = [other for item in recent for other in context.by_model[context.models[item]] if usable(other)]
        if candidates:
            take(max(candidates, key=lambda i: scores[i]), 'color')
    recent = request.history_items[request.history_days >= request.day - SLOT_COMPLEMENT_DAYS][::-1].tolist()
    if options['complement'] == 'types' and recent:
        wanted = []
        for item in recent:
            wanted += [name for name, _ in context.complements.get(context.types[item], [])[:2] if name not in wanted]
        added = 0
        for name in wanted:
            candidates = [i for i in context.by_type.get(name, []) if usable(i)]
            if candidates:
                take(max(candidates, key=lambda i: scores[i]), 'complement')
                added += 1
                if added >= options['complement_slots']:
                    break
    elif options['complement'] == 'cooc' and recent:
        together = defaultdict(float)
        for item in recent:
            if item in context.together:
                others, values, counts = context.together[item]
                for other, value, count in zip(others.tolist(), values.tolist(), counts.tolist()):
                    if count >= 2:
                        together[other] += value
        candidates = [i for i in together if usable(i)]
        if candidates:
            candidates = np.array(candidates)
            cooc = ranks_of(np.array([together[i] for i in candidates]))
            mine = ranks_of(scores[candidates])
            for index in candidates[np.argsort(-(1 / (10 + cooc) + 1 / (10 + mine)))][:options['complement_slots']].tolist():
                if usable(index):
                    take(index, 'complement')
    if extra:
        chosen = chosen[:TOP_K - len(extra)] + extra
    return chosen, sources


class Tally:
    def __init__(self, business=None):
        self.recall, self.ndcg, self.hit, self.online = [], [], [], []
        self.items = set()
        self.slot_shown, self.slot_hits = Counter(), Counter()
        self.business = business  # цена, группы брендов и товарные группы для описания состава списка
        self.price, self.hit_value, self.shares = [], [], defaultdict(list)

    def add(self, chosen, target, request, sources):
        if self.business is not None:
            price = self.business['price'][chosen] if len(chosen) else np.array([np.nan])
            self.price.append(np.nanmean(price) if np.isfinite(price).any() else np.nan)
            hits = [index for index in chosen if index in set(target.tolist())]
            self.hit_value.append(float(np.nansum(self.business['price'][hits])) if hits else 0.0)
            for name, flags in self.business['flags'].items():
                self.shares[name].append(float(flags[chosen].mean()) if len(chosen) else 0.0)
        discount = 1 / np.log2(np.arange(2, TOP_K + 2))
        hits = np.isin(np.array(chosen, dtype=np.int64), target)
        ideal = discount[:min(TOP_K, len(target))].sum()
        self.recall.append(hits.sum() / len(target))
        self.ndcg.append((discount[:len(chosen)] * hits).sum() / ideal)
        self.hit.append(float(hits.any()))
        self.online.append(request.online)
        self.items.update(chosen)
        for index, source in sources.items():
            self.slot_shown[source] += 1
            self.slot_hits[source] += int(index in set(target.tolist()))

    def summary(self) -> dict:
        row = {'requests': len(self.recall), 'recall@10': float(np.mean(self.recall)), 'ndcg@10': float(np.mean(self.ndcg)), 'hit@10': float(np.mean(self.hit)),
               'coverage_items': len(self.items)}
        online = np.array(self.online)
        if online.any():
            row['online_recall@10'] = float(np.array(self.recall)[online].mean())
        row['slots'] = {source: {'shown': self.slot_shown[source], 'hit_rate': round(self.slot_hits[source] / max(self.slot_shown[source], 1), 4)} for source in self.slot_shown}
        if self.business is not None:
            row['mean_list_price'] = round(float(np.nanmean(self.price)), 2)
            row['hit_value_per_1000'] = round(float(np.mean(self.hit_value)) * 1000, 0)  # сумма цен угаданных товаров на 1000 показов
            row['shares'] = {name: round(float(np.mean(values)), 4) for name, values in self.shares.items()}
        return row


def evaluate_variants(context: Context, scorer: Scorer, requests: list[Request], variants: dict, log_every: int = 2000, business=None) -> dict[str, Tally]:
    tallies = {name: Tally(business) for name in variants}
    current_day = None
    started = time.time()
    for number, request in enumerate(requests):
        if request.day != current_day:
            current_day = request.day
            context.begin_day(current_day)
            scorer.begin_day(current_day)
        seen = set(request.history_items.tolist())
        target = np.array([item for item in request.target if item not in seen], dtype=np.int64)
        if not len(target):
            continue
        cache = {}
        for name, options in variants.items():
            applier = options.get('rules')
            key = (options['history'], options['store'], options['ensemble'], id(applier))
            if key not in cache:
                visible, positions = scorer.history(request, options['history'])
                scores, lowered = scorer.scores(visible, options['ensemble'], options['store'], positions, applier.cycles if applier else None)
                scores = scores.copy()
                scores[~context.active] = -np.inf
                scores[request.history_items] = -np.inf  # купленное не показываем, в том числе возвращённое: цели у вариантов одни
                lift = None
                if applier is not None:
                    scenario = 'anonymous' if request.customer < 0 else 'history' if len(visible.history_items) else 'profile'
                    own = {str(brand) for brand in context.brands[visible.history_items]} if len(visible.history_items) else set()
                    scores, lift = applier.apply(scores, scenario, own)
                cache[key] = (visible, scores, lowered, prepare_order(context, visible, scores, positions), lift)
            visible, scores, lowered, prepared, lift = cache[key]
            chosen, sources = assemble(context, visible, scores, lowered, prepared, options, lift)
            tallies[name].add(chosen, target, request, sources)
        if log_every and (number + 1) % log_every == 0:
            print(f'{number + 1}/{len(requests)} за {time.time() - started:.0f} с', flush=True)
    return tallies


def pairs(tallies: dict[str, Tally], reference: str) -> dict:
    result = {}
    base = tallies[reference]
    for name, tally in tallies.items():
        if name == reference:
            continue
        result[name] = {metric: paired_bootstrap(np.array(getattr(tally, metric)), np.array(getattr(base, metric))) for metric in ('recall', 'ndcg')}
    return result


def returns_profile(context: Context, requests: list[Request]) -> dict:
    """Сколько возвратов в истории запросов и как часто цель визита — ранее возвращённый товар."""
    with_returns, returned_targets, targets = 0, 0, 0
    for request in requests:
        positions = context.positions[request.customer][:len(request.history_items)]
        returned = context.returned[positions] < request.day
        with_returns += bool(returned.any())
        gone = set(request.history_items[returned].tolist())
        kept = set(request.history_items[~returned].tolist())
        targets += len(request.target)
        returned_targets += len([item for item in request.target if item in gone and item not in kept])
    return {'requests': len(requests), 'requests_with_returned_lines': with_returns, 'share': round(with_returns / max(len(requests), 1), 4),
            'target_items': targets, 'targets_previously_returned': returned_targets}


def run_profiles(data, prepared: Path, context: Context, scorer: Scorer, results, start_day: int, end_day: int, limit: int | None, profile_ids: list[str], base: dict):
    """Профили правил против выдачи без правил на трёх видах покупателей: точность и состав списка. base — сборка списка."""
    from .profiles import BUILTIN, Profiles
    from .rules import parse_ruleset
    from .service import build_catalog
    economics = pd.read_parquet(prepared / 'item_economics.parquet').set_index('item_id')
    catalog = build_catalog(data.items, economics)
    today = (pd.Timestamp('2000-01-01') + pd.Timedelta(days=start_day)).date()
    store = Profiles(Path('artifacts/profiles'), BUILTIN)
    variants = {'none': dict(base)}
    flags = {'obuv_odezhda': np.isin(catalog.tg, ['Обувь', 'Одежда']), 'accessories': catalog.tg == 'Аксессуары', 'equipment': catalog.tg == 'Инвентарь'}
    for profile_id in profile_ids:
        rules = parse_ruleset(store.get(profile_id)['rules'])
        applier = RuleApplier(rules, catalog, today)
        variants[profile_id] = {**base, 'rules': applier, 'boost_limit': max(1, int(rules.max_boosted_share * TOP_K)),
                                'brand_quota': max(1, int(np.ceil(rules.max_brand_share * TOP_K)))}
        for group in rules.groups.values():
            if group['field'] == 'brands':
                flags[f"brand:{group['name']}"] = np.isin(catalog.brand.astype(str), group['values'])
    business = {'price': catalog.price, 'flags': flags}
    everyone = build_requests(data, start_day, end_day, limit_per_segment=limit)
    for segment in ('warm', 'new_customer', 'anonymous'):
        requests = [r for r in everyone if r.segment == segment]
        tallies = evaluate_variants(context, scorer, requests, variants, business=business)
        for name, tally in tallies.items():
            results.save(f'{segment}/{name}', {'segments': {segment: tally.summary()}})
        results.save(f'{segment}/pairs', pairs(tallies, 'none'))


def run(stage: str, prepared: Path, output: Path, limit: int | None, options_text: str | None, profile_ids: list[str] | None = None):
    data = load_dataset(prepared)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    window = WINDOWS['confirm' if stage in ('confirm', 'profile_confirm') else 'choose']
    start_day, end_day = to_day(window[0]), to_day(window[1])
    results = Results(output / f'list_{stage}.json')
    config = {**DEFAULTS, **BASE, **CONFIG}
    seeds = SEEDS if stage == 'ensemble' else SEEDS[:1]
    neurals = []
    for seed in seeds:
        model, info, meta = fit(data, start_day, {**config, 'seed': seed}, device)
        results.save(f'training/s{seed}', meta)
        neurals.append(NeuralScorer(f's{seed}', model, info, device, config['history']))
    context = Context(data, prepared, start_day)
    affinity = Affinity(data, Cohort(data, 7.0, 500.0), 0.5, 0.5, 1095.0)
    scorer = Scorer(context, neurals, affinity)
    requests = [r for r in build_requests(data, start_day, end_day, limit_per_segment=limit) if r.customer >= 0 and len(r.history_items)]
    results.save('returns', returns_profile(context, requests))
    chosen = {**CURRENT, **json.loads(options_text or '{}')}
    if stage in ('profile', 'profile_confirm'):
        results.save('base_options', chosen)
        run_profiles(data, prepared, context, scorer, results, start_day, end_day, limit, profile_ids, chosen)
        return
    if stage == 'choose':
        variants = {name: {**CURRENT, **change} for name, change in VARIANTS.items()}
    elif stage == 'ensemble':
        variants = {'current': dict(CURRENT), 'ensemble3': {**CURRENT, 'ensemble': True}}
    else:
        variants = {'current': dict(CURRENT), 'chosen': chosen}
        results.save('chosen_options', chosen)
    started = time.time()
    tallies = evaluate_variants(context, scorer, requests, variants)
    for name, tally in tallies.items():
        results.save(name, {'segments': {'warm': tally.summary()}})
    results.save('pairs', pairs(tallies, 'current'))
    if stage == 'ensemble':
        timing = []
        request = requests[len(requests) // 2]
        scorer.begin_day(request.day)
        for ensemble in (False, True):
            began = time.perf_counter()
            for _ in range(50):
                scorer.scores(request, ensemble, 0.0, context.positions[request.customer][:len(request.history_items)])
            timing.append((time.perf_counter() - began) / 50 * 1000)
        results.save('timing_ms', {'one_model': round(timing[0], 2), 'three_models': round(timing[1], 2), 'device': device})
    results.save('seconds', round(time.time() - started, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/study'))
    parser.add_argument('--stage', choices=['choose', 'check', 'ensemble', 'confirm', 'profile', 'profile_confirm'], required=True,
                        help='check — сочетание изменений из --options на периоде настройки, confirm — то же один раз на итоговом тесте')
    parser.add_argument('--profiles', default='premium-demo', help='для profile: id профилей через запятую')
    parser.add_argument('--options', help='для check, confirm и profile: изменения относительно текущей сборки, JSON')
    parser.add_argument('--limit', type=int, default=20000, help='запросов на сегмент; 0 — все')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.stage, args.prepared, args.output, args.limit or None, args.options, args.profiles.split(','))


if __name__ == '__main__':
    main()
