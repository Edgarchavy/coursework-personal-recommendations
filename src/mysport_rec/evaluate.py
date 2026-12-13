"""Единая оценка по времени: все алгоритмы получают одни и те же запросы и видят только прошлое."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

UNKNOWN_AGE = 'unknown'
AGE_BANDS = ['under18', '18-24', '25-34', '35-44', '45-54', '55-64', '65plus', UNKNOWN_AGE]
SEXES = ['female', 'male', 'unknown']
ONLINE_CHANNELS = {'online', 'website', 'imshop', 'online_unknown'}
TOP_K = 10
ACTIVE_DAYS = 60  # кандидат продавался за этот срок; замена исторических остатков, которых в данных нет


def day_number(values) -> np.ndarray:
    return (pd.Series(pd.to_datetime(values)).dt.normalize() - pd.Timestamp('2000-01-01')).dt.days.to_numpy()


def to_day(text: str) -> int:
    return int((pd.Timestamp(text) - pd.Timestamp('2000-01-01')).days)


@dataclass
class Dataset:
    items: pd.DataFrame
    item_index: dict
    item_days: np.ndarray  # день, позиция товара, покупатель (-1 — аноним), корзина, сегмент
    item_ids: np.ndarray
    customers: np.ndarray
    baskets: np.ndarray
    sex: np.ndarray  # индекс в SEXES для каждой строки
    age: np.ndarray  # индекс в AGE_BANDS для каждой строки
    online: np.ndarray
    n_items: int
    n_customers: int
    customer_ids: np.ndarray = None
    stores: np.ndarray = None
    product_ids: np.ndarray = None
    categories: dict = field(default_factory=dict)
    history_days: list = field(default_factory=list)
    history_items: list = field(default_factory=list)


def load_dataset(prepared: Path) -> Dataset:
    items = pd.read_parquet(prepared / 'items.parquet')
    items = items[~items.is_packaging].reset_index(drop=True)
    index = {item: position for position, item in enumerate(items.item_id)}
    available = set(pq.read_schema(prepared / 'purchases.parquet').names)
    wanted = ['customer_id', 'item_id', 'event_time', 'basket_id', 'age_band_at_event', 'channel', 'store_id', 'product_id']
    purchases = pd.read_parquet(prepared / 'purchases.parquet', columns=[column for column in wanted if column in available])
    purchases = purchases[purchases.item_id.isin(index)].sort_values('event_time', kind='stable')
    customers_table = pd.read_parquet(prepared / 'customers.parquet').set_index('customer_id')
    customer_codes, customer_values = pd.factorize(purchases.customer_id, sort=True)  # анонимы получают -1
    sex_by_customer = customers_table.sex.reindex(customer_values).fillna('unknown').map({s: i for i, s in enumerate(SEXES)}).to_numpy()
    sex = np.where(customer_codes >= 0, sex_by_customer[np.clip(customer_codes, 0, None)], SEXES.index('unknown'))
    age = purchases.age_band_at_event.map({a: i for i, a in enumerate(AGE_BANDS)}).fillna(AGE_BANDS.index(UNKNOWN_AGE)).astype(int).to_numpy()
    dataset = Dataset(items=items, item_index=index, item_days=day_number(purchases.event_time), item_ids=purchases.item_id.map(index).to_numpy(),
                      customers=customer_codes, baskets=pd.factorize(purchases.basket_id)[0], sex=sex, age=age,
                      online=purchases.channel.isin(ONLINE_CHANNELS).to_numpy(), n_items=len(items), n_customers=len(customer_values),
                      customer_ids=np.asarray(customer_values))
    if 'store_id' in available:
        dataset.stores = pd.factorize(purchases.store_id)[0]
    if 'product_id' in available:
        dataset.product_ids = purchases.product_id.to_numpy()
    for column in ('tg', 'tpg1', 'tpg2', 'brand', 'gender', 'season', 'sport', 'year', 'color'):
        codes, _ = pd.factorize(items[column], sort=True)
        dataset.categories[column] = codes
    days = [[] for _ in range(dataset.n_customers)]
    products = [[] for _ in range(dataset.n_customers)]
    for customer, day, item in zip(dataset.customers, dataset.item_days, dataset.item_ids):
        if customer >= 0:
            days[customer].append(day)
            products[customer].append(item)
    dataset.history_days = days
    dataset.history_items = products
    return dataset


@dataclass
class Request:
    """Запрос на момент дня day: всё, что сервис знает до покупки."""
    day: int
    customer: int  # -1 — аноним
    sex: int
    age: int
    online: bool
    history_days: np.ndarray
    history_items: np.ndarray
    target: np.ndarray
    store: int = -1

    @property
    def segment(self) -> str:
        if self.customer < 0:
            return 'anonymous'
        return 'warm' if len(self.history_items) else 'new_customer'


def build_requests(data: Dataset, start: int, end: int, limit_per_segment: int | None = None, seed: int = 42) -> list[Request]:
    mask = (data.item_days >= start) & (data.item_days < end)
    by_visit = defaultdict(list)
    for position in np.flatnonzero(mask):
        customer = data.customers[position]
        key = (data.item_days[position], customer, -1) if customer >= 0 else (data.item_days[position], -1, data.baskets[position])
        by_visit[key].append(position)
    requests = []
    for (day, customer, _), positions in by_visit.items():
        target = np.unique(data.item_ids[positions])
        first = positions[0]
        if customer >= 0:
            cut = bisect_left(data.history_days[customer], day)
            history_days = np.asarray(data.history_days[customer][:cut], dtype=np.int32)
            history_items = np.asarray(data.history_items[customer][:cut], dtype=np.int32)
        else:
            history_days = history_items = np.empty(0, dtype=np.int32)
        store = int(data.stores[first]) if data.stores is not None else -1
        requests.append(Request(int(day), int(customer), int(data.sex[first]), int(data.age[first]), bool(data.online[positions].any()), history_days, history_items, target, store))
    if limit_per_segment:
        rng = np.random.default_rng(seed)
        grouped = defaultdict(list)
        for request in requests:
            grouped[request.segment].append(request)
        requests = []
        for members in grouped.values():
            chosen = rng.permutation(len(members))[:limit_per_segment]
            requests.extend(members[i] for i in chosen)
    requests.sort(key=lambda r: r.day)
    return requests


class ActiveCatalog:
    """Что можно рекомендовать в этот день: продавалось за последние ACTIVE_DAYS дней."""

    def __init__(self, data: Dataset):
        self.days, self.items = data.item_days, data.item_ids
        self.n_items = data.n_items

    def mask(self, day: int) -> np.ndarray:
        start, end = np.searchsorted(self.days, [day - ACTIVE_DAYS, day])
        result = np.zeros(self.n_items, dtype=bool)
        result[self.items[start:end]] = True
        return result


def evaluate(data: Dataset, requests: list[Request], scorer, first_sale_before: np.ndarray | None = None, details: list | None = None, on_result=None, catalog_lag: int = 0) -> dict:
    """first_sale_before — товары с продажами до границы обучения: остальные считаются новыми."""
    catalog = ActiveCatalog(data)
    discount = 1 / np.log2(np.arange(2, TOP_K + 2))
    totals = defaultdict(lambda: defaultdict(float))
    recommended = defaultdict(set)
    current_day, mask = None, None
    for request in requests:
        if request.day != current_day:
            current_day = request.day
            mask = catalog.mask(current_day - catalog_lag)
            scorer.begin_day(current_day)
        seen = set(request.history_items.tolist())
        target = np.array([item for item in request.target if item not in seen], dtype=np.int32)
        if not len(target):
            totals[request.segment]['only_repeat_targets'] += 1
            continue
        scores = np.asarray(scorer.score(request), dtype=np.float64).copy()
        scores[~mask] = -np.inf
        if len(request.history_items):
            scores[request.history_items] = -np.inf
        if hasattr(scorer, 'select'):  # выдача с квотами и местами под другие источники
            top = np.asarray(scorer.select(request, scores), dtype=np.int64)
        else:
            top = np.argpartition(-scores, TOP_K)[:TOP_K]
            top = top[np.argsort(-scores[top])]
            top = top[np.isfinite(scores[top])]
        if on_result is not None:
            on_result(request, top, target)
        hits = np.isin(top, target)
        ideal = discount[:min(TOP_K, len(target))].sum()
        if details is not None:
            details.append((request.segment, hits.sum() / len(target), (discount[:len(top)] * hits).sum() / ideal))
        slices = [request.segment]
        if request.segment == 'warm':
            n_days = len(np.unique(request.history_days))
            slices.append('warm_1_day' if n_days == 1 else 'warm_2_4_days' if n_days < 5 else 'warm_5plus_days')
        if request.online:
            slices.append('online')
        for name in slices:
            bucket = totals[name]
            bucket['requests'] += 1
            bucket['recall'] += hits.sum() / len(target)
            bucket['ndcg'] += (discount[:len(top)] * hits).sum() / ideal
            bucket['hit'] += float(hits.any())
            recommended[name].update(top.tolist())
            if first_sale_before is not None:
                fresh = target[~first_sale_before[target]]
                if len(fresh):
                    bucket['new_item_targets'] += len(fresh)
                    bucket['new_item_hits'] += np.isin(top, fresh).sum()
    result = {}
    for name, bucket in totals.items():
        count = bucket['requests']
        if not count:
            continue
        row = {'requests': int(count), 'recall@10': bucket['recall'] / count, 'ndcg@10': bucket['ndcg'] / count, 'hit@10': bucket['hit'] / count,
               'coverage_items': len(recommended[name]), 'only_repeat_requests': int(bucket['only_repeat_targets'])}
        if bucket['new_item_targets']:
            row['new_item_recall@10'] = bucket['new_item_hits'] / bucket['new_item_targets']
            row['new_item_targets'] = int(bucket['new_item_targets'])
        result[name] = row
    return result
