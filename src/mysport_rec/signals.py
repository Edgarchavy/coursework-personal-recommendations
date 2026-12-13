"""Сигналы без обучения: размер покупателя, похожие, сопутствующие, всплески, подавление купленного."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

ONE_SIZE = {'O/S', 'OS', 'ONE SIZE'}
SIZE_MIN_LINES = 2
SIZE_COVERAGE = 0.8
NUMBER = re.compile(r'\d+(?:\.\d+)?')


def normalize_size(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().upper().replace(',', '.')
    return text or None


@dataclass
class SizeProfile:
    """Набор вероятных размеров по категории: подбор не сводится к одному числу."""
    by_category: dict

    def probable(self, category) -> dict:
        return self.by_category.get(category, {})


def build_size_profile(lines: list[tuple], half_life: float = 730.0, today: int = 0) -> SizeProfile:
    """lines: (день, категория, размер); системы размеров разных категорий не смешиваются."""
    weights = defaultdict(Counter)
    counts = Counter()
    for day, category, size in lines:
        size = normalize_size(size)
        if not size or size in ONE_SIZE or category is None:
            continue
        weights[category][size] += 0.5 ** (max(today - day, 0) / half_life)
        counts[category] += 1
    result = {}
    for category, sizes in weights.items():
        if counts[category] < SIZE_MIN_LINES:
            continue  # одна покупка ещё не говорит о размере: могла быть подарком
        total = sum(sizes.values())
        chosen, covered = {}, 0.0
        for size, weight in sizes.most_common():
            chosen[size] = weight / total
            covered += weight / total
            if covered >= SIZE_COVERAGE:
                break
        result[category] = chosen
    return SizeProfile(result)


@lru_cache(maxsize=4096)
def size_range(label: str | None) -> tuple[float, float] | None:
    """'48-50' -> (48, 50), '42' -> (42, 42). Буквенные размеры сравниваются только точным совпадением."""
    if not label:
        return None
    numbers = [float(value) for value in NUMBER.findall(label)]
    if not numbers or not re.fullmatch(r'[\d.\-/ ()]+', label):
        return None
    return min(numbers), max(numbers)


def fits(size: str, probable, tolerance: float = 0.0) -> bool:
    if size in probable:
        return True
    current = size_range(size)
    if current is None:
        return False
    for other in probable:
        known = size_range(other)
        if known and current[0] - tolerance <= known[1] and known[0] - tolerance <= current[1]:
            return True
    return False


def size_weight(size: str, probable: dict) -> float:
    """Вес размера в наборе покупателя; диапазон получает лучший вес из пересекающихся размеров."""
    if size in probable:
        return probable[size]
    return max((weight for other, weight in probable.items() if fits(size, [other])), default=0.0)


def choose_sku(item_skus: pd.DataFrame | list[dict], probable: dict, available: dict, strict: bool = False) -> tuple[dict | None, str]:
    """Возвращает доступный SKU и статус: matches, sizeless, unknown, other_size.

    Угаданный размер товар не скрывает: без подходящего размера отдаётся SKU со статусом other_size,
    а выдача опускает такой товар ниже. strict — размер выбран покупателем явно, тогда другого размера нет: None.
    """
    in_stock = [sku for sku in item_skus if available.get(sku['product_id'], 0) > 0]
    if not in_stock:
        return None, 'out_of_stock'
    sized = [sku for sku in in_stock if normalize_size(sku.get('size_rb')) and normalize_size(sku.get('size_rb')) not in ONE_SIZE]
    if not sized:
        return max(in_stock, key=lambda sku: available[sku['product_id']]), 'sizeless'
    if not probable:
        return max(sized, key=lambda sku: available[sku['product_id']]), 'unknown'
    best = [sku for sku in sized if fits(normalize_size(sku.get('size_rb')), probable)]
    if not best:
        if strict:
            return None, 'size_missing'
        return max(sized, key=lambda sku: available[sku['product_id']]), 'other_size'
    return max(best, key=lambda sku: (size_weight(normalize_size(sku.get('size_rb')), probable), available[sku['product_id']])), 'matches'


def complementary_types(baskets: pd.DataFrame, min_support: int = 200, top: int = 6) -> dict:
    """Какие типы докупают к типу A. Направленно: P(B|A) и поправка на общую популярность B (lift)."""
    frame = baskets.dropna(subset=['tpg2'])[['basket_id', 'tpg2']].drop_duplicates()
    sizes = frame.groupby('basket_id').tpg2.transform('size')
    multi = frame[(sizes >= 2) & (sizes <= 8)]
    total = frame.basket_id.nunique()
    type_count = frame.tpg2.value_counts()
    pairs = multi.merge(multi, on='basket_id')
    pairs = pairs[pairs.tpg2_x != pairs.tpg2_y]
    together = pairs.groupby(['tpg2_x', 'tpg2_y']).size().rename('n').reset_index()
    together = together[together.n >= min_support].copy()
    if together.empty:
        return {}
    together['confidence'] = together.n / together.tpg2_x.map(type_count)
    together['lift'] = together.confidence / (together.tpg2_y.map(type_count) / total)
    together = together[together.lift > 1.2]
    result = {}
    for source, group in together.groupby('tpg2_x'):
        ranked = group.sort_values('lift', ascending=False).head(top)
        result[source] = [(row.tpg2_y, float(row.lift)) for row in ranked.itertuples()]
    return result


def type_repeat_rates(lines: pd.DataFrame) -> dict:
    """Как часто покупатель снова берёт тот же тип в течение 90 дней: расходникам повтор разрешён, куртке нет."""
    frame = lines.dropna(subset=['customer_id', 'tpg2'])[['customer_id', 'tpg2', 'day']].drop_duplicates().sort_values(['customer_id', 'tpg2', 'day'])
    gap = frame.groupby(['customer_id', 'tpg2']).day.diff()
    frame = frame.assign(soon=(gap > 0) & (gap <= 90))
    counts = frame.groupby('tpg2').soon.agg(['sum', 'size'])
    return (counts['sum'] / counts['size']).to_dict()


def detect_trends(lines: pd.DataFrame, today: int, recent: int = 7, baseline: int = 28, min_customers: int = 15, min_ratio: float = 2.0) -> list[dict]:
    """Всплеск типа: число разных покупателей за неделю против обычной недели; один оптовик тренд не создаёт."""
    frame = lines[(lines.day >= today - recent - baseline) & (lines.day < today)].dropna(subset=['customer_id', 'tpg2'])
    now = frame[frame.day >= today - recent].groupby('tpg2').customer_id.nunique()
    before = frame[frame.day < today - recent].groupby('tpg2').customer_id.nunique() * recent / baseline
    trends = []
    for type_name, customers in now.items():
        expected = float(before.get(type_name, 0.0))
        # Сглаживание защищает от роста с малой базы: 0 -> 15 покупателей не равно бесконечному росту.
        ratio = (customers + 1) / (expected + 5)
        if customers >= min_customers and ratio >= min_ratio:
            trends.append({'type': type_name, 'customers': int(customers), 'expected': round(expected, 1), 'ratio': round(ratio, 2)})
    return sorted(trends, key=lambda row: -row['ratio'])


def similar_items(index: int, vectors: np.ndarray, categories: dict, limit: int = 50) -> np.ndarray:
    """Похожие по карточке: тот же верхний тип и совместимый пол, затем близость текста и атрибутов."""
    scores = vectors @ vectors[index]
    same_group = categories['tg'] == categories['tg'][index]
    gender = categories['gender']
    compatible = (gender == gender[index]) | (gender < 0) | (gender[index] < 0) | (categories['gender_unisex'] | categories['gender_unisex'][index])
    scores = scores + 0.3 * (categories['tpg2'] == categories['tpg2'][index]) + 0.1 * (categories['brand'] == categories['brand'][index])
    scores[~(same_group & compatible)] = -np.inf
    scores[index] = -np.inf
    order = np.argpartition(-scores, min(limit, len(scores) - 1))[:limit]
    order = order[np.isfinite(scores[order])]
    return order[np.argsort(-scores[order])]


def co_purchases(baskets: np.ndarray, items: np.ndarray, days: np.ndarray, until: int, models: np.ndarray, decay_days: float | None = 365.0,
                 max_basket: int = 10, keep: int = 200) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Совместные покупки на уровне товара: товар → (соседи, оценка, число чеков), лучшие первыми.

    Оценка — взвешенное число чеков с A и B, делённое на корень популярности B: иначе везде будут носки и пакеты.
    Свежие чеки весят больше (полураспад decay_days). Чеки больше max_basket моделей — опт или покупка на всю семью, их пропускаем.
    Другие цвета той же модели соседями не считаются.
    """
    mask = days < until
    frame = pd.DataFrame({'basket': baskets[mask], 'item': items[mask], 'day': days[mask]}).drop_duplicates(['basket', 'item'])
    sizes = frame.groupby('basket').item.transform('size')
    frame = frame[(sizes >= 2) & (sizes <= max_basket)]
    weight = np.ones(len(frame)) if decay_days is None else np.power(0.5, (until - frame.day.to_numpy()) / decay_days)
    frame = frame.assign(weight=weight)
    pairs = frame.merge(frame[['basket', 'item']], on='basket', suffixes=('', '_other'))
    pairs = pairs[models[pairs.item.to_numpy()] != models[pairs.item_other.to_numpy()]]
    if pairs.empty:
        return {}
    together = pairs.groupby(['item', 'item_other']).weight.agg(['sum', 'size']).reset_index()
    item_baskets = frame.groupby('item').weight.sum()
    together['score'] = together['sum'].to_numpy() / np.sqrt(item_baskets.reindex(together.item_other).to_numpy())
    together = together.sort_values(['item', 'score'], ascending=[True, False])
    owners = together.item.to_numpy()
    bounds = np.flatnonzero(np.diff(owners)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(owners)]
    others, scores, counts = together.item_other.to_numpy(), together.score.to_numpy(), together['size'].to_numpy()
    return {int(owners[s]): (others[s:min(e, s + keep)], scores[s:min(e, s + keep)], counts[s:min(e, s + keep)]) for s, e in zip(starts, ends)}
