"""Цикл повторной покупки: через сколько дней тот же человек снова покупает такой же тип товара.

Одной картой часто пользуется семья, поэтому «тот же человек» — это та же карта, тот же пол товара и похожий размер.
Подростковые товары с другим размером — покупка на вырост, а не повтор.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .signals import size_range

HORIZONS = (90, 180, 365, 730)
GROWING = {'Подростковый'}  # дети растут: повтором считается только тот же размер
SIZE_TOLERANCE = 2.0  # 48 и 50 по российской шкале — ещё тот же человек
MIN_BUYERS = 300
CYCLE_MAX_RATE = 0.06  # тип с циклом: тот же человек повторяет за цикл реже, чем в 6% случаев
CYCLE_CHOICES = (365, 180)  # проверяются от длинного к короткому


def same_size(first, second, growing: bool) -> bool:
    if first is None or second is None or first != first or second != second:
        return False
    first, second = str(first).strip().upper(), str(second).strip().upper()
    if first == second:
        return True
    if growing:
        return False
    a, b = size_range(first), size_range(second)
    return bool(a and b and a[0] - SIZE_TOLERANCE <= b[1] and b[0] - SIZE_TOLERANCE <= a[1])


def same_person(gender_a, size_a, gender_b, size_b) -> bool:
    """Тот же пол товара и похожий размер. Без размера (рюкзак, мяч) — только тот же пол."""
    if gender_a != gender_b:
        return False
    no_size = lambda value: value is None or value != value or str(value).strip().upper() in ('', 'O/S', 'ONE SIZE')
    if no_size(size_a) and no_size(size_b):
        return True
    return same_size(size_a, size_b, gender_a in GROWING)


def repeat_profile(lines: pd.DataFrame, last_day: int) -> pd.DataFrame:
    """Для каждого типа: доля первых покупок, после которых тот же человек купил этот тип снова в пределах горизонта.

    lines: customer_id, day, tpg2, gender, size. Берутся первые покупки типа, за которыми есть 730 дней наблюдения.
    """
    frame = lines.dropna(subset=['customer_id', 'tpg2'])[['customer_id', 'day', 'tpg2', 'gender', 'size']]
    frame = frame.sort_values('day').drop_duplicates()
    first = frame.drop_duplicates(['customer_id', 'tpg2'])
    first = first[first.day <= last_day - max(HORIZONS)]
    later = frame.merge(first, on=['customer_id', 'tpg2'], suffixes=('', '_0'))
    later = later[later.day > later.day_0 + 3]  # та же неделя — скорее обмен размера, чем повтор
    person = [same_person(g0, s0, g, s) for g0, s0, g, s in zip(later.gender_0, later['size_0'], later.gender, later['size'])]
    later = later.assign(gap=later.day - later.day_0, person=person)
    gap_any = later.groupby(['customer_id', 'tpg2']).gap.min()
    gap_person = later[later.person].groupby(['customer_id', 'tpg2']).gap.min()
    first = first.set_index(['customer_id', 'tpg2'])
    first['gap_any'] = gap_any.reindex(first.index)
    first['gap_person'] = gap_person.reindex(first.index)
    rows = {}
    for type_name, group in first.groupby(level='tpg2'):
        row = {'buyers': len(group)}
        for horizon in HORIZONS:
            row[f'person_{horizon}'] = float((group.gap_person <= horizon).mean())
            row[f'any_{horizon}'] = float((group.gap_any <= horizon).mean())
        rows[type_name] = row
    return pd.DataFrame.from_dict(rows, orient='index').sort_values('buyers', ascending=False)


def default_cycles(profile: pd.DataFrame) -> dict[str, int]:
    """Цикл типа: самый длинный срок, за который тот же человек повторяет покупку реже CYCLE_MAX_RATE.

    Расходники (носки, футболки) цикла не получают: их докупают постоянно, и это решает модель.
    """
    result = {}
    for type_name, row in profile.iterrows():
        if row.buyers < MIN_BUYERS:
            continue
        for days in CYCLE_CHOICES:
            if row[f'person_{days}'] < CYCLE_MAX_RATE:
                result[str(type_name)] = days
                break
    return result


UNISEX = 'Мужской, Женский'


class CycleRules:
    """Опускает товары типа с циклом, если тот же человек купил такой тип меньше цикла дней назад.

    Тот же человек при выдаче — тот же пол товара (унисекс совпадает с любым взрослым полом).
    Подростковые покупки не опускают ничего: следующий размер нужен через год.
    """

    def __init__(self, types: np.ndarray, genders: np.ndarray, cycles: dict[str, int], strength: float | dict[str, float]):
        # strength — на сколько опустить оценку (логарифм множителя), одна на всё или своя для каждого типа.
        self.types, self.genders, self.cycles = types, genders, dict(cycles)
        self.strength = strength if isinstance(strength, dict) else {type_name: float(strength) for type_name in self.cycles}
        self.by_type: dict[str, np.ndarray] = {}
        for type_name in self.cycles:
            self.by_type[type_name] = np.flatnonzero(types == type_name)

    def items(self, days, items, today: int) -> dict[int, float]:
        """Какие товары опустить для покупателя с такой историей и насколько."""
        chosen = {}
        for day, item in zip(np.asarray(days).tolist(), np.asarray(items).tolist()):
            type_name = self.types[item]
            cycle = self.cycles.get(type_name)
            gender = self.genders[item]
            if cycle is None or today - day > cycle or gender in GROWING:
                continue
            candidates = self.by_type[type_name]
            if candidates.size == 0:
                continue
            if gender == UNISEX or not isinstance(gender, str):
                match = np.array([g not in GROWING for g in self.genders[candidates]], dtype=bool)
            else:
                match = np.array([g == gender or g == UNISEX for g in self.genders[candidates]], dtype=bool)
            power = self.strength.get(type_name, 0.0)
            for index in candidates[match].tolist():
                chosen[index] = max(chosen.get(index, 0.0), power)
        return chosen

    def apply(self, scores: np.ndarray, days, items, today: int) -> np.ndarray:
        if not self.cycles:
            return scores
        hit = {index: power for index, power in self.items(days, items, today).items() if index < len(scores) and power > 0}
        if hit:
            scores = scores.copy()
            indices = np.fromiter(hit, dtype=np.int64)
            scores[indices] -= np.fromiter(hit.values(), dtype=np.float64)
        return scores
