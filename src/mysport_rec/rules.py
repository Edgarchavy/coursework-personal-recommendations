"""Правила админки: множители по реквизитам товара, группам значений и сценарию покупателя.

Правила применяются после обязательных фильтров, поэтому обойти наличие и размер не могут.
Весь эффект ограничен: произведение множителей не выходит за пределы LIMITS.
Множитель 0 — исключение: такие товары не показываются нигде (личный список, популярное, похожие, «С этим покупают»).
Правило может быть бессрочным (без даты окончания): тогда оно действует, пока его не выключат или не удалят.
Группа — именованный набор значений одного реквизита («Топ-бренды»: Puma, Adidas, Nike), её можно указать в любом правиле.
Цена внутри своего типа (price_level) — дешёвая, средняя или дорогая треть цен товаров того же ТПГ2: носки за 30 и
кроссовки за 300 сравниваются каждый со своими. Условие own_brand зависит от покупателя: true — бренд он уже покупал,
false — ещё нет; так можно убрать незнакомый покупателю бюджетный бренд, не трогая тот, который он сам выбирает.
Цикл покупки — отдельный вид настройки: после покупки товара такого типа тот же человек (тот же пол товара) какое-то время
видит такие товары ниже. Это не продвижение, поэтому циклы работают и при выключенных правилах.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

LIMITS = (0.5, 1.5)
EXCLUDE = 0.0  # множитель правила «Не показывать»
FUNDING = {'own_margin', 'supplier'}
# Списки значений реквизитов товара: правило срабатывает, если значение товара входит в список.
LIST_CONDITIONS = {'brands': 'brand', 'tg': 'tg', 'tpg1': 'tpg1', 'tpg2': 'tpg2', 'gender': 'gender', 'season': 'season', 'year': 'year', 'item_ids': 'item_id'}
FLAG_CONDITIONS = {'premium': 'is_premium', 'new': 'is_new', 'super_price': 'is_super_price'}
PRICE_LEVELS = ('low', 'mid', 'high')
ITEM_CONDITIONS = set(LIST_CONDITIONS) | set(FLAG_CONDITIONS) | {'sport', 'groups', 'min_margin_class', 'min_price', 'max_price', 'price_level'}
# own_brand зависит от покупателя и одно правило не задаёт: нужен ещё хотя бы один признак товара.
CONDITIONS = ITEM_CONDITIONS | {'scenarios', 'own_brand'}
GROUP_FIELDS = set(LIST_CONDITIONS) | {'sport'}
# Кому показывать: покупатель без карты и анкеты, только анкета, есть история покупок.
SCENARIOS = {'anonymous', 'profile', 'history'}
# Цикл покупки: во сколько раз опустить такой же товар для того же человека.
CYCLE_POWERS = {'soft': 2.0, 'strong': 5.0, 'hide': 20.0}
CYCLE_CONDITIONS = set(LIST_CONDITIONS) - {'item_ids'} | {'sport', 'groups'}
CYCLE_DAYS = (30, 1095)


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    start: date
    end: date | None  # None — бессрочно
    multiplier: float
    match: dict = field(default_factory=dict)
    funding: str = 'own_margin'
    enabled: bool = True  # выключенное правило хранится, но не действует: удобно для проб

    def active(self, today: date) -> bool:
        return self.enabled and self.start <= today and (self.end is None or today <= self.end)


@dataclass(frozen=True)
class Cycle:
    id: str
    name: str
    days: int
    match: dict
    power: str = 'soft'
    enabled: bool = True

    @property
    def strength(self) -> float:
        return float(np.log(CYCLE_POWERS[self.power]))


def parse_cycle(raw: dict, groups: dict | None = None) -> Cycle:
    for key in ('id', 'name', 'days', 'match'):
        if key not in raw:
            raise RuleError(f'В цикле покупки нет поля {key}')
    days = int(raw['days'])
    if not CYCLE_DAYS[0] <= days <= CYCLE_DAYS[1]:
        raise RuleError(f"Цикл {raw['id']}: срок должен быть от {CYCLE_DAYS[0]} до {CYCLE_DAYS[1]} дней")
    match = raw['match']
    if not match or set(match) - CYCLE_CONDITIONS:
        raise RuleError(f"Цикл {raw['id']}: условия — только реквизиты товара и группы")
    for key, values in match.items():
        if not isinstance(values, list) or not values:
            raise RuleError(f"Цикл {raw['id']}: условие {key} должно быть непустым списком")
    if groups is not None and set(match.get('groups', [])) - set(groups):
        raise RuleError(f"Цикл {raw['id']}: нет такой группы: {', '.join(sorted(set(match['groups']) - set(groups)))}")
    power = raw.get('power', 'soft')
    if power not in CYCLE_POWERS:
        raise RuleError(f"Цикл {raw['id']}: неизвестная сила {power}")
    return Cycle(str(raw['id']), str(raw['name']), days, match, power, bool(raw.get('enabled', True)))


def parse_group(raw: dict) -> dict:
    name, field_name, values = raw.get('name'), raw.get('field'), raw.get('values')
    if not name or not str(name).strip():
        raise RuleError('У группы нет названия')
    if field_name not in GROUP_FIELDS:
        raise RuleError(f'Группа {name}: неизвестный реквизит {field_name}')
    if not isinstance(values, list) or not values:
        raise RuleError(f'Группа {name}: нужен непустой список значений')
    return {'name': str(name).strip(), 'field': field_name, 'values': [str(value) for value in values]}


def parse_rule(raw: dict, groups: dict | None = None) -> Rule:
    for key in ('id', 'name', 'start', 'multiplier', 'match'):
        if key not in raw:
            raise RuleError(f'В правиле нет поля {key}')
    start = date.fromisoformat(raw['start'])
    end = date.fromisoformat(raw['end']) if raw.get('end') else None
    if end is not None and end < start:
        raise RuleError(f"Правило {raw['id']}: дата окончания раньше даты начала")
    multiplier = float(raw['multiplier'])
    if multiplier != EXCLUDE and not LIMITS[0] <= multiplier <= LIMITS[1]:
        raise RuleError(f"Правило {raw['id']}: множитель должен быть от {LIMITS[0]} до {LIMITS[1]} или {EXCLUDE:g} — не показывать")
    match = raw['match']
    if set(match) - CONDITIONS or not set(match) & ITEM_CONDITIONS:
        raise RuleError(f"Правило {raw['id']}: неизвестное условие или не задано ни одного условия на товар")
    for key in set(match) & (set(LIST_CONDITIONS) | {'sport', 'groups', 'scenarios', 'price_level'}):
        if not isinstance(match[key], list) or not match[key]:
            raise RuleError(f"Правило {raw['id']}: условие {key} должно быть непустым списком")
    if set(match.get('scenarios', [])) - SCENARIOS:
        raise RuleError(f"Правило {raw['id']}: неизвестный сценарий покупателя")
    if set(match.get('price_level', [])) - set(PRICE_LEVELS):
        raise RuleError(f"Правило {raw['id']}: уровень цены — low, mid или high")
    if 'own_brand' in match and not isinstance(match['own_brand'], bool):
        raise RuleError(f"Правило {raw['id']}: own_brand — true или false")
    if groups is not None and set(match.get('groups', [])) - set(groups):
        raise RuleError(f"Правило {raw['id']}: нет такой группы: {', '.join(sorted(set(match['groups']) - set(groups)))}")
    funding = raw.get('funding', 'own_margin')
    if funding not in FUNDING:
        raise RuleError(f"Правило {raw['id']}: неизвестный источник финансирования")
    return Rule(raw['id'], raw['name'], start, end, multiplier, match, funding, bool(raw.get('enabled', True)))


@dataclass
class RuleSet:
    rules: list[Rule]
    version: str = 'neutral'
    enabled: bool = True
    max_brand_share: float = 0.5
    max_boosted_share: float = 0.3
    relevance_floor: float = 0.05  # доля от лучшей базовой оценки: ниже неё правило товар не поднимает
    groups: dict = field(default_factory=dict)  # название → {'name', 'field', 'values'}
    cycles: list = field(default_factory=list)  # list[Cycle]


# Цикл по умолчанию проверен на зимах 2024/25 и 2025/26 (mysport_rec.cycle_study): точность не меняется в пределах погрешности,
# куртки у купивших куртку за последний год появляются вдвое реже. Цикл на все типы подряд точность снижал и не включён.
DEFAULT_CYCLES: list[dict] = [
    {'id': 'default-outerwear', 'name': 'Верхняя одежда и зимняя обувь', 'days': 365, 'power': 'strong',
     'match': {'tpg2': ['Куртка утеплённая', 'Куртка-пуховик', 'Ветровка', 'Куртка-софтшелл', 'Ботинки', 'Сапоги']}},
]

NEUTRAL = RuleSet([], 'neutral', cycles=[parse_cycle(cycle) for cycle in DEFAULT_CYCLES])


def parse_ruleset(raw: dict) -> RuleSet:
    """Набор правил целиком: группы проверяются раньше правил, потому что правила на них ссылаются."""
    groups = {}
    for item in raw.get('groups', []):
        group = parse_group(item)
        if group['name'] in groups:
            raise RuleError(f"Повторяющаяся группа {group['name']}")
        groups[group['name']] = group
    ids = [rule.get('id') for rule in raw.get('rules', [])]
    if len(ids) != len(set(ids)):
        raise RuleError('Повторяющийся id правила')
    # Файл без ключа cycles (сохранён до появления циклов) получает циклы по умолчанию; пустой список — циклы выключены.
    raw_cycles = raw['cycles'] if raw.get('cycles') is not None else DEFAULT_CYCLES
    cycle_ids = [cycle.get('id') for cycle in raw_cycles]
    if len(cycle_ids) != len(set(cycle_ids)):
        raise RuleError('Повторяющийся id цикла покупки')
    return RuleSet([parse_rule(rule, groups) for rule in raw.get('rules', [])], str(raw.get('version', 'unversioned')), bool(raw.get('enabled', True)),
                   float(raw.get('max_brand_share', 0.5)), float(raw.get('max_boosted_share', 0.3)), float(raw.get('relevance_floor', 0.05)), groups,
                   [parse_cycle(cycle, groups) for cycle in raw_cycles])


def cycle_settings(rules: RuleSet, catalog) -> tuple[dict[str, int], dict[str, float]]:
    """Циклы по типам ТПГ2: какой тип, сколько дней и насколько опускать. Повтор считается внутри типа:
    после покупки ботинок опускаются ботинки, а не вся группа «зимняя обувь и куртки»."""
    days, strength = {}, {}
    for cycle in rules.cycles:
        if not cycle.enabled:
            continue
        mask = rule_mask(cycle, catalog, rules.groups)
        for type_name in set(catalog.tpg2[mask].tolist()):
            if not isinstance(type_name, str):
                continue
            days[type_name] = max(days.get(type_name, 0), cycle.days)
            strength[type_name] = max(strength.get(type_name, 0.0), cycle.strength)
    return days, strength


def ruleset_raw(rules: RuleSet) -> dict:
    """Набор правил обратно в JSON — для профилей и выгрузки файлом."""
    return {'version': rules.version, 'enabled': rules.enabled, 'max_brand_share': rules.max_brand_share, 'max_boosted_share': rules.max_boosted_share,
            'relevance_floor': rules.relevance_floor, 'groups': list(rules.groups.values()),
            'cycles': [{'id': c.id, 'name': c.name, 'days': c.days, 'match': c.match, 'power': c.power, 'enabled': c.enabled} for c in rules.cycles],
            'rules': [{'id': r.id, 'name': r.name, 'start': str(r.start), 'end': str(r.end) if r.end else None, 'multiplier': r.multiplier, 'match': r.match,
                       'funding': r.funding, 'enabled': r.enabled} for r in rules.rules]}


def load_rules(path: Path) -> RuleSet:
    return parse_ruleset(json.loads(path.read_text(encoding='utf-8')))


def value_mask(catalog, key: str, values: list) -> np.ndarray:
    if key == 'sport':
        # У товара может быть несколько видов спорта через запятую: «бег,фитнес».
        wanted = set(values)
        return np.array([bool(wanted & set(str(value).split(','))) for value in catalog.sport])
    return np.isin(getattr(catalog, LIST_CONDITIONS[key]).astype(str), [str(value) for value in values])


def price_levels(price: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Дешёвая, средняя или дорогая треть цены внутри своего типа ТПГ2; unknown — нет цены или в типе меньше трёх цен."""
    frame = pd.DataFrame({'price': np.asarray(price, dtype=float), 'type': pd.Series(types, dtype=object).fillna('—')})
    ranks = frame.groupby('type').price.rank(pct=True, method='average')
    counts = frame.groupby('type').price.transform('count')
    result = np.where(ranks <= 1 / 3, 'low', np.where(ranks <= 2 / 3, 'mid', 'high')).astype(object)
    result[(ranks.isna() | (counts < 3)).to_numpy()] = 'unknown'
    return result


def rule_mask(rule: Rule, catalog, groups: dict | None = None, own_brands=None) -> np.ndarray:
    """own_brands — бренды из истории покупателя; без покупателя это пустой набор."""
    mask = np.ones(catalog.n, dtype=bool)
    match = rule.match
    for key in set(match) & (set(LIST_CONDITIONS) | {'sport'}):
        mask &= value_mask(catalog, key, match[key])
    if 'groups' in match:
        # Несколько групп в одном правиле — подходит товар из любой из них.
        in_any = np.zeros(catalog.n, dtype=bool)
        for name in match['groups']:
            group = (groups or {}).get(name)
            if group:
                in_any |= value_mask(catalog, group['field'], group['values'])
        mask &= in_any
    for key, field_name in FLAG_CONDITIONS.items():
        if key in match:
            mask &= getattr(catalog, field_name).astype(bool) == bool(match[key])
    if 'min_margin_class' in match:
        mask &= catalog.margin_class >= int(match['min_margin_class'])  # неизвестная маржа (-1) не проходит
    if 'min_price' in match:
        mask &= catalog.price >= float(match['min_price'])  # NaN не проходит сравнение
    if 'max_price' in match:
        mask &= catalog.price <= float(match['max_price'])
    if 'price_level' in match:
        mask &= np.isin(getattr(catalog, 'price_level', np.full(catalog.n, 'unknown', dtype=object)), match['price_level'])
    if 'own_brand' in match:
        mask &= np.isin(catalog.brand.astype(str), [str(brand) for brand in (own_brands or ())]) == bool(match['own_brand'])
    return mask


def multipliers(rules: RuleSet, catalog, today: date, scenario: str | None = None, own_brands=None) -> tuple[np.ndarray, list[list[str]]]:
    """Итоговый множитель каждого товара и какие правила на него подействовали."""
    result = np.ones(catalog.n)
    applied = [[] for _ in range(catalog.n)]
    if not rules.enabled:
        return result, applied
    for rule in _working(rules, today, scenario):
        if rule.multiplier == EXCLUDE:
            continue  # исключения считает excluded()
        mask = rule_mask(rule, catalog, rules.groups, own_brands)
        result[mask] *= rule.multiplier
        for index in np.flatnonzero(mask):
            applied[index].append(rule.id)
    return np.clip(result, *LIMITS), applied


def excluded(rules: RuleSet, catalog, today: date, scenario: str | None = None, own_brands=None) -> np.ndarray:
    """Товары, которые правила «Не показывать» убирают из выдачи совсем. Ни квоты, ни отдельные места их не возвращают."""
    result = np.zeros(catalog.n, dtype=bool)
    if not rules.enabled:
        return result
    for rule in _working(rules, today, scenario):
        if rule.multiplier == EXCLUDE:
            result |= rule_mask(rule, catalog, rules.groups, own_brands)
    return result


def _working(rules: RuleSet, today: date, scenario: str | None):
    """Правила, которые действуют сегодня для этого покупателя."""
    if not rules.enabled:
        return []
    return [rule for rule in rules.rules if rule.active(today) and ('scenarios' not in rule.match or scenario in rule.match['scenarios'])]
