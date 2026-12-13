from datetime import date

import numpy as np
import pandas as pd
import pytest

from mysport_rec.economics import item_economics
from mysport_rec.rules import LIMITS, RuleError, RuleSet, load_rules, multipliers, parse_rule
from mysport_rec.signals import build_size_profile, choose_sku, complementary_types, detect_trends, type_repeat_rates


def sku(pid, size):
    return {'product_id': pid, 'size_rb': size}


def test_size_needs_two_purchases_and_keeps_several_sizes():
    assert build_size_profile([(1, 'обувь', '42')]).probable('обувь') == {}
    profile = build_size_profile([(1, 'обувь', '42'), (2, 'обувь', '42'), (3, 'обувь', '44'), (3, 'обувь', '36')], today=3)
    probable = profile.probable('обувь')
    assert '42' in probable and '44' in probable
    assert profile.probable('одежда') == {}


def test_one_size_is_not_a_personal_size():
    assert build_size_profile([(1, 'c', 'O/S'), (2, 'c', 'o/s')]).probable('c') == {}


def test_choose_sku_soft_by_default_and_strict_on_explicit_size():
    skus = [sku('s42', '42'), sku('s44', '44')]
    assert choose_sku(skus, {'42': 1.0}, {'s44': 3}) == (skus[1], 'other_size')  # угаданный размер товар не скрывает
    assert choose_sku(skus, {'42': 1.0}, {'s44': 3}, strict=True) == (None, 'size_missing')
    assert choose_sku(skus, {'42': 1.0}, {'s42': 1, 's44': 3})[0]['product_id'] == 's42'
    assert choose_sku(skus, {'42': 1.0}, {'s42': 1})[1] == 'matches'
    assert choose_sku(skus, {'42': 1.0}, {}) == (None, 'out_of_stock')
    assert choose_sku(skus, {}, {'s44': 3})[1] == 'unknown'  # размер неизвестен: любой из наличия, без обещания
    assert choose_sku([sku('bag', 'O/S')], {'42': 1.0}, {'bag': 1})[1] == 'sizeless'


def rule(**overrides):
    base = {'id': 'r', 'name': 'Puma', 'start': '2026-04-01', 'end': '2026-04-20', 'multiplier': 1.3, 'match': {'brands': ['Puma']}}
    return {**base, **overrides}


class Catalog:
    n = 4
    item_id = np.array(['a', 'b', 'c', 'd'])
    brand = np.array(['Puma', 'Nike', 'Puma', None], dtype=object)
    tpg1 = np.array(['Обувь', 'Обувь', 'Носки', 'Носки'], dtype=object)
    is_premium = np.array([True, False, False, False])
    margin_class = np.array([3, 1, -1, 0])
    price = np.array([100.0, 50.0, np.nan, 10.0])


@pytest.mark.parametrize('bad', [{'multiplier': 2.0}, {'multiplier': 0.1}, {'end': '2026-03-01'}, {'match': {}}, {'match': {'x': 1}}, {'funding': 'y'},
                                 {'match': {'scenarios': ['anonymous']}}, {'match': {'brands': 'Puma'}}, {'match': {'brands': ['Puma'], 'scenarios': ['всем']}}])
def test_rule_validation(bad):
    with pytest.raises(RuleError):
        parse_rule(rule(**bad))


def test_multipliers_cap_expiry_and_switch():
    rules = [parse_rule(rule()), parse_rule(rule(id='p', match={'premium': True})), parse_rule(rule(id='m', match={'min_margin_class': 3}))]
    values, applied = multipliers(RuleSet(rules, 'v1'), Catalog, date(2026, 4, 10))
    assert values[0] == LIMITS[1]  # 1,3 × 1,3 × 1,3 ограничено потолком
    assert values[1] == 1.0 and values[2] == 1.3 and values[3] == 1.0
    assert applied[0] == ['r', 'p', 'm']
    assert (multipliers(RuleSet(rules, 'v1'), Catalog, date(2026, 5, 1))[0] == 1).all()  # срок истёк
    assert (multipliers(RuleSet(rules, 'v1', enabled=False), Catalog, date(2026, 4, 10))[0] == 1).all()  # выключатель


def test_unknown_margin_and_price_do_not_pass_conditions():
    values, _ = multipliers(RuleSet([parse_rule(rule(match={'min_margin_class': 0}))]), Catalog, date(2026, 4, 10))
    assert values[2] == 1.0
    values, _ = multipliers(RuleSet([parse_rule(rule(match={'min_price': 1}))]), Catalog, date(2026, 4, 10))
    assert values[2] == 1.0 and values[0] == 1.3


def test_load_rules_rejects_duplicates(tmp_path):
    import json
    path = tmp_path / 'rules.json'
    path.write_text(json.dumps({'version': 'x', 'rules': [rule(), rule()]}), encoding='utf-8')
    with pytest.raises(RuleError):
        load_rules(path)


def test_complementary_is_directional_and_corrected_for_popularity():
    rows = []
    for n in range(300):  # кроссовки почти всегда с носками; футболка живёт отдельно
        rows += [(f'a{n}', 'кроссовки'), (f'a{n}', 'носки')]
    for n in range(3000):
        rows += [(f'b{n}', 'футболка')]
    for n in range(700):
        rows += [(f'c{n}', 'носки')]
    for n in range(250):
        rows += [(f'd{n}', 'футболка'), (f'd{n}', 'носки')]
    result = complementary_types(pd.DataFrame(rows, columns=['basket_id', 'tpg2']), min_support=100)
    assert result['кроссовки'][0][0] == 'носки'
    assert 'футболка' not in [name for name, _ in result.get('кроссовки', [])]


def test_trend_needs_many_different_customers():
    rows = [{'customer_id': f'c{n}', 'tpg2': 'тюбинг', 'day': 100 + n % 7} for n in range(30)]
    rows += [{'customer_id': 'wholesale', 'tpg2': 'мяч', 'day': 101} for _ in range(100)]
    rows += [{'customer_id': f's{n}', 'tpg2': 'носки', 'day': 70 + n % 37} for n in range(400)]
    trends = detect_trends(pd.DataFrame(rows), today=107)
    assert [row['type'] for row in trends] == ['тюбинг']  # оптовик и обычные продажи не тренд


def test_repeat_rate_separates_socks_from_jackets():
    rows = [{'customer_id': f'c{n}', 'tpg2': 'носки', 'day': d} for n in range(10) for d in (10, 40)]
    rows += [{'customer_id': f'c{n}', 'tpg2': 'куртка', 'day': d} for n in range(10) for d in (10, 800)]
    rates = type_repeat_rates(pd.DataFrame(rows))
    assert rates['носки'] > rates['куртка']


def test_economics_uses_net_margin_and_ignores_unknown_cost():
    register = pd.DataFrame({'product_id': ['a', 'a', 'b', 'c'], 'day': pd.to_datetime(['2026-01-01'] * 4), 'quantity': [1, 1, 1, 1],
                             'amount': [120, 120, 60, 50], 'vat': [20, 20, 10, 0], 'cost': [50, 50, 70, 0]})
    skus = pd.DataFrame({'product_id': ['a', 'b', 'c'], 'item_id': ['ia', 'ib', 'ic']})
    table = item_economics(register, skus).set_index('item_id')
    assert table.loc['ia', 'margin'] == 50
    assert table.loc['ib', 'margin'] == -20 and table.loc['ib', 'margin_class'] == 0
    assert 'ic' not in table.index
