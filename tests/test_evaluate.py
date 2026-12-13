import numpy as np
import pandas as pd

from mysport_rec.baselines import Affinity, Cohort, ItemKNN, Popularity
from mysport_rec.evaluate import Request, build_requests, evaluate, load_dataset, to_day


def write_prepared(path):
    items = pd.DataFrame({'item_id': [f'i{n}' for n in range(14)] + ['bag'], 'is_packaging': [False] * 14 + [True],
                          **{c: ['x' if n % 2 else 'y' for n in range(15)] for c in ('tg', 'tpg1', 'tpg2', 'brand', 'gender', 'season', 'sport', 'year', 'color')}})
    items.to_parquet(path / 'items.parquet')
    rows = []

    def add(customer, item, day, basket, age='25-34'):
        rows.append({'customer_id': customer, 'item_id': item, 'event_time': pd.Timestamp(day), 'basket_id': basket, 'age_band_at_event': age, 'channel': 'store'})

    for n in range(14):  # все товары продаются, i0 — самый популярный
        for repeat in range(14 - n):
            add(None, f'i{n}', '2026-01-02', f'seed{n}-{repeat}', 'unknown')
    add('c1', 'i1', '2026-01-05', 'a')
    add('c1', 'i2', '2026-01-10', 'b')
    add('c1', 'i3', '2026-01-10', 'b2')  # тот же день — один визит
    add('c1', 'i1', '2026-01-10', 'b3')  # повтор ранее купленного
    add('c2', 'i0', '2026-01-10', 'c')
    add(None, 'i0', '2026-01-10', 'anon')
    pd.DataFrame(rows).to_parquet(path / 'purchases.parquet')
    pd.DataFrame({'customer_id': ['c1', 'c2'], 'age_band': ['25-34', '25-34'], 'sex': ['male', 'female']}).to_parquet(path / 'customers.parquet')


def test_requests_use_only_the_past(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    assert data.n_items == 14  # упаковка исключена
    requests = build_requests(data, to_day('2026-01-10'), to_day('2026-01-11'))
    by_segment = {r.segment: r for r in requests}
    warm = by_segment['warm']
    assert sorted(warm.target.tolist()) == [1, 2, 3]
    assert warm.history_items.tolist() == [1]  # покупки этого дня и будущего недоступны
    assert by_segment['new_customer'].target.tolist() == [0]
    assert by_segment['anonymous'].target.tolist() == [0]


def test_evaluate_excludes_history_and_counts_repeat(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    requests = build_requests(data, to_day('2026-01-10'), to_day('2026-01-11'))
    result = evaluate(data, requests, Popularity(data, 'pop'))
    # i0 — самый популярный товар на 9 января: он в топе у обоих сегментов без истории.
    assert result['anonymous']['recall@10'] == 1.0
    assert result['new_customer']['ndcg@10'] == 1.0
    # у c1 из целей остаётся 2 и 3 (1 — повтор), а сам i1 рекомендовать нельзя
    assert result['warm']['recall@10'] == 1.0


def test_popularity_never_sees_the_same_day(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    popularity = Popularity(data, 'pop')
    popularity.begin_day(to_day('2026-01-02'))
    assert popularity.state.counts.sum() == 0
    popularity.begin_day(to_day('2026-01-03'))
    assert popularity.state.counts[0] == 14


def test_cohort_smooths_to_global_and_affinity_boosts_history(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    cohort = Cohort(data, half_life=28, smoothing=100)
    cohort.begin_day(to_day('2026-01-20'))
    probabilities = cohort.probabilities(sex=1, age=2)
    assert np.isclose(probabilities.sum(), 1.0)
    assert probabilities.argmax() == 1  # ровесник c1 покупал i1 чаще других, хотя в целом популярнее i0

    affinity = Affinity(data, Popularity(data, 'pop'), gamma_type=1.0, gamma_brand=0.0, recency=90)
    affinity.begin_day(to_day('2026-01-20'))
    base = affinity.base.score(None).copy()
    # покупатель брал только товары нечётного типа: они должны вырасти относительно чётных
    request = Request(to_day('2026-01-20'), 0, 1, 2, False, np.array([to_day('2026-01-10')]), np.array([1]), np.array([3]))
    lifted = affinity.score(request)
    assert lifted[1] / base[1] > lifted[0] / base[0]


def test_itemknn_recommends_co_purchased(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    knn = ItemKNN(data, to_day('2026-01-20'))
    request = Request(to_day('2026-01-20'), 0, 1, 2, False, np.array([to_day('2026-01-05')]), np.array([1]), np.array([2]))
    scores = knn.score(request)
    assert scores[2] > 0 and scores[5] == 0
