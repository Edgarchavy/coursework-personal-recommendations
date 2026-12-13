import numpy as np
import pandas as pd
import torch

from mysport_rec.evaluate import Request, build_requests, evaluate, load_dataset, to_day
from mysport_rec.neural import DEFAULTS, NeuralScorer, encode_requests, popularity_matrix, train_model


def write_prepared(path):
    n_items = 40
    names = [f'i{n}' for n in range(n_items)]
    items = pd.DataFrame({'item_id': names, 'is_packaging': False,
                          'title': ['кроссовки бег' if n < 20 else 'куртка зима' for n in range(n_items)],
                          'description': ['для бега лёгкие' if n < 20 else 'тёплая зимняя' for n in range(n_items)], 'composition': '',
                          **{c: ['a' if n < 20 else 'b' for n in range(n_items)] for c in ('tg', 'tpg1', 'tpg2', 'brand', 'gender', 'season', 'sport', 'year', 'color')}})
    items.to_parquet(path / 'items.parquet')
    rng = np.random.default_rng(0)
    rows, customers = [], []
    for customer in range(300):
        group = customer % 2
        customers.append({'customer_id': f'c{customer}', 'age_band': '25-34', 'sex': 'male' if group else 'female'})
        for visit in range(4):
            item = rng.integers(0, 20) + (20 if group else 0)
            day = pd.Timestamp('2025-01-01') + pd.Timedelta(days=int(rng.integers(0, 300)) + visit * 30)
            rows.append({'customer_id': f'c{customer}', 'item_id': f'i{item}', 'event_time': day, 'basket_id': f'{customer}-{visit}', 'age_band_at_event': '25-34', 'channel': 'store'})
    pd.DataFrame(rows).to_parquet(path / 'purchases.parquet')
    pd.DataFrame(customers).to_parquet(path / 'customers.parquet')


def config():
    return {**DEFAULTS, 'epochs': 25, 'batch': 64, 'dim': 16, 'hidden': 32, 'text_dim': 4, 'lr': 5e-3}


def test_popularity_matrix_has_no_future(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    matrix, first = popularity_matrix(data, 14)
    assert matrix[0].sum() == 0  # в первый день прошлого ещё нет
    day = int(data.item_days[0])
    assert matrix[day - first + 1, data.item_ids[0]] > 0


def test_encode_marks_novel_targets_only():
    request = Request(100, 0, 1, 2, False, np.array([90, 95]), np.array([3, 4]), np.array([4, 7]))
    encoded = encode_requests([request], 5)
    assert encoded['targets'][0].tolist() == [7, -1]  # 4 уже покупали
    assert encoded['items'][0].tolist() == [3, 4, -1, -1, -1]
    assert encoded['ages'][0].tolist()[:2] == [10, 5]


def test_model_learns_taste_and_new_purchase_changes_scores(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    until = to_day('2025-12-01')
    model, info = train_model(data, until, config(), 'cpu', log=lambda _: None)
    assert info['history'][-1]['loss'] < info['history'][0]['loss']
    scorer = NeuralScorer('hybrid', model, info, 'cpu', 30)
    day = until
    scorer.begin_day(day)
    # Профиль неизвестен: различить покупателей может только история.
    runner = Request(day, 0, 2, 7, False, np.array([day - 10, day - 5]), np.array([1, 2]), np.array([3]))
    jacket = Request(day, 1, 2, 7, False, np.array([day - 10, day - 5]), np.array([21, 22]), np.array([23]))
    before = scorer.score(runner)
    assert before[:20].mean() > before[20:].mean()  # покупатель кроссовок: кроссовки выше курток
    other = scorer.score(jacket)
    assert other[20:].mean() > other[:20].mean()
    assert not np.allclose(before, other)  # новая история меняет оценку без изменения весов

    weights = {key: value.clone() for key, value in model.state_dict().items()}
    scorer.score(runner)
    assert all(torch.equal(weights[key], value) for key, value in model.state_dict().items())


def test_new_item_gets_vector_from_content(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    until = to_day('2025-12-01')
    model, info = train_model(data, until, config(), 'cpu', log=lambda _: None)
    with torch.no_grad():
        items = model.encode_items().numpy()
    assert np.isfinite(items).all()
    assert np.allclose(np.linalg.norm(items, axis=1), 1.0, atol=1e-4)


def test_ablation_flags_still_run(tmp_path):
    write_prepared(tmp_path)
    data = load_dataset(tmp_path)
    until = to_day('2025-12-01')
    flags = {**config(), 'epochs': 1, 'use_ids': False, 'use_text': False, 'use_history': False, 'use_profile': False, 'use_calendar': False, 'use_popularity': False, 'use_cohort_popularity': False}
    model, info = train_model(data, until, flags, 'cpu', log=lambda _: None)
    scorer = NeuralScorer('off', model, info, 'cpu', 30)
    requests = build_requests(data, until, until + 200)
    if requests:
        assert evaluate(data, requests, scorer)
