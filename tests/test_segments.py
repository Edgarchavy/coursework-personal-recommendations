"""Сегменты данных: довыгрузка периода, замена пересечения, новые и пропавшие реквизиты, разные ключи."""
import json

import pandas as pd
import pytest

from mysport_rec.evaluate import load_dataset
from mysport_rec.segments import SegmentError, build, import_prepared, remove, segments, set_enabled

KEY = 'id_key'


def make_folder(path, events, items=None, period=('2025-06-01', '2025-09-01'), snapshot=None, key=KEY, stock=None):
    """events: [(event_id, customer, product, время, сумма)]; товар p1 → артикул a1 и т. д."""
    path.mkdir(parents=True)
    products = sorted({row[2] for row in events} | {'p1', 'p2'})
    purchases = pd.DataFrame([{'event_id': e, 'customer_id': c, 'product_id': p, 'item_id': 'a' + p[1:], 'event_time': pd.Timestamp(t), 'basket_id': 'b-' + e,
                               'amount': amount, 'channel': 'store', 'store_id': 's1', 'age_band_at_event': '25-34'} for e, c, p, t, amount in events])
    purchases.to_parquet(path / 'purchases.parquet', index=False)
    pd.DataFrame(columns=['event_id', 'customer_id', 'product_id', 'item_id', 'event_time']).astype({'event_time': 'datetime64[ns]'}).to_parquet(path / 'returns.parquet', index=False)
    if items is None:
        items = [{'item_id': 'a' + p[1:], 'model_id': 'm' + p[1:], 'title': 'Товар ' + p, 'is_packaging': False, 'brand': 'Nike', 'tg': 'Обувь', 'tpg1': 'Кроссовки',
                  'tpg2': 'Кроссовки низкие', 'gender': 'Мужской', 'season': 'Всесезон', 'year': '2025', 'color': 'чёрный', 'sport': 'бег'} for p in products]
    pd.DataFrame(items).to_parquet(path / 'items.parquet', index=False)
    pd.DataFrame([{'product_id': p, 'item_id': 'a' + p[1:], 'model_id': 'm' + p[1:], 'is_packaging': False, 'size_rb': '42'} for p in products]).to_parquet(path / 'skus.parquet', index=False)
    pd.DataFrame([{'customer_id': c, 'sex': 'male', 'age_band': '25-34'} for c in sorted({row[1] for row in events})]).to_parquet(path / 'customers.parquet', index=False)
    pd.DataFrame(stock or [{'product_id': 'p1', 'store_id': 's1', 'organization_id': 'o1', 'available': 1.0}]).to_parquet(path / 'availability.parquet', index=False)
    (path / 'prepare_report.json').write_text(json.dumps({'key_fingerprint': key, 'generated_at': snapshot or period[1], 'period_start': period[0], 'period_end_exclusive': period[1]}), encoding='utf-8')
    return path


@pytest.fixture
def root(tmp_path):
    return tmp_path / 'segments'


def test_two_periods_join_into_one_history(tmp_path, root):
    summer = make_folder(tmp_path / 'summer', [('e1', 'c1', 'p1', '2025-06-10', 10), ('e2', 'c1', 'p2', '2025-08-20', 20)])
    autumn = make_folder(tmp_path / 'autumn', [('e3', 'c1', 'p1', '2025-09-05', 30), ('e4', 'c2', 'p2', '2025-11-20', 40)], period=('2025-09-01', '2025-12-01'))
    import_prepared(summer, 'summer', root)
    import_prepared(autumn, 'autumn', root)
    output = tmp_path / 'prepared'
    report = build(root, output)
    assert report['ok'] and not report['warnings']
    purchases = pd.read_parquet(output / 'purchases.parquet')
    assert purchases.event_id.tolist() == ['e1', 'e2', 'e3', 'e4']
    data = load_dataset(output)  # собранный набор читается так же, как обычный data/prepared
    assert len(data.item_ids) == 4 and data.n_customers == 2
    summary = json.loads((output / 'prepare_report.json').read_text(encoding='utf-8'))
    assert summary['period_start'].startswith('2025-06-01') and summary['period_end_exclusive'].startswith('2025-12-01')


def test_overlap_takes_events_from_newer_export(tmp_path, root):
    # Старая выгрузка до 1 сентября; новая начинается с 20 августа, где чек e2 исправлен, а e5 проведён задним числом.
    old = make_folder(tmp_path / 'old', [('e1', 'c1', 'p1', '2025-06-10', 10), ('e2', 'c1', 'p2', '2025-08-25', 20), ('e9', 'c1', 'p1', '2025-08-28', 5)])
    new = make_folder(tmp_path / 'new', [('e2', 'c1', 'p2', '2025-08-25', 25), ('e5', 'c2', 'p1', '2025-08-21', 15), ('e6', 'c2', 'p2', '2025-10-01', 1)],
                      period=('2025-08-20', '2025-11-01'))
    import_prepared(old, 'old', root)
    import_prepared(new, 'new', root)
    report = build(root, tmp_path / 'prepared')
    purchases = pd.read_parquet(tmp_path / 'prepared' / 'purchases.parquet').set_index('event_id')
    assert sorted(purchases.index) == ['e1', 'e2', 'e5', 'e6']  # e9 удалён в новой выгрузке
    assert purchases.loc['e2', 'amount'] == 25
    assert report['events']['old']['purchases']['replaced_by_newer'] == 2
    assert any('пересекаются' in note for note in report['notes'])


def test_gap_between_periods_is_reported(tmp_path, root):
    import_prepared(make_folder(tmp_path / 'a', [('e1', 'c1', 'p1', '2025-06-10', 1)]), 'a', root)
    import_prepared(make_folder(tmp_path / 'b', [('e2', 'c1', 'p1', '2025-10-10', 1)], period=('2025-10-01', '2025-11-01')), 'b', root)
    report = build(root, tmp_path / 'prepared', check=True)
    assert report['ok'] and any('Разрыв' in line for line in report['warnings'])


def test_new_and_vanished_attributes(tmp_path, root):
    base = {'model_id': 'm1', 'title': 'Кроссовки', 'is_packaging': False, 'brand': 'Nike', 'tg': 'Обувь', 'tpg1': 'Кроссовки', 'tpg2': 'Кроссовки низкие',
            'gender': 'Мужской', 'season': 'Всесезон', 'year': '2025', 'color': 'чёрный'}
    old_items = [{**base, 'item_id': 'a1', 'sport': 'бег'}, {**base, 'item_id': 'a2', 'sport': 'футбол'}]
    new_items = [{**base, 'item_id': 'a1', 'material': 'кожа'}, {**base, 'item_id': 'a3', 'material': 'сетка'}]  # вид спорта пропал, материал появился
    import_prepared(make_folder(tmp_path / 'old', [('e1', 'c1', 'p1', '2025-06-10', 1)], items=old_items), 'old', root)
    import_prepared(make_folder(tmp_path / 'new', [('e2', 'c1', 'p3', '2025-09-10', 1)], items=new_items, period=('2025-09-01', '2025-10-01')), 'new', root)
    report = build(root, tmp_path / 'prepared')
    items = pd.read_parquet(tmp_path / 'prepared' / 'items.parquet').set_index('item_id')
    assert sorted(items.index) == ['a1', 'a2', 'a3']  # товар, которого нет в новом каталоге, остаётся для истории
    assert items.loc['a1', 'sport'] == 'бег' and items.loc['a1', 'material'] == 'кожа'
    assert pd.isna(items.loc['a2', 'material']) and pd.isna(items.loc['a3', 'sport'])
    assert items.is_packaging.dtype == bool
    assert any('items.material' in line and 'новый реквизит' in line for line in report['schema'])
    assert any('items.sport' in line and 'старых' in line for line in report['schema'])


def test_different_keys_stop_the_build(tmp_path, root):
    import_prepared(make_folder(tmp_path / 'a', [('e1', 'c1', 'p1', '2025-06-10', 1)]), 'a', root)
    import_prepared(make_folder(tmp_path / 'b', [('e2', 'c1', 'p1', '2025-09-10', 1)], period=('2025-09-01', '2025-10-01'), key='id_other'), 'b', root)
    output = tmp_path / 'prepared'
    report = build(root, output)
    assert not report['ok'] and any('ключ' in line for line in report['errors'])
    assert not output.exists()  # прежний набор не тронут


def test_stock_from_newest_and_segment_switches(tmp_path, root):
    import_prepared(make_folder(tmp_path / 'a', [('e1', 'c1', 'p1', '2025-06-10', 1)], stock=[{'product_id': 'p1', 'store_id': 's1', 'organization_id': 'o', 'available': 5.0}]), 'a', root)
    import_prepared(make_folder(tmp_path / 'b', [('e2', 'c1', 'p2', '2025-09-10', 1)], period=('2025-09-01', '2025-10-01'),
                                stock=[{'product_id': 'p2', 'store_id': 's1', 'organization_id': 'o', 'available': 2.0}]), 'b', root)
    output = tmp_path / 'prepared'
    build(root, output)
    assert pd.read_parquet(output / 'availability.parquet').product_id.tolist() == ['p2']
    set_enabled('b', False, root)
    build(root, output)
    assert pd.read_parquet(output / 'purchases.parquet').event_id.tolist() == ['e1']
    assert (tmp_path / 'prepared.previous' / 'purchases.parquet').exists()  # предыдущая сборка сохранена
    with pytest.raises(SegmentError):
        import_prepared(tmp_path / 'a', 'a', root)  # без --replace сегмент не перезаписывается
    import_prepared(tmp_path / 'a', 'a', root, replace=True)
    assert (root / '.replaced').exists()
    remove('b', root)
    assert [segment.name for segment in segments(root)] == ['a']
