import json
from zipfile import ZipFile

import pandas as pd

from mysport_rec.prepare import normalize_multi, prepare


def event(event_id, customer, product, kind='purchase', time='2026-01-10T12:00:00'):
    return {'event_id': event_id, 'purchase_id': 'b' + event_id, 'customer_id': customer, 'product_id': product, 'event_time': time,
            'event_type': kind, 'quantity': 1, 'amount': 10, 'unit_price': 10, 'channel': 'store', 'store_id': 's',
            'age_band_at_event': '25-34' if customer else 'unknown'}


def build_zip(path):
    data = {
        'manifest': [{'schema_version': '1.0', 'key_fingerprint': 'fp', 'generated_at': '2026-02-01T00:00:00'}],
        'products': [
            {'product_id': 'group', 'fields': {'ЭтоГруппа': True}},
            {'product_id': 's42', 'site_article_id': 'a1', 'model_group_id': 'm1', 'fields': {'Наименование': 'Кроссовки 42', 'Премиум': True}},
            {'product_id': 's43', 'site_article_id': 'a1', 'model_group_id': 'm1', 'fields': {'Наименование': 'Кроссовки 43'}},
            {'product_id': 'noart', 'site_article_id': None, 'model_group_id': 'm2', 'fields': {'Наименование': 'Шапка'}},
            {'product_id': 'solo', 'site_article_id': None, 'model_group_id': None, 'fields': {'Наименование': 'Мяч'}},
            {'product_id': 'bag', 'site_article_id': None, 'model_group_id': None, 'fields': {'Наименование': 'Пакет'}},
        ],
        'property_definitions': [{'entity_id': d, 'fields': {'Наименование': n}} for d, n in
                                 [('d_b', 'Бренд'), ('d_s', 'Размер РБ'), ('d_e', 'Размер EU'), ('d_p', 'Пол'), ('d_v', 'Вид спорта')]],
        'property_values': [{'entity_id': v, 'fields': {'Наименование': n}} for v, n in
                            [('puma', 'Puma'), ('ms', 'MySPORT'), ('r42', '42'), ('e42', '42 EU'), ('bad', '0'), ('run', 'фитнес, бег')]],
        'product_table_rows': [
            {'entity_id': p, 'table_part': 'Характеристики', 'fields': {'Характеристика': d, 'Значение': v}} for p, d, v in
            [('s42', 'd_b', 'puma'), ('s43', 'd_b', 'puma'), ('s42', 'd_s', 'r42'), ('s42', 'd_e', 'e42'), ('s42', 'd_p', 'bad'),
             ('s42', 'd_v', 'run'), ('bag', 'd_b', 'ms')]
        ],
        'site_articles': [{'entity_id': 'a1', 'fields': {'Наименование': 'Кроссовки', 'Описание': '<b>Лёгкие</b>  кроссовки для бега', 'Состав': 'текстиль'}}],
        'site_article_rows': [{'entity_id': 'a1', 'table_part': 'РазделыСайта', 'fields': {'Раздел': 'x'}}],
        'customers': [{'customer_id': 'c1', 'age_band': '25-34', 'sex': 'male'}],
        'events': [event('1', 'c1', 's42'), event('2', None, 'noart'), event('3', 'c1', 'bag'), event('4', 'c1', 'missing'),
                   event('5', 'c1', 's42', 'return', '2026-01-12T12:00:00')],
        'stock_snapshot': [{'product_id': 's42', 'store_id': 's', 'organization_id': 'o', 'party_id': p, 'quantity': q} for p, q in [('p1', 2), ('p2', 3)]] +
                          [{'product_id': 's43', 'store_id': 's', 'organization_id': 'o', 'party_id': 'p1', 'quantity': 1}, {'product_id': 'solo', 'store_id': 's', 'organization_id': 'o', 'party_id': 'p1', 'quantity': -1}],
        'reservation_snapshot': [{'product_id': 's42', 'store_id': 's', 'organization_id': 'o', 'party_id': None, 'quantity': 4},
                                 {'product_id': 's43', 'store_id': 's', 'organization_id': 'o', 'party_id': None, 'quantity': 1}],
    }
    with ZipFile(path, 'w') as archive:
        for name, records in data.items():
            archive.writestr(name + '.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


def test_prepare(tmp_path):
    source = tmp_path / 'dataset.zip'
    build_zip(source)
    before = source.read_bytes()
    report = prepare(source, tmp_path / 'out')
    assert source.read_bytes() == before

    skus = pd.read_parquet(tmp_path / 'out' / 'skus.parquet').set_index('product_id')
    assert skus.loc['s42', 'item_id'] == 'a1' and skus.loc['s43', 'item_id'] == 'a1'
    assert skus.loc['noart', 'item_id'] == 'm2' and skus.loc['noart', 'item_level'] == 'model'
    assert skus.loc['solo', 'item_id'] == 'solo' and skus.loc['solo', 'item_level'] == 'sku'
    assert skus.loc['s42', 'size_rb'] == '42' and skus.loc['s42', 'size_eu'] == '42 EU'
    assert bool(skus.loc['bag', 'is_packaging']) and 'group' not in skus.index

    items = pd.read_parquet(tmp_path / 'out' / 'items.parquet').set_index('item_id')
    assert items.loc['a1', 'brand'] == 'Puma' and items.loc['a1', 'n_skus'] == 2
    assert items.loc['a1', 'description'] == 'Лёгкие кроссовки для бега'
    assert bool(items.loc['a1', 'is_premium'])
    assert pd.isna(items.loc['a1', 'gender'])  # мусорное значение '0' не стало категорией
    assert items.loc['a1', 'sport'] == 'бег,фитнес'

    purchases = pd.read_parquet(tmp_path / 'out' / 'purchases.parquet')
    assert sorted(purchases.event_id) == ['1', '2']  # упаковка и товар вне каталога исключены
    assert report['events'] == {'purchase_lines': 4, 'purchase_lines_packaging': 1, 'purchase_lines_absent_product': 1, 'return_lines': 1}
    assert len(pd.read_parquet(tmp_path / 'out' / 'returns.parquet')) == 1

    availability = pd.read_parquet(tmp_path / 'out' / 'availability.parquet').set_index('product_id')
    assert availability.loc['s42', 'available'] == 1  # партии сложены, резерв без партии не потерян
    assert 's43' not in availability.index and 'solo' not in availability.index
    assert report['invalid_stock_rows'] == 1


def test_normalize_multi():
    assert normalize_multi('фитнес,бег') == normalize_multi('бег, фитнес') == 'бег,фитнес'
