"""Ежедневное обновление и ежемесячное переобучение: ничего не ломается, плохие данные не попадают в работу."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mysport_rec import daily, retrain
from mysport_rec.api import create_app
from mysport_rec.profiles import Profiles
from mysport_rec.segments import import_prepared, segments
from mysport_rec.service import Service
from mysport_rec.state import Journal
from test_service import built, write_prepared  # noqa: F401 — общий фикстур с обученной маленькой моделью

KEY = 'id_test_key'


def base_copy(built, tmp_path):
    prepared = tmp_path / 'base'
    shutil.copytree(built[0], prepared, ignore=shutil.ignore_patterns('*.joblib', '*.jsonl'))
    purchases = pd.read_parquet(prepared / 'purchases.parquet')
    purchases['event_id'] = [f'e{i}' for i in range(len(purchases))]
    purchases.to_parquet(prepared / 'purchases.parquet')
    end = purchases.event_time.max().normalize() + pd.Timedelta(days=1)
    (prepared / 'prepare_report.json').write_text(json.dumps({'key_fingerprint': KEY, 'generated_at': str(end)[:19], 'period_start': '2000-01-01T00:00:00',
                                                             'period_end_exclusive': str(end)[:19]}), encoding='utf-8')
    return prepared, purchases, end


def write_feed(folder, base, purchases, end, key=KEY, new_buyers=30, generated=None, catalog_mode='full'):
    """Фид за 14 дней: старые чеки окна плюс новые продажи нового товара i40 через день после конца базы."""
    folder.mkdir(parents=True)
    start = end - pd.Timedelta(days=13)
    stop = end + pd.Timedelta(days=2)
    (folder / 'manifest.json').write_text(json.dumps({'format': 'mysport-rec-feed', 'format_version': 1, 'generated_at': generated or str(stop)[:19],
                                                     'period_start': str(start)[:19], 'period_end_exclusive': str(stop)[:19], 'key_fingerprint': key, 'catalog': catalog_mode}), encoding='utf-8')
    items = pd.read_parquet(base / 'items.parquet').set_index('item_id')
    skus = pd.read_parquet(base / 'skus.parquet')
    catalog = []
    for sku in skus.to_dict('records'):
        item = items.loc[sku['item_id']]
        catalog.append({'product_id': sku['product_id'], 'site_article_id': sku['item_id'], 'model_group_id': item.model_id, 'name': item.title, 'title': item.title,
                        'description': item.description, 'brand': item.brand, 'tg': item.tg, 'tpg1': item.tpg1, 'tpg2': item.tpg2, 'gender': item.gender,
                        'season': item.season, 'year': item.year, 'color': item.color, 'size_rb': sku['size_rb'], 'is_premium': bool(item.is_premium)})
    for size in ('42', '44'):
        catalog.append({'product_id': f'p40-{size}', 'site_article_id': 'i40', 'model_group_id': 'm40', 'name': 'Кроссовки беговые новые', 'title': 'Кроссовки беговые новые',
                        'description': 'лёгкие для бега, новая модель', 'brand': 'Puma', 'tg': 'Обувь', 'tpg1': 'Кроссовки', 'tpg2': 'Кроссовки низкие', 'gender': 'Мужской',
                        'season': 'ВЕСНА', 'year': '2026', 'color': 'синий', 'size_rb': size, 'vendor_article': 'PU-40', 'barcodes': [f'4600000000{size}'],
                        'site_sections': ['Кроссовки', 'Бег']})
    if catalog_mode == 'changes':  # только новый товар и изменённый бренд у i1
        catalog = [{**row, 'brand': 'Adidas'} if row['site_article_id'] == 'i1' else row for row in catalog if row['site_article_id'] in ('i1', 'i40')]
    (folder / 'catalog.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in catalog), encoding='utf-8')
    event = lambda event_id, customer, product, time, basket: {'event_id': event_id, 'event_type': 'purchase', 'purchase_id': basket, 'customer_id': customer, 'product_id': product,
                                                              'event_time': str(time)[:19], 'quantity': 1, 'amount': 100.0, 'unit_price': 100.0, 'channel': 'store',
                                                              'store_id': 's', 'age_band_at_event': '25-34'}
    window = purchases[(purchases.event_time >= start) & (purchases.event_time < stop)]
    events = [event(row.event_id, row.customer_id, row.product_id, row.event_time, row.basket_id) for row in window.itertuples()]
    day = end + pd.Timedelta(hours=12)
    events += [event(f'n{n}', f'c{2 * n + 1}', 'p40-42', day, f'nb{n}') for n in range(new_buyers)]
    (folder / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events), encoding='utf-8')
    (folder / 'customers.jsonl').write_text(json.dumps({'customer_id': 'c-new', 'age_band': '18-24', 'sex': 'female'}) + '\n', encoding='utf-8')
    (folder / 'stock.jsonl').write_text(''.join(json.dumps({'product_id': row['product_id'], 'store_id': 's', 'available': 5}) + '\n' for row in catalog), encoding='utf-8')
    return folder


def test_daily_feed_reaches_service_with_older_model(built, tmp_path):
    base, purchases, end = base_copy(built, tmp_path)
    root, live = tmp_path / 'segments', tmp_path / 'live'
    import_prepared(base, 'base', root)
    write_feed(tmp_path / 'inbox' / '2026-01-01', base, purchases, end)
    code, report = daily.run(tmp_path / 'inbox', root, live, keep=14, reports=tmp_path / 'reports', model=built[1])
    assert report['status'] == 'updated' and code in (0, 2), report
    assert report['imported'][0]['purchases'] > 30 and report['quality']['customers'] > 0
    service = Service(live, built[1])  # модель обучена до фида: новый товар ей неизвестен
    assert service.unseen_items == 1 and 'i40' in service.data.item_index and len(service.vectors) == service.catalog.n
    assert any(card['item_id'] == 'i40' for card in service.recommend(top_k=20)['recommendations'])  # продаётся — попадает в популярное
    assert daily.run(tmp_path / 'inbox', root, live, reports=tmp_path / 'reports', quality=False)[1]['status'] == 'nothing'  # повторно не грузится
    assert (tmp_path / 'reports' / 'history.jsonl').exists()


def test_bad_feeds_are_not_loaded(built, tmp_path):
    base, purchases, end = base_copy(built, tmp_path)
    root = tmp_path / 'segments'
    import_prepared(base, 'base', root)
    write_feed(tmp_path / 'inbox' / 'a', base, purchases, end, key='id_other_key')
    code, report = daily.run(tmp_path / 'inbox', root, tmp_path / 'live', reports=tmp_path / 'reports', quality=False)
    assert code == 1 and report['status'] == 'stopped' and 'ключ' in ' '.join(report['skipped'][0]['problems'])
    assert [segment.name for segment in segments(root)] == ['base'] and not (tmp_path / 'live').exists()
    old = write_feed(tmp_path / 'old' / 'b', base, purchases, end, generated='2020-01-01T00:00:00')
    assert any('не новее' in problem for problem in daily.check_feed(old, root))


def test_reload_swaps_only_healthy_data(built, tmp_path):
    base, purchases, end = base_copy(built, tmp_path)
    root, live = tmp_path / 'segments', tmp_path / 'live'
    import_prepared(base, 'base', root)
    write_feed(tmp_path / 'inbox' / 'f1', base, purchases, end)
    first = Service(base, built[1], rules_path=tmp_path / 'rules.json')
    first.prepared = live  # приложение работает на live, его и перечитывает
    daily.run(tmp_path / 'inbox', root, live, reports=tmp_path / 'reports', quality=False)
    journal = tmp_path / 'changes.jsonl'
    journal.write_text(json.dumps({'kind': 'purchase', 'customer_id': 'c1', 'product_id': 'p1-42', 'event_id': 'old', 'received_at': '2000-01-01T00:00:00'}) + '\n'
                       + json.dumps({'kind': 'purchase', 'customer_id': 'c1', 'product_id': 'p1-42', 'event_id': 'late', 'received_at': '2999-01-01T00:00:00'}) + '\n', encoding='utf-8')
    with TestClient(create_app(first, Journal(journal), api_key='', profiles=Profiles(tmp_path / 'profiles'))) as client:
        answer = client.post('/v1/admin/reload')
        assert answer.status_code == 200, answer.text
        assert answer.json()['items_unknown_to_model'] == 1 and answer.json()['journal'] == {'kept': 1, 'archived': 1, 'archive': answer.json()['journal']['archive']}
        assert client.get('/v1/status').json()['items'] == 41
        (live / 'purchases.parquet').write_bytes(b'not parquet')
        broken = client.post('/v1/admin/reload')
        assert broken.status_code == 500 and 'прежняя' in broken.json()['detail']
        assert len(client.post('/v1/recommendations', json={}).json()['recommendations']) == 10  # сайт ничего не заметил


def test_journal_rotation_keeps_only_later_changes(tmp_path):
    path = tmp_path / 'changes.jsonl'
    path.write_text('{"received_at": "2026-01-01T10:00:00"}\n{"received_at": "2026-01-02T10:00:00"}\nбитая строка\n', encoding='utf-8')
    result = Journal(path).rotate('2026-01-02T00:00:00')
    assert result['kept'] == 1 and result['archived'] == 2 and (tmp_path / result['archive']).exists()
    assert path.read_text(encoding='utf-8').count('\n') == 1


def test_retrain_gate_publish_and_rollback(built, tmp_path):
    good = {'loss_finite': True, 'loss_first': 7.5, 'loss_last': 7.3, 'warm_vs_popularity': {'difference': 0.01, 'low': 0.005, 'high': 0.015},
            'neural': {'warm': {'recall@10': 0.08}}}
    assert retrain.decide(good, None) == []
    assert retrain.decide({**good, 'warm_vs_popularity': {'difference': 0.0, 'low': -0.002, 'high': 0.002}}, None)
    assert retrain.decide({**good, 'loss_last': 7.6}, None)
    assert retrain.decide(good, {'neural': {'warm': {'recall@10': 0.11}}})  # на 27% хуже прошлой проверки
    final = tmp_path / 'final' / 'final.joblib'
    final.parent.mkdir()
    final.write_bytes(b'old')
    candidate = tmp_path / 'candidate.joblib'
    candidate.write_bytes(b'new')

    def broken_reload():
        raise RuntimeError('500')

    assert retrain.publish(candidate, final, broken_reload)['status'] == 'rolled_back' and final.read_bytes() == b'old'
    assert retrain.publish(candidate, final, lambda: {'status': 'ok'})['status'] == 'published' and final.read_bytes() == b'new'
    assert retrain.rollback(final)['status'] == 'rolled_back' and final.read_bytes() == b'old'
    code, report = retrain.run(built[0], built[1], tmp_path / 'generations', 'cpu', dry_run=True, limit=None, holdout_days=21)
    assert report['check']['requests'] > 0 and report['status'] in ('dry_run', 'rejected') and not (tmp_path / 'generations').exists()


def test_feed_with_only_changed_catalog(built, tmp_path):
    base, purchases, end = base_copy(built, tmp_path)
    root, live = tmp_path / 'segments', tmp_path / 'live'
    import_prepared(base, 'base', root)
    write_feed(tmp_path / 'inbox' / 'changes', base, purchases, end, catalog_mode='changes')
    code, report = daily.run(tmp_path / 'inbox', root, live, reports=tmp_path / 'reports', quality=False)
    assert report['status'] == 'updated', report.get('errors')
    window = purchases[purchases.event_time >= end - pd.Timedelta(days=13)]
    assert report['imported'][0]['purchases'] == len(window) + 30  # события по старым товарам привязаны через прежний каталог
    items = pd.read_parquet(live / 'items.parquet').set_index('item_id')
    assert len(items) == 41 and items.loc['i1', 'brand'] == 'Adidas' and items.loc['i2', 'brand'] == 'Nike'
    assert len(pd.read_parquet(live / 'skus.parquet')) == 82
    search = pd.read_parquet(live / 'search.parquet').set_index('product_id')  # поля для будущего поиска копятся с каталогом
    assert search.loc['p40-42', 'vendor_article'] == 'PU-40' and list(search.loc['p40-44', 'site_sections']) == ['Кроссовки', 'Бег']