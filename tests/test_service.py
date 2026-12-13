import json
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mysport_rec.api import create_app
from mysport_rec.evaluate import load_dataset, to_day
from mysport_rec.neural import DEFAULTS, train_model
from mysport_rec.rules import RuleSet, parse_rule
from mysport_rec.service import Service

TODAY_TEXT = '2026-01-01'


def write_prepared(path):
    names, skus = [], []
    n_items = 40
    for n in range(n_items):
        sport = n < 20
        names.append({'item_id': f'i{n}', 'model_id': f'm{n // 2 if n >= 36 else n}', 'is_packaging': False, 'is_premium': n % 5 == 0, 'n_skus': 2,
                      'title': 'Кроссовки беговые' if sport else 'Куртка зимняя', 'description': 'лёгкие для бега' if sport else 'тёплая для зимы', 'composition': '',
                      'tg': 'Обувь' if sport else 'Одежда', 'tpg1': 'Кроссовки' if sport else 'Куртки', 'tpg2': 'Кроссовки низкие' if sport else 'Куртка', 'brand': 'Puma' if n % 2 else 'Nike',
                      'gender': 'Мужской', 'season': 'ВЕСНА', 'sport': None, 'year': '2025', 'color': 'чёрный'})
        for size in ('42', '44'):
            skus.append({'product_id': f'p{n}-{size}', 'item_id': f'i{n}', 'size_rb': size, 'size_eu': None, 'size_uk': None, 'size_us': None, 'is_packaging': False})
    pd.DataFrame(names).to_parquet(path / 'items.parquet')
    pd.DataFrame(skus).to_parquet(path / 'skus.parquet')
    rng = np.random.default_rng(0)
    rows, customers = [], []
    for customer in range(200):
        group = customer % 2
        customers.append({'customer_id': f'c{customer}', 'age_band': '25-34', 'sex': 'male' if group else 'female'})
        for visit in range(4):
            item = rng.integers(0, 18) + (20 if group else 0)
            day = pd.Timestamp('2025-09-01') + pd.Timedelta(days=int(rng.integers(0, 100)))
            rows.append({'customer_id': f'c{customer}', 'product_id': f'p{item}-42', 'item_id': f'i{item}', 'event_time': day, 'basket_id': f'{customer}-{visit}', 'age_band_at_event': '25-34', 'channel': 'store'})
    pd.DataFrame(rows).sort_values('event_time').to_parquet(path / 'purchases.parquet')
    pd.DataFrame(customers).to_parquet(path / 'customers.parquet')
    stock = [{'product_id': s['product_id'], 'store_id': 's', 'organization_id': 'o', 'available': 5.0} for s in skus]
    pd.DataFrame(stock).to_parquet(path / 'availability.parquet')
    pd.DataFrame({'item_id': [f'i{n}' for n in range(n_items)], 'price': 100.0, 'margin': 10.0, 'sold_lines': 1, 'margin_class': 1}).to_parquet(path / 'item_economics.parquet')


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp('prepared')
    write_prepared(path)
    data = load_dataset(path)
    until = int(data.item_days.max()) + 1
    config = {**DEFAULTS, 'epochs': 15, 'batch': 64, 'dim': 16, 'hidden': 32, 'text_dim': 4, 'lr': 5e-3, 'use_ids': False}
    model, info = train_model(data, until, config, 'cpu', log=lambda _: None)
    artifact = path / 'final.joblib'
    joblib.dump({'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'config': config, 'vectorizer': info['vectorizer'], 'svd': info['svd'],
                 'item_ids': data.items.item_id.tolist(), 'trained_until': until}, artifact)
    return path, artifact


@pytest.fixture
def service(built):
    return Service(built[0], built[1], log_path=built[0] / 'log.jsonl')


def titles(response):
    return [c['title'] for c in response['recommendations']]


def test_scenarios_are_detected(service):
    assert service.recommend()['scenario'] == 'anonymous'
    assert service.recommend(sex='male')['scenario'] == 'profile'
    assert service.recommend(age_band='25-34')['scenario'] == 'profile'
    assert service.recommend(customer_id='c1')['scenario'] == 'history'
    assert service.recommend(customer_id='неизвестный')['scenario'] == 'anonymous'


def test_history_changes_recommendations_without_training(service):
    weights = service.vectors.clone()
    runner = service.recommend(customer_id='c0')
    jacket = service.recommend(customer_id='c1')
    assert sum('Кроссовки' in t for t in titles(runner)) > sum('Кроссовки' in t for t in titles(jacket))
    before = [c['item_id'] for c in jacket['recommendations']]
    # после покупки товар исчезает из выдачи, веса не меняются
    service.add_purchase('c1', jacket['recommendations'][0]['product_id'])
    after = [c['item_id'] for c in service.recommend(customer_id='c1')['recommendations']]
    assert before[0] not in after
    assert (service.vectors == weights).all()


def test_only_available_items_and_replacement(service):
    first = service.recommend()['recommendations'][0]
    for sku in service.item_skus[service.data.item_index[first['item_id']]]:
        service.set_stock(sku['product_id'], 0)
    response = service.recommend()
    assert first['item_id'] not in [c['item_id'] for c in response['recommendations']]
    assert len(response['recommendations']) == 10
    assert all(c['available'] > 0 for c in response['recommendations'])


def test_guessed_size_lowers_but_never_hides(service):
    # Покупатель брал размер 42. Пока он есть, обещаем именно его.
    before = service.recommend(customer_id='c1')
    jackets = [c for c in before['recommendations'] if c['type'] == 'Куртка']
    assert jackets and all(c['size'] == '42' and c['size_status'] == 'matches' for c in jackets)
    # Размер 42 закончился: куртки остаются в выдаче с другим размером и честным статусом, а не исчезают.
    for product in list(service.available):
        if product.endswith('-42'):
            service.set_stock(product, 0)
    after = service.recommend(customer_id='c1')
    jackets = [c for c in after['recommendations'] if c['type'] == 'Куртка']
    assert jackets and all(c['size'] == '44' and c['size_status'] == 'other_size' for c in jackets)
    assert 'size_missing' not in after['rejected']


def test_size_ranges_match_by_overlap():
    from mysport_rec.signals import choose_sku
    skus = [{'product_id': 'a', 'size_rb': '48-50'}, {'product_id': 'b', 'size_rb': '54'}]
    stock = {'a': 1, 'b': 5}
    assert choose_sku(skus, {'50': 1.0}, stock) == (skus[0], 'matches')
    assert choose_sku(skus, {'44': 1.0}, stock) == (skus[1], 'other_size')
    assert choose_sku(skus, {'44': 1.0}, stock, strict=True) == (None, 'size_missing')


def test_history_list_has_other_color_slot(service):
    # Модель m18 выпускается в двух цветах (товары 36 и 37); c1 покупал товар 37 и получает второй цвет.
    days, items, _ = service.history('c1')
    bought_models = {service.catalog.model_id[i] for i in items}
    cards = service.recommend(customer_id='c1')['recommendations']
    assert len(cards) == 10
    model_of = lambda card: service.catalog.model_id[service.data.item_index[card['item_id']]]
    assert [c['item_id'] for c in cards if c['source'] == 'other_color'] == ['i36'] and model_of(cards[-1]) in bought_models
    models = [model_of(c) for c in cards]
    assert len(models) == len(set(models))


def test_profile_and_anonymous_use_the_chosen_sources(service):
    assert {c['source'] for c in service.recommend(sex='male')['recommendations']} <= {'neural', 'trend'}
    assert {c['source'] for c in service.recommend()['recommendations']} <= {'popular', 'trend'}


def test_requested_size_is_strict(service):
    response = service.recommend(requested_size='44')
    assert response['recommendations'] and all(c['size'] == '44' for c in response['recommendations'])
    assert service.recommend(requested_size='99')['recommendations'] == []


def test_one_card_per_model(service):
    models = [service.catalog.model_id[service.data.item_index[c['item_id']]] for c in service.recommend(top_k=30)['recommendations']]
    assert len(models) == len(set(models))


def rule_for(today, multiplier=1.5, **match):
    return parse_rule({'id': 'r', 'name': 'x', 'start': str(today), 'end': str(today + timedelta(days=3)), 'multiplier': multiplier, 'match': match or {'brands': ['Puma']}})


def test_rule_raises_brand_within_limits_and_never_breaks_stock(service):
    neutral = service.recommend(customer_id='c1', top_k=10)
    service.reload_rules(RuleSet([rule_for(service.as_of)], 'v1', max_brand_share=0.5, max_boosted_share=1.0))
    boosted = service.recommend(customer_id='c1', top_k=10)
    assert boosted['rules_version'] == 'v1'
    puma_before = sum(c['brand'] == 'Puma' for c in neutral['recommendations'])
    puma_after = sum(c['brand'] == 'Puma' for c in boosted['recommendations'])
    assert puma_after >= puma_before and puma_after <= 5  # квота бренда
    assert all(c['available'] > 0 for c in boosted['recommendations'])
    # индекс соответствия считается по базе: правило его не завышает
    for card in boosted['recommendations']:
        if card['rules']:
            assert card['base_score'] != card['final_score']
    service.reload_rules(RuleSet([rule_for(service.as_of)], 'off', enabled=False))
    assert not any(c['rules'] for c in service.recommend(customer_id='c1')['recommendations'])


def test_new_item_without_sales_gets_into_personal_list(service):
    service.add_item('new1', 'Кроссовки беговые', 'лёгкие для бега', {'tg': 'Обувь', 'tpg1': 'Кроссовки', 'tpg2': 'Кроссовки низкие', 'brand': 'Puma', 'gender': 'Мужской', 'season': 'ВЕСНА', 'year': '2025', 'color': 'чёрный'},
                     [{'product_id': 'new1-42', 'size_rb': '42', 'available': 3}])
    response = service.recommend(customer_id='c0', top_k=40)
    assert 'new1' in [c['item_id'] for c in response['recommendations']]
    service.set_stock('new1-42', 0)
    assert 'new1' not in [c['item_id'] for c in service.recommend(customer_id='c0', top_k=40)['recommendations']]


def test_similar_excludes_itself_and_keeps_group(service):
    result = service.similar('i1')
    assert result and all(c['item_id'] != 'i1' for c in result)
    assert all('Кроссовки' in c['title'] for c in result)


def test_log_has_no_customer_id(service, built):
    service.recommend(customer_id='c1')
    text = (built[0] / 'log.jsonl').read_text(encoding='utf-8')
    record = json.loads(text.strip().splitlines()[-1])
    assert 'customer_id' not in text and record['has_customer'] is True and record['positions'][0]['position'] == 1


def test_api_flow(service):
    client = TestClient(create_app(service))
    with client:
        assert client.get('/health').json() == {'status': 'ok'}
        assert client.get('/ready').status_code == 200
        response = client.post('/v1/recommendations', json={'customer_id': 'c1'})
        assert response.status_code == 200 and response.json()['scenario'] == 'history'
        assert client.post('/v1/recommendations', json={'sex': 'x'}).status_code == 422
        assert client.post('/v1/recommendations', json={'top_k': 1000}).status_code == 422
        today = service.as_of
        rule = {'id': 'r', 'name': 'x', 'start': str(today), 'end': str(today + timedelta(days=3)), 'multiplier': 1.5, 'match': {'brands': ['Puma']}}
        preview = client.post('/v1/rules/preview', json={'body': {'version': 'p', 'rules': [rule]}, 'customer': {'customer_id': 'c1'}})
        assert preview.status_code == 200 and preview.json()['before'] and service.rules.version == 'neutral'
        assert client.post('/v1/rules', json={'version': 'bad', 'rules': [{**rule, 'multiplier': 9}]}).status_code == 422
        unknown = client.post('/v1/events/purchases', json={'events': [{'customer_id': 'c1', 'product_id': 'нет'}]}).json()
        assert unknown == {'accepted': 0, 'duplicate': 0, 'unknown_product': ['нет']}
        assert client.get('/v1/items/нет/similar').status_code == 404
        assert client.get('/').status_code == 200
        customers = client.get('/v1/demo/customers?min_days=1').json()['customers']
        assert customers and client.get(f"/v1/customers/{customers[0]['customer_id']}/history").json()['items']
        options = client.get('/v1/rules/options').json()
        assert {'brand', 'tg', 'tpg2', 'gender', 'season', 'sport', 'year', 'price', 'flags'} <= set(options)


def test_empty_item_attributes_do_not_break_json(service):
    # В реальном каталоге у части товаров нет сезона или бренда; NaN в ответе давал HTTP 500.
    service.catalog.season[:] = np.nan
    service.catalog.brand[0::3] = None
    json.dumps(service.recommend(), allow_nan=False)
    json.dumps(service.recommend(customer_id='c1'), allow_nan=False)


def test_permanent_group_rules_for_chosen_customers(service):
    from mysport_rec.rules import RuleError, multipliers, parse_ruleset
    today = service.as_of
    raw = {'version': 'g1', 'max_boosted_share': 1.0,
           'groups': [{'name': 'Кроссовки', 'field': 'tpg2', 'values': ['Кроссовки низкие']}, {'name': 'Пума', 'field': 'brands', 'values': ['Puma']}],
           'rules': [{'id': 'up', 'name': 'Поднять', 'start': str(today - timedelta(days=400)), 'end': None, 'multiplier': 1.5,
                      'match': {'groups': ['Кроссовки'], 'scenarios': ['anonymous']}},
                     {'id': 'down', 'name': 'Опустить', 'start': str(today), 'multiplier': 0.5, 'match': {'groups': ['Пума']}}]}
    rules = parse_ruleset(raw)
    assert rules.rules[0].end is None and rules.rules[0].active(today + timedelta(days=3650))  # бессрочное
    sneakers = service.catalog.tpg2 == 'Кроссовки низкие'
    puma = service.catalog.brand == 'Puma'
    factor, _ = multipliers(rules, service.catalog, today, 'anonymous')
    assert np.allclose(factor[sneakers & ~puma], 1.5) and np.allclose(factor[sneakers & puma], 0.75) and np.allclose(factor[~sneakers & puma], 0.5)
    factor, _ = multipliers(rules, service.catalog, today, 'history')  # подъём только для покупателей без карты
    assert np.allclose(factor[sneakers & ~puma], 1.0) and np.allclose(factor[puma], 0.5)
    with pytest.raises(RuleError):
        parse_ruleset({**raw, 'groups': raw['groups'][:1]})  # правило ссылается на удалённую группу
    service.reload_rules(rules)
    anonymous = service.recommend()['recommendations']
    assert all(c['brand'] != 'Puma' or c['rules'] for c in anonymous)
    assert {c['rules'] and 'up' in c['rules'] for c in anonymous if c['type'] == 'Кроссовки низкие' and c['brand'] != 'Puma'} <= {True}
    with TestClient(create_app(service, api_key='')) as client:
        assert client.post('/v1/rules', json={**raw, 'groups': []}).status_code == 422
        assert client.post('/v1/rules', json=raw).status_code == 200
        saved = client.get('/v1/rules').json()
        assert [g['name'] for g in saved['groups']] == ['Кроссовки', 'Пума'] and saved['rules'][0]['end'] is None


def test_images_from_1c_csv_reach_cards(built, tmp_path):
    import shutil
    import zipfile
    from mysport_rec.images import build
    prepared = tmp_path / 'prepared'
    shutil.copytree(built[0], prepared)
    archive = tmp_path / 'dataset.zip'
    with zipfile.ZipFile(archive, 'w') as target:
        target.writestr('site_articles.jsonl', '\n'.join(json.dumps({'entity_id': f'i{n}', 'fields': {'Код': f'{1000 + n}'}}) for n in range(40)))
    csv = tmp_path / 'images.csv'
    rows = ['site_article_code;image_url'] + [f'{1000 + n};https://mysport.by/upload/internal/{n}.webp' for n in range(20)] + ['1039;http://не-https']
    csv.write_text('\n'.join(rows), encoding='utf-8-sig')
    assert build(csv, archive, prepared) == {'rows_in_csv': 20, 'items_with_image': 20, 'items_total': 40, 'share': 0.5}
    service = Service(prepared, built[1])
    cards = service.recommend(customer_id='c0', top_k=20)['recommendations']
    with_image = {c['item_id']: c['image'] for c in cards if c['image']}
    assert with_image and all(url == f"https://mysport.by/upload/internal/{item[1:]}.webp" for item, url in with_image.items())
    assert all(c['image'] is None for c in cards if int(c['item_id'][1:]) >= 20)


def test_simulated_date_hides_later_purchases_and_can_be_reset(service):
    days, _, _ = service.history('c1')
    middle = sorted(days)[len(days) // 2]
    as_date = lambda day: (pd.Timestamp('2000-01-01') + pd.Timedelta(days=int(day))).date()
    service.set_date(as_date(middle))
    assert service.date_simulated and all(day < middle for day in service.history('c1')[0])
    response = service.recommend(customer_id='c1')
    assert response['date_simulated'] and response['as_of'] == str(as_date(middle)) and len(response['recommendations']) == 10
    with pytest.raises(ValueError):
        service.set_date(as_date(service.data_today + 1))  # позже данных нельзя
    with TestClient(create_app(service, api_key='')) as client:
        assert client.post('/v1/demo/date', json={'date': None}).json()['date_simulated'] is False
        assert client.post('/v1/demo/date', json={'date': '2001-01-01'}).status_code == 422
    assert list(service.history('c1')[0]) == list(days)


def test_api_key_is_required_when_set(service):
    with TestClient(create_app(service, api_key='секрет'.encode().hex())) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/v1/status').status_code == 401
        assert client.get('/v1/status', headers={'X-Api-Key': 'wrong'}).status_code == 401
        assert client.get('/v1/status', headers={'X-Api-Key': 'секрет'.encode().hex()}).status_code == 200


def test_changes_survive_restart_and_are_not_doubled(built, tmp_path):
    from mysport_rec.state import Journal
    journal_path = tmp_path / 'changes.jsonl'
    first = Service(built[0], built[1])
    with TestClient(create_app(first, Journal(journal_path), api_key='')) as client:
        event = {'event_id': 'e1', 'customer_id': 'новый', 'product_id': 'p30-42'}
        assert client.post('/v1/events/purchases', json={'events': [event]}).json()['accepted'] == 1
        assert client.post('/v1/events/purchases', json={'events': [event]}).json()['duplicate'] == 1  # повтор из 1С
        assert client.post('/v1/stock', json={'rows': [{'product_id': 'p0-42', 'available': 0}]}).json() == {'accepted': 1}
    # перезапуск: новый сервис из той же копии и проигрывание журнала
    second = Service(built[0], built[1])
    journal = Journal(journal_path)
    assert journal.replay(second) == {'applied': 2, 'skipped': 0}
    assert second.customer_history('новый')['purchases'] == 1 and second.available['p0-42'] == 0
    assert journal.purchase(second, 'новый', 'p30-42', 'e1') == 'duplicate'


def test_rules_are_saved_to_file_and_cover_item_attributes(built, tmp_path):
    rules_path = tmp_path / 'rules.json'
    first = Service(built[0], built[1], rules_path=rules_path)
    with TestClient(create_app(first, api_key='')) as client:
        today = first.as_of
        rule = {'id': 'r1', 'name': 'Спорт', 'start': str(today), 'end': str(today + timedelta(days=5)), 'multiplier': 1.4,
                'match': {'tg': ['Обувь'], 'gender': ['Мужской'], 'premium': True}}
        assert client.post('/v1/rules', json={'version': 'v7', 'rules': [rule]}).status_code == 200
        assert client.post('/v1/rules', json={'version': 'bad', 'rules': [{**rule, 'match': {'tg': 'Обувь'}}]}).status_code == 422
    restarted = Service(built[0], built[1], rules_path=rules_path)
    assert restarted.rules.version == 'v7'
    from mysport_rec.rules import rule_mask
    mask = rule_mask(restarted.rules.rules[0], restarted.catalog)
    assert mask.any() and all(restarted.catalog.tg[mask] == 'Обувь') and all(restarted.catalog.is_premium[mask])


def test_cycle_lowers_same_type_for_same_person_only():
    from mysport_rec.cycles import CycleRules, same_person
    types = np.array(['Куртка', 'Куртка', 'Куртка', 'Куртка', 'Шапка'], dtype=object)
    genders = np.array(['Мужской', 'Женский', 'Мужской, Женский', 'Подростковый', 'Мужской'], dtype=object)
    rules = CycleRules(types, genders, {'Куртка': 365}, float(np.log(5.0)))
    assert set(rules.items([100], [0], 200)) == {0, 2}  # мужская куртка: мужские и унисекс ниже, женские и подростковые нет
    assert rules.items([100], [3], 200) == {}  # подростку через год нужен следующий размер
    assert rules.items([100], [0], 500) == {}  # цикл прошёл
    assert rules.items([100], [4], 200) == {}  # у шапки цикла нет
    scores = rules.apply(np.zeros(5), [100], [0], 200)
    assert np.allclose(scores, [-np.log(5.0), 0, -np.log(5.0), 0, 0])
    assert same_person('Мужской', '48', 'Мужской', '50') and not same_person('Мужской', '48', 'Мужской', '56')
    assert not same_person('Подростковый', '146', 'Подростковый', '152') and not same_person('Мужской', '48', 'Женский', '48')


def test_repeat_profile_counts_same_person_repeats():
    from mysport_rec.cycles import repeat_profile
    lines = pd.DataFrame({'customer_id': ['a', 'a', 'b', 'b', 'c'], 'day': [0, 300, 0, 300, 0], 'tpg2': ['Куртка'] * 5,
                          'gender': ['Мужской', 'Мужской', 'Мужской', 'Женский', 'Мужской'], 'size': ['48', '50', '48', '44', '52']})
    row = repeat_profile(lines, last_day=1000).loc['Куртка']
    assert row.buyers == 3 and np.isclose(row.person_365, 1 / 3) and np.isclose(row.any_365, 2 / 3)


def test_cycle_rule_in_service_and_api(built, tmp_path):
    from mysport_rec.rules import RuleError, parse_ruleset
    service = Service(built[0], built[1], rules_path=tmp_path / 'rules.json')
    customer = 'c1'  # покупал только куртки
    plain = service.recommend(customer_id=customer)['recommendations']
    raw = {'version': 'c1', 'cycles': [{'id': 'jackets', 'name': 'Куртки раз в год', 'days': 365, 'power': 'hide', 'match': {'tpg2': ['Куртка']}}]}
    service.reload_rules(parse_ruleset(raw))
    cycled = service.recommend(customer_id=customer)['recommendations']
    # В тестовом каталоге два типа, и квота типа всё равно добирает куртки, поэтому проверяем места, а не число.
    first_jacket = lambda cards: min(i for i, card in enumerate(cards) if card['type'] == 'Куртка')
    assert plain[0]['type'] == 'Куртка' and first_jacket(cycled) > first_jacket(plain)
    assert all(card.get('cycle') for card in cycled if card['type'] == 'Куртка')
    assert not any(card['source'] == 'other_color' and card['type'] == 'Куртка' for card in cycled)  # слот другого цвета не обходит цикл
    with pytest.raises(RuleError):
        parse_ruleset({'cycles': [{'id': 'x', 'name': 'x', 'days': 5, 'match': {'tpg2': ['Куртка']}}]})
    with pytest.raises(RuleError):
        parse_ruleset({'cycles': [{'id': 'x', 'name': 'x', 'days': 365, 'match': {'premium': True}}]})
    with TestClient(create_app(service, api_key='')) as client:
        assert client.post('/v1/rules', json=raw).status_code == 200
        assert client.get('/v1/rules').json()['cycles'][0]['days'] == 365
    assert Service(built[0], built[1], rules_path=tmp_path / 'rules.json').rules.cycles[0].power == 'hide'


def test_co_purchases_count_baskets_and_skip_same_model():
    from mysport_rec.signals import co_purchases
    baskets = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    items = np.array([0, 1, 0, 1, 0, 2, 0, 3, 4])
    days = np.full(len(items), 10)
    models = np.array([0, 1, 2, 3, 3])  # 3 и 4 — цвета одной модели
    result = co_purchases(baskets, items, days, until=11, models=models, decay_days=None)
    others, scores, counts = result[0]
    assert others[0] == 1 and counts[0] == 2  # 0 и 1 вместе в двух чеках
    assert 4 not in result.get(3, (np.array([]),))[0]  # другой цвет той же модели не сосед
    assert co_purchases(baskets, items, days, until=10, models=models) == {}  # будущие чеки не учитываются


def test_bought_together_block_puts_co_purchases_first(service):
    index = service.data.item_index
    anchor, often, once = index['i0'], index['i20'], index['i21']
    service.bought_together = {anchor: (np.array([often, once]), np.array([5.0, 9.0]), np.array([4, 1]))}
    cards = service.complementary('i0', top_k=6)
    assert cards[0]['item_id'] == 'i20' and cards[0]['source'] == 'bought_together'
    assert not any(card['item_id'] == 'i21' and card['source'] == 'bought_together' for card in cards)  # один общий чек — случайность
    assert len({card['item_id'] for card in cards}) == len(cards) and all(card['item_id'] != 'i0' for card in cards)
    popular_types = [card['type'] for card in cards if card['source'] == 'popular']
    assert all(popular_types.count(name) <= 2 for name in popular_types)  # добор популярным не забивает блок одним типом
    with TestClient(create_app(service, api_key='')) as client:
        assert client.get('/v1/items/i0/complementary', params={'top_k': 3}).json()['items'][0]['item_id'] == 'i20'
        assert client.get('/v1/items/nope/complementary').status_code == 404


def test_exclude_rule_hides_items_everywhere(service):
    from mysport_rec.rules import RuleError, excluded, parse_ruleset
    today = str(service.as_of)
    hide_puma = {'id': 'no-puma', 'name': 'Без Puma', 'start': today, 'end': None, 'multiplier': 0, 'match': {'brands': ['Puma']}}
    service.reload_rules(parse_ruleset({'version': 'x', 'rules': [hide_puma]}))
    customer = 'c1'
    lists = [service.recommend()['recommendations'], service.recommend(customer_id=customer)['recommendations'],
             service.similar('i0', customer_id=customer), service.complementary('i0', customer_id=customer)]
    assert all(lists) and all(card['brand'] != 'Puma' for cards in lists for card in cards)  # и места «другой цвет», и добор
    only_anonymous = {**hide_puma, 'match': {'brands': ['Puma'], 'scenarios': ['anonymous']}}
    service.reload_rules(parse_ruleset({'version': 'y', 'rules': [only_anonymous]}))
    assert all(card['brand'] != 'Puma' for card in service.recommend()['recommendations'])
    assert excluded(service.rules, service.catalog, service.as_of, 'history').sum() == 0
    service.reload_rules(parse_ruleset({'version': 'z', 'enabled': False, 'rules': [hide_puma]}))
    assert excluded(service.rules, service.catalog, service.as_of, 'anonymous').sum() == 0  # выключатель правил снимает и исключения
    with pytest.raises(RuleError):
        parse_ruleset({'rules': [{**hide_puma, 'multiplier': 0.2}]})


def test_price_level_and_own_brand_conditions(service):
    from mysport_rec.rules import RuleError, excluded, multipliers, parse_ruleset, price_levels
    levels = price_levels(np.array([10, 20, 30, 40, 50, 60, 5, np.nan, 7]), np.array(['a'] * 6 + ['b', 'b', 'b'], dtype=object))
    assert levels[:6].tolist() == ['low', 'low', 'mid', 'mid', 'high', 'high'] and levels[7] == 'unknown' and levels[6] == 'unknown'  # в типе b две цены
    today = str(service.as_of)
    customer = next(c for c in ('c1', 'c3', 'c5', 'c7') if 'Puma' in service.own_brands(service.history(c)[1]))
    unknown_puma = {'id': 'u', 'name': 'Puma, если не брал', 'start': today, 'multiplier': 0, 'match': {'brands': ['Puma'], 'own_brand': False}}
    service.reload_rules(parse_ruleset({'version': 'own', 'rules': [unknown_puma]}))
    assert all(card['brand'] != 'Puma' for card in service.recommend()['recommendations'])  # без карты брендов «своих» нет
    assert any(card['brand'] == 'Puma' for card in service.recommend(customer_id=customer, top_k=20)['recommendations'])
    assert excluded(service.rules, service.catalog, service.as_of, 'history', {'Puma'}).sum() == 0
    service.catalog.price_level[:] = np.where(np.arange(service.catalog.n) % 2, 'low', 'high')
    cheap = {'id': 'c', 'name': 'Дешёвые ниже', 'start': today, 'multiplier': 0.5, 'match': {'price_level': ['low']}}
    factor, _ = multipliers(parse_ruleset({'version': 'p', 'rules': [cheap]}), service.catalog, service.as_of, 'anonymous')
    assert np.allclose(factor[1::2], 0.5) and np.allclose(factor[0::2], 1.0)
    for bad in ({'price_level': ['cheap']}, {'own_brand': False}, {'brands': ['Puma'], 'own_brand': 'нет'}):
        with pytest.raises(RuleError):
            parse_ruleset({'rules': [{**cheap, 'match': bad}]})


def test_profiles_save_apply_export_import(service, tmp_path):
    from mysport_rec.profiles import Profiles
    service.rules_path = tmp_path / 'rules.json'
    profiles = Profiles(tmp_path / 'profiles')
    with TestClient(create_app(service, api_key='', profiles=profiles)) as client:
        listed = client.get('/v1/profiles').json()['profiles']
        assert {'neutral', 'premium-demo'} <= {row['id'] for row in listed} and all(row['builtin'] for row in listed)
        applied = client.post('/v1/profiles/premium-demo/apply').json()
        assert applied['version'].startswith('premium-demo@') and service.rules.groups['Бюджетные бренды']
        assert any(row['id'] == 'previous' for row in client.get('/v1/profiles').json()['profiles'])  # прежние правила сохранены
        mine = client.post('/v1/profiles', json={'name': 'Мой эксперимент', 'description': 'проба'}).json()
        exported = client.get(f"/v1/profiles/{mine['id']}/export")
        assert 'attachment' in exported.headers['content-disposition'] and exported.json()['rules']['groups']
        current = client.get('/v1/profiles/current/export').json()
        assert len(current['rules']['rules']) == len(service.rules.rules)
        imported = client.post('/v1/profiles/import', json=exported.json()).json()
        assert imported['id'] != mine['id'] and imported['name'] == 'Мой эксперимент'
        broken = {**exported.json(), 'rules': {**exported.json()['rules'], 'rules': [{'id': 'x', 'name': 'x', 'start': '2026-01-01', 'multiplier': 9, 'match': {'brands': ['A']}}]}}
        assert client.post('/v1/profiles/import', json=broken).status_code == 422
        assert client.post('/v1/profiles/import', json={'hello': 1}).status_code == 422
        assert client.post('/v1/profiles/previous/apply').status_code == 200 and not service.rules.groups  # откат к нейтральным
        assert client.delete('/v1/profiles/neutral').status_code == 409
        assert client.delete(f"/v1/profiles/{mine['id']}").status_code == 200
        assert client.get(f"/v1/profiles/{mine['id']}").status_code == 404


def test_complementary_slot_comes_from_co_purchases(service):
    days, items, _ = service.history('c1')
    recent = items[days >= service.today - 90]
    assert len(recent)
    bought = set(items.tolist())
    partner = next(i for i in range(service.catalog.n) if i not in bought and service.active[i] and service.catalog.model_id[i] not in {service.catalog.model_id[j] for j in bought})
    service.bought_together = {int(recent[-1]): (np.array([partner]), np.array([3.0]), np.array([5]))}
    cards = service.recommend(customer_id='c1', top_k=10)['recommendations']
    slot = [card for card in cards if card['source'] == 'complementary']
    assert len(slot) == 1 and slot[0]['item_id'] == service.catalog.item_id[partner]
    service.bought_together = {}
    assert not any(card['source'] == 'complementary' for card in service.recommend(customer_id='c1', top_k=10)['recommendations'])  # без совместных покупок места нет
