"""Подготовка обучающих таблиц из ZIP обработки ДатасетРекомендаций. ZIP только читается."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

PROPERTIES = ['Бренд', 'ТГ', 'ТПГ1', 'ТПГ2', 'Пол', 'Сезон', 'Год', 'Вид спорта', 'Цвет', 'Цвет для фильтра',
              'Размер', 'Размер РБ', 'Размер РБ описание', 'Размер EU', 'Размер UK', 'Размер US']
SIZE_PROPERTIES = {'Размер РБ': 'size_rb', 'Размер РБ описание': 'size_rb_text', 'Размер EU': 'size_eu',
                   'Размер UK': 'size_uk', 'Размер US': 'size_us', 'Размер': 'size_raw'}
ITEM_CATEGORICAL = {'Бренд': 'brand', 'ТГ': 'tg', 'ТПГ1': 'tpg1', 'ТПГ2': 'tpg2', 'Пол': 'gender', 'Сезон': 'season',
                    'Год': 'year', 'Цвет для фильтра': 'color', 'Вид спорта': 'sport'}
# Единичные мусорные значения справочников считаем неизвестными, а не отдельными категориями.
INVALID_VALUES = {'Пол': {'0'}, 'Сезон': {'10'}}
PACKAGING_BRANDS = {'MySPORT'}
TAG_RE = re.compile(r'<[^>]+>')
SPACE_RE = re.compile(r'\s+')


def rows(archive: ZipFile | Path, name: str):
    """Строки таблицы name.jsonl из ZIP обработки или из папки ежедневного фида (feeds.py); пустые строки пропускаются."""
    filename = name + '.jsonl'
    if isinstance(archive, Path):
        if not (archive / filename).exists():
            return
        with (archive / filename).open(encoding='utf-8-sig') as text:
            for line in text:
                if line.strip():
                    yield json.loads(line)
        return
    if filename not in archive.namelist():
        return
    with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig') as text:
        for line in text:
            yield json.loads(line)


def clean_text(value) -> str:
    return SPACE_RE.sub(' ', TAG_RE.sub(' ', str(value or ''))).strip()


def normalize_multi(value: str) -> str:
    """'фитнес,бег' и 'бег, фитнес' — одно значение."""
    parts = sorted({part.strip().lower() for part in value.split(',') if part.strip()})
    return ','.join(parts)


def most_common(values):
    return Counter(values).most_common(1)[0][0] if values else None


def read_catalog(archive: ZipFile):
    products, groups = {}, set()
    for row in rows(archive, 'products'):
        fields = row.get('fields') or {}
        if fields.get('ЭтоГруппа') is True:
            groups.add(row['product_id'])
            continue
        products[row['product_id']] = {
            'product_id': row['product_id'],
            'article_id': row.get('site_article_id'),
            'model_id': row.get('model_group_id'),
            'name': clean_text(fields.get('Наименование')),
            'is_premium': fields.get('Премиум') is True,
            'is_new_flag': fields.get('Новинка') is True,
            'is_super_price': fields.get('СуперЦена') is True,
            'is_shoes': fields.get('ЭтоОбувь') is True,
            'deleted': fields.get('ПометкаУдаления') is True,
        }
    definitions = {r['entity_id']: str((r.get('fields') or {}).get('Наименование')) for r in rows(archive, 'property_definitions')}
    values = {r['entity_id']: clean_text((r.get('fields') or {}).get('Наименование')) for r in rows(archive, 'property_values')}
    wanted = set(PROPERTIES)
    for row in rows(archive, 'product_table_rows'):
        if row.get('table_part') != 'Характеристики':
            continue
        product = products.get(row.get('entity_id'))
        if product is None:
            continue
        fields = row.get('fields') or {}
        name = definitions.get(fields.get('Характеристика'))
        if name not in wanted:
            continue
        label = values.get(fields.get('Значение'))
        if label and label not in INVALID_VALUES.get(name, ()):
            product[name] = label
    return products, groups


def read_articles(archive: ZipFile):
    articles = {}
    for row in rows(archive, 'site_articles'):
        fields = row.get('fields') or {}
        description = max((clean_text(fields.get(key)) for key in ('Описание', 'Описание2')), key=len)
        articles[row['entity_id']] = {'title': clean_text(fields.get('Наименование')), 'description': description,
                                      'composition': clean_text(fields.get('Состав'))}
    sections = defaultdict(set)
    for row in rows(archive, 'site_article_rows'):
        if row.get('table_part') == 'РазделыСайта':
            section = (row.get('fields') or {}).get('Раздел')
            if section:
                sections[row['entity_id']].add(section)
    return articles, sections


def build_tables(products: dict, articles: dict, sections: dict):
    """SKU и товарная единица рекомендации: артикул сайта, иначе модель, иначе сам SKU."""
    sku_rows, by_item = [], defaultdict(list)
    for pid, product in products.items():
        brand = product.get('Бренд')
        if product['article_id']:
            item_id, level = product['article_id'], 'article'
        elif product['model_id']:
            item_id, level = product['model_id'], 'model'
        else:
            item_id, level = pid, 'sku'
        row = {'product_id': pid, 'item_id': item_id, 'item_level': level, 'model_id': product['model_id'] or item_id,
               'is_packaging': brand in PACKAGING_BRANDS}
        for source, target in SIZE_PROPERTIES.items():
            row[target] = product.get(source)
        sku_rows.append(row)
        by_item[item_id].append(product)

    item_rows = []
    for item_id, members in by_item.items():
        article = articles.get(item_id, {})
        row = {'item_id': item_id, 'model_id': members[0]['model_id'] or item_id, 'n_skus': len(members),
               'title': article.get('title') or members[0]['name'],
               'description': article.get('description', ''), 'composition': article.get('composition', ''),
               'n_sections': len(sections.get(item_id, ())),
               'is_premium': any(m['is_premium'] for m in members), 'is_new_flag': any(m['is_new_flag'] for m in members),
               'is_super_price': any(m['is_super_price'] for m in members), 'is_shoes': any(m['is_shoes'] for m in members),
               'is_packaging': any(m.get('Бренд') in PACKAGING_BRANDS for m in members)}
        for source, target in ITEM_CATEGORICAL.items():
            value = most_common([m[source] for m in members if m.get(source)])
            if value and source in ('Вид спорта', 'Цвет для фильтра'):
                value = normalize_multi(value)
            row[target] = value
        item_rows.append(row)
    return pd.DataFrame(sku_rows), pd.DataFrame(item_rows)


def read_events(archive: ZipFile, products: dict, skus: pd.DataFrame):
    item_of = dict(zip(skus.product_id, skus.item_id))
    packaging = set(skus.loc[skus.is_packaging, 'product_id'])
    report = Counter()
    purchases, returns = [], []
    for row in rows(archive, 'events'):
        kind = row['event_type']
        product_id = row.get('product_id')
        report[f'{kind}_lines'] += 1
        if product_id not in products:
            report[f'{kind}_lines_absent_product'] += 1
            continue
        if product_id in packaging:
            report[f'{kind}_lines_packaging'] += 1
            continue
        record = {'event_id': row['event_id'], 'customer_id': row.get('customer_id'), 'product_id': product_id,
                  'item_id': item_of[product_id], 'event_time': row['event_time'], 'basket_id': row.get('purchase_id'),
                  'quantity': row.get('quantity'), 'amount': row.get('amount'), 'unit_price': row.get('unit_price'),
                  'discount_percent': row.get('discount_percent') or 0, 'channel': row.get('channel'), 'store_id': row.get('store_id'),
                  'age_band_at_event': row.get('age_band_at_event', 'unknown')}
        (purchases if kind == 'purchase' else returns).append(record)
    return pd.DataFrame(purchases), pd.DataFrame(returns), report


def read_availability(archive: ZipFile):
    stock, reserve = Counter(), Counter()
    invalid = 0
    for name, totals in (('stock_snapshot', stock), ('reservation_snapshot', reserve)):
        for row in rows(archive, name):
            quantity = row.get('quantity')
            if quantity is None or quantity < 0:
                invalid += 1
                continue
            totals[(row['product_id'], row['store_id'], row['organization_id'])] += quantity
    records = []
    for key in set(stock) | set(reserve):
        available = stock[key] - reserve[key]
        if available > 0:
            records.append({'product_id': key[0], 'store_id': key[1], 'organization_id': key[2], 'available': available})
    return pd.DataFrame(records, columns=['product_id', 'store_id', 'organization_id', 'available']), invalid


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(zip_path: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    digest_before = sha256(zip_path)
    with ZipFile(zip_path, 'r') as archive:
        manifest = next(rows(archive, 'manifest'))
        products, groups = read_catalog(archive)
        articles, sections = read_articles(archive)
        skus, items = build_tables(products, articles, sections)
        purchases, returns, report = read_events(archive, products, skus)
        customers = pd.DataFrame(rows(archive, 'customers'))
        availability, invalid_stock = read_availability(archive)
    for frame in (purchases, returns):
        frame['event_time'] = pd.to_datetime(frame['event_time'])
    purchases = purchases.sort_values(['event_time', 'event_id'], kind='stable').reset_index(drop=True)
    skus.to_parquet(output / 'skus.parquet', index=False)
    items.to_parquet(output / 'items.parquet', index=False)
    purchases.to_parquet(output / 'purchases.parquet', index=False)
    returns.to_parquet(output / 'returns.parquet', index=False)
    customers.to_parquet(output / 'customers.parquet', index=False)
    availability.to_parquet(output / 'availability.parquet', index=False)
    if sha256(zip_path) != digest_before:
        raise RuntimeError('ZIP изменился во время подготовки')
    summary = {
        'source_zip': zip_path.name, 'source_sha256': digest_before, 'key_fingerprint': manifest.get('key_fingerprint'),
        'generated_at': manifest.get('generated_at'), 'schema_version': manifest.get('schema_version'),
        'period_start': manifest.get('period_start'), 'period_end_exclusive': manifest.get('period_end_exclusive'),
        'catalog_groups': len(groups), 'skus': len(skus), 'items': len(items),
        'items_by_level': skus.groupby('item_level').item_id.nunique().to_dict(),
        'packaging_skus': int(skus.is_packaging.sum()), 'customers': len(customers),
        'events': dict(report), 'purchases_kept': len(purchases), 'returns_kept': len(returns),
        'identified_purchase_share': round(float(purchases.customer_id.notna().mean()), 4),
        'first_purchase': str(purchases.event_time.min()), 'last_purchase': str(purchases.event_time.max()),
        'available_skus': int(availability.product_id.nunique()), 'invalid_stock_rows': invalid_stock,
        'attribute_fill_items': {column: round(float(items[column].notna().mean()), 4) for column in ITEM_CATEGORICAL.values()},
        'description_30plus_share': round(float((items.description.str.len() >= 30).mean()), 4),
    }
    (output / 'prepare_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/prepared'))
    args = parser.parse_args()
    print(json.dumps(prepare(args.zip, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
