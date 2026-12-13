"""Ежедневные фиды из 1С: маленькая выгрузка в папку вместо многочасового ZIP обработки.

Папка фида:

    manifest.json    формат, время выгрузки, период событий [начало; конец), отпечаток ключа обезличивания
    events.jsonl     продажи и возвраты за период (обычно последние 14 дней): те же поля, что events.jsonl в ZIP
    catalog.jsonl    одна строка на SKU с уже разобранными характеристиками: весь каталог (catalog: full)
                     или только новые и изменённые за сутки (catalog: changes) — тогда остальное берётся из прошлых выгрузок
    customers.jsonl  покупатель (псевдоним), пол, возрастная группа — новые и изменённые
    stock.jsonl      доступный остаток SKU по магазинам (уже за вычетом резервов)
    prices.jsonl     необязательно: цена и маржа SKU за год — для правил по цене и марже

Фид превращается в те же таблицы, что пишет prepare.py, и становится сегментом (segments.add_feed). Дальше сборка,
обучение и сервис работают как с полной выгрузкой.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .economics import MARGIN_CLASSES
from .prepare import INVALID_VALUES, build_tables, clean_text, read_events, rows

FORMAT = 'mysport-rec-feed'
# Поле строки каталога → название характеристики, как в prepare.py.
CATALOG_FIELDS = {'brand': 'Бренд', 'tg': 'ТГ', 'tpg1': 'ТПГ1', 'tpg2': 'ТПГ2', 'gender': 'Пол', 'season': 'Сезон', 'year': 'Год', 'color': 'Цвет для фильтра',
                  'sport': 'Вид спорта', 'size_rb': 'Размер РБ', 'size_rb_text': 'Размер РБ описание', 'size_eu': 'Размер EU', 'size_uk': 'Размер UK',
                  'size_us': 'Размер US', 'size_raw': 'Размер'}


# Поля для будущего собственного поиска: в рекомендациях не участвуют, но копятся вместе с каталогом (таблица search).
SEARCH_FIELDS = ('vendor_article', 'alt_article', 'full_name', 'app_name', 'barcodes', 'site_sections', 'markers', 'url', 'image')


class FeedError(ValueError):
    pass


def read_manifest(folder: Path) -> dict:
    path = folder / 'manifest.json'
    if not path.exists():
        raise FeedError(f'В папке {folder} нет manifest.json')
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if manifest.get('format') != FORMAT:
        raise FeedError('manifest.json: format должен быть mysport-rec-feed')
    for key in ('generated_at', 'period_start', 'period_end_exclusive', 'key_fingerprint'):
        if not manifest.get(key):
            raise FeedError(f'manifest.json: нет поля {key}')
    if pd.Timestamp(manifest['period_end_exclusive']) <= pd.Timestamp(manifest['period_start']):
        raise FeedError('manifest.json: конец периода раньше начала')
    manifest.setdefault('catalog', 'full')
    if manifest['catalog'] not in ('full', 'changes'):
        raise FeedError('manifest.json: catalog — full или changes')
    return manifest


def read_catalog(folder: Path, allow_empty: bool = False, search: list | None = None) -> tuple[dict, dict]:
    """SKU и артикулы в том же виде, что prepare.read_catalog и read_articles. В search складываются поля для поиска."""
    products, articles = {}, {}
    for row in rows(folder, 'catalog'):
        product_id = row.get('product_id')
        if not product_id:
            raise FeedError('catalog.jsonl: строка без product_id')
        product = {'product_id': product_id, 'article_id': row.get('site_article_id'), 'model_id': row.get('model_group_id'), 'name': clean_text(row.get('name')),
                   'is_premium': row.get('is_premium') is True, 'is_new_flag': row.get('is_new') is True, 'is_super_price': row.get('is_super_price') is True,
                   'is_shoes': row.get('is_shoes') is True, 'deleted': row.get('deleted') is True}
        for field, name in CATALOG_FIELDS.items():
            value = clean_text(row.get(field)) if row.get(field) is not None else ''
            if value and value not in INVALID_VALUES.get(name, ()):
                product[name] = value
        products[product_id] = product
        extra = {field: row[field] for field in SEARCH_FIELDS if row.get(field) not in (None, '', [])}
        if search is not None and extra:
            search.append({'product_id': product_id, **extra})
        article = row.get('site_article_id')
        if article and article not in articles and (row.get('title') or row.get('description')):
            articles[article] = {'title': clean_text(row.get('title')), 'description': clean_text(row.get('description')), 'composition': clean_text(row.get('composition'))}
    if not products and not allow_empty:
        raise FeedError('catalog.jsonl пуст или отсутствует')
    return products, articles


def read_stock(folder: Path) -> pd.DataFrame:
    totals = Counter()
    for row in rows(folder, 'stock'):
        quantity = row.get('available')
        if quantity is not None and quantity > 0:
            totals[(row['product_id'], row.get('store_id'), row.get('organization_id'))] += quantity
    return pd.DataFrame([{'product_id': p, 'store_id': s, 'organization_id': o, 'available': q} for (p, s, o), q in totals.items()],
                        columns=['product_id', 'store_id', 'organization_id', 'available'])


def read_prices(folder: Path, skus: pd.DataFrame) -> pd.DataFrame | None:
    """Цена и маржа артикула — медиана по его SKU; класс маржи — четверть по абсолютной марже, как в economics.py."""
    frame = pd.DataFrame(rows(folder, 'prices'))
    if frame.empty:
        return None
    frame = frame.merge(skus[['product_id', 'item_id']], on='product_id')
    grouped = frame.groupby('item_id').agg(price=('price', 'median'), margin=('margin', 'median')).reset_index()
    grouped['sold_lines'] = 0
    ranks = grouped.margin.rank(pct=True, method='average')
    grouped['margin_class'] = np.minimum((ranks * MARGIN_CLASSES).fillna(0).astype(int), MARGIN_CLASSES - 1)
    grouped.loc[grouped.margin <= 0, 'margin_class'] = 0
    return grouped


def prepare_feed(folder: Path, output: Path, known: pd.DataFrame | None = None) -> dict:
    """Таблицы сегмента из папки фида. Папка только читается.

    known — SKU из уже загруженных данных (product_id, item_id, is_packaging): по ним события фида привязываются к товарам,
    которых нет в этом фиде, — это нужно, когда в фиде только изменённая часть каталога.
    """
    manifest = read_manifest(folder)
    partial = manifest['catalog'] == 'changes'
    search = []
    products, articles = read_catalog(folder, allow_empty=partial, search=search)
    skus, items = build_tables(products, articles, {})
    mapping = skus[['product_id', 'item_id', 'is_packaging']] if len(skus) else pd.DataFrame(columns=['product_id', 'item_id', 'is_packaging'])
    if known is not None and len(known):
        mapping = pd.concat([known[['product_id', 'item_id', 'is_packaging']], mapping]).drop_duplicates('product_id', keep='last')
    purchases, returns, report = read_events(folder, set(mapping.product_id), mapping)
    for frame in (purchases, returns):
        if not frame.empty:
            frame['event_time'] = pd.to_datetime(frame['event_time'])
    columns = ['event_id', 'customer_id', 'product_id', 'item_id', 'event_time', 'basket_id', 'quantity', 'amount', 'unit_price', 'discount_percent', 'channel', 'store_id', 'age_band_at_event']
    purchases = purchases.reindex(columns=columns) if purchases.empty else purchases.sort_values(['event_time', 'event_id'], kind='stable').reset_index(drop=True)
    returns = returns.reindex(columns=columns) if returns.empty else returns
    customers = pd.DataFrame(rows(folder, 'customers'), columns=None)
    if customers.empty:
        customers = pd.DataFrame(columns=['customer_id', 'age_band', 'sex'])
    output.mkdir(parents=True, exist_ok=True)
    if len(skus):  # пустой частичный каталог не пишется: иначе сборка решит, что у сегмента нет ни одного реквизита
        skus.to_parquet(output / 'skus.parquet', index=False)
        items.to_parquet(output / 'items.parquet', index=False)
    purchases.to_parquet(output / 'purchases.parquet', index=False)
    returns.to_parquet(output / 'returns.parquet', index=False)
    if len(customers):
        customers.to_parquet(output / 'customers.parquet', index=False)
    if search:
        pd.DataFrame(search).to_parquet(output / 'search.parquet', index=False)
    if (folder / 'stock.jsonl').exists():  # без файла остатки берутся из прошлой выгрузки, а не обнуляются
        read_stock(folder).to_parquet(output / 'availability.parquet', index=False)
    economics = read_prices(folder, mapping)
    if economics is not None:
        economics.to_parquet(output / 'item_economics.parquet', index=False)
    summary = {'source': str(folder), 'source_sha256': None, 'key_fingerprint': manifest['key_fingerprint'], 'generated_at': manifest['generated_at'],
               'schema_version': f"feed-{manifest.get('format_version', 1)}", 'period_start': manifest['period_start'],
               'period_end_exclusive': manifest['period_end_exclusive'], 'catalog': manifest['catalog'], 'skus': len(skus), 'items': len(items), 'customers': len(customers),
               'events': dict(report), 'purchases_kept': len(purchases), 'returns_kept': len(returns), 'with_prices': economics is not None}
    (output / 'prepare_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
