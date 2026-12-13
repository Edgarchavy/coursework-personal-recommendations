"""Картинки товаров для страницы приложения: python -m mysport_rec.images <CSV из 1С> <ZIP датасета>.

CSV пишет внешняя обработка «КартинкиДляРекомендаций» в 1С: «код артикула сайта;адрес картинки».
Товары в данных названы псевдонимами, поэтому код артикула переводится в псевдоним по site_articles.jsonl
из того же ZIP, что и подготовленные данные. ZIP только читается. Результат — data/prepared/images.parquet.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd


def site_article_codes(archive: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(archive) as source, source.open('site_articles.jsonl') as stream:
        for line in stream:
            record = json.loads(line)
            code = record['fields'].get('Код')
            if code:
                rows.append((str(code).strip(), record['entity_id']))
    return pd.DataFrame(rows, columns=['site_article_code', 'item_id'])


def build(csv_path: Path, archive: Path, prepared: Path) -> dict:
    images = pd.read_csv(csv_path, sep=';', dtype=str, encoding='utf-8-sig').dropna()
    images['site_article_code'] = images.site_article_code.str.strip()
    images = images[images.image_url.str.startswith('https://')].drop_duplicates('site_article_code')
    joined = images.merge(site_article_codes(archive), on='site_article_code')
    items = pd.read_parquet(prepared / 'items.parquet', columns=['item_id'])
    joined = joined[joined.item_id.isin(items.item_id)]
    joined[['item_id', 'image_url']].to_parquet(prepared / 'images.parquet', index=False)
    return {'rows_in_csv': len(images), 'items_with_image': len(joined), 'items_total': len(items), 'share': round(len(joined) / max(len(items), 1), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    args = parser.parse_args()
    print(json.dumps(build(args.csv, args.zip, args.prepared), ensure_ascii=False))


if __name__ == '__main__':
    main()
