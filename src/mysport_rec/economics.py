"""Цена и маржа товара за последний год: основа правил админки. ZIP только читается."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

WINDOW_DAYS = 365
MARGIN_CLASSES = 4


def read_register(zip_path: Path) -> pd.DataFrame:
    """Продажи регистра: выручка без НДС и себестоимость. Строки возврата (количество <= 0) не берём."""
    rows = []
    with ZipFile(zip_path, 'r') as archive, archive.open('sales_register.jsonl') as raw, io.TextIOWrapper(raw, encoding='utf-8-sig') as text:
        for line in text:
            row = json.loads(line)
            quantity = row.get('quantity') or 0
            if quantity <= 0:
                continue
            rows.append((row.get('product_id'), str(row.get('event_time'))[:10], quantity, row.get('amount') or 0, row.get('vat_amount') or 0, row.get('cost_amount') or 0))
    frame = pd.DataFrame(rows, columns=['product_id', 'day', 'quantity', 'amount', 'vat', 'cost'])
    frame['day'] = pd.to_datetime(frame['day'])
    return frame


def item_economics(register: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    recent = register[register.day > register.day.max() - pd.Timedelta(days=WINDOW_DAYS)]
    recent = recent[(recent.amount > 0) & (recent.cost > 0)].merge(skus[['product_id', 'item_id']], on='product_id')
    recent = recent.assign(price=recent.amount / recent.quantity,
                           margin=(recent.amount - recent.vat - recent.cost) / recent.quantity)
    grouped = recent.groupby('item_id').agg(price=('price', 'median'), margin=('margin', 'median'), sold_lines=('price', 'size')).reset_index()
    # Абсолютная маржа важнее процента: дорогой товар с меньшим процентом может приносить больше денег.
    ranks = grouped.margin.rank(pct=True, method='average')
    grouped['margin_class'] = np.minimum((ranks * MARGIN_CLASSES).astype(int), MARGIN_CLASSES - 1)
    grouped.loc[grouped.margin <= 0, 'margin_class'] = 0
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    args = parser.parse_args()
    skus = pd.read_parquet(args.prepared / 'skus.parquet', columns=['product_id', 'item_id'])
    economics = item_economics(read_register(args.zip), skus)
    economics.to_parquet(args.prepared / 'item_economics.parquet', index=False)
    summary = {'items': len(economics), 'median_price': float(economics.price.median()), 'median_margin': float(economics.margin.median()),
               'negative_margin_items': int((economics.margin <= 0).sum()), 'by_class': economics.margin_class.value_counts().sort_index().to_dict()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
