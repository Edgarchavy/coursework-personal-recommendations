"""Ежедневный замер качества на настоящих покупках: угадала ли выдача то, что люди купили вчера.

Покупатели с картой, купившие в последний день данных, получают рекомендации так, как будто сейчас утро того дня
(история и популярность — только до него). Цель — товары, которых человек раньше не брал. Без карты — один общий
список против каждого чека. Одна оценка за день шумная (около ±0,7 п.п.), поэтому сигнал «качество упало» считается по
скользящей неделе против четырёх предыдущих.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

DROP = 0.7  # неделя хуже месяца больше чем на 30% — тревога
MIN_DAYS = 14


def day_to_date(day: int) -> date:
    return (pd.Timestamp('2000-01-01') + pd.Timedelta(days=int(day))).date()


def daily_quality(service, day: int | None = None, limit: int = 500, seed: int = 0) -> dict:
    """Recall@10 и доля визитов хотя бы с одним угаданным товаром за день day (по умолчанию — последний день данных)."""
    data = service.data
    day = int(data.item_days.max()) if day is None else int(day)
    log_path, simulated = service.log_path, service.today
    service.log_path = None  # замер — не показ покупателю
    try:
        service.set_date(day_to_date(day))
        on_day = np.flatnonzero(data.item_days == day)
        known = data.customers[on_day]
        customers = np.unique(known[known >= 0])
        rng = np.random.default_rng(seed)
        customers = rng.permutation(customers)[:limit]
        recall, hits = [], []
        for customer in customers.tolist():
            bought = set(data.item_ids[on_day[known == customer]].tolist())
            before = {item for d, item in zip(data.history_days[customer], data.history_items[customer]) if d < day}
            target = bought - before
            if not before or not target:
                continue
            cards = service.recommend(customer_id=str(data.customer_ids[customer]), top_k=10)['recommendations']
            shown = {data.item_index.get(card['item_id']) for card in cards}
            found = len(target & shown)
            recall.append(found / len(target))
            hits.append(found > 0)
        popular = {data.item_index.get(card['item_id']) for card in service.recommend(top_k=10)['recommendations']}
        anonymous = on_day[data.customers[on_day] < 0]
        baskets = pd.Series(data.item_ids[anonymous]).groupby(data.baskets[anonymous]).apply(set)
        anonymous_hits = [bool(items & popular) for items in baskets]
    finally:
        service.log_path = log_path
        service.set_date(None if simulated == service.data_today else day_to_date(simulated))
    return {'day': str(day_to_date(day)), 'customers': len(recall), 'recall@10': round(float(np.mean(recall)), 4) if recall else None,
            'hit@10': round(float(np.mean(hits)), 4) if hits else None, 'anonymous_baskets': len(anonymous_hits),
            'anonymous_hit@10': round(float(np.mean(anonymous_hits)), 4) if anonymous_hits else None, 'model_version': service.model_version}


def record(path: Path, row: dict) -> dict:
    """Дописывает замер дня (повтор того же дня заменяет прежний) и сравнивает неделю с четырьмя предыдущими."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []
    rows = [old for old in rows if old['day'] != row['day']] + [row]
    rows.sort(key=lambda item: item['day'])
    path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in rows), encoding='utf-8')
    return trend(rows)


def trend(rows: list[dict]) -> dict:
    values = [(row['day'], row['recall@10'], row['customers']) for row in rows if row.get('recall@10') is not None]
    if len(values) < MIN_DAYS:
        return {'status': 'мало данных', 'days': len(values)}
    weighted = lambda part: sum(value * count for _, value, count in part) / max(sum(count for *_, count in part), 1)
    week, month = values[-7:], values[-35:-7]
    current, usual = weighted(week), weighted(month) if month else weighted(values[:-7])
    status = 'упало' if usual > 0 and current < DROP * usual else 'норма'
    return {'status': status, 'week_recall': round(current, 4), 'usual_recall': round(usual, 4), 'days': len(values)}
