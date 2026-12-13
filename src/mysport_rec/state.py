"""Журнал изменений после загрузки копии: покупки, остатки и новые товары, пришедшие через API.

Сервис держит данные в памяти, поэтому каждое изменение сначала дописывается в файл, а при запуске файл
проигрывается заново. Так перезапуск ничего не теряет. При следующей загрузке выгрузки журнал начинается заново.
Покупка с уже известным event_id не применяется второй раз: 1С может безопасно повторить отправку после сбоя.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path


class Journal:
    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.event_ids: set[str] = set()
        self.counts = {'purchase': 0, 'stock': 0, 'item': 0}

    def replay(self, service) -> dict:
        """Применяет сохранённые изменения к только что загруженному сервису. Битые строки пропускаются и считаются."""
        skipped = 0
        if not self.path or not self.path.exists():
            return {'applied': 0, 'skipped': 0}
        for line in self.path.read_text(encoding='utf-8').splitlines():
            try:
                self._apply(service, json.loads(line))
            except (KeyError, ValueError, TypeError):
                skipped += 1
        return {'applied': sum(self.counts.values()), 'skipped': skipped}

    def rotate(self, cutoff: str | None) -> dict:
        """После загрузки свежей выгрузки: изменения, полученные до её среза (cutoff), в ней уже есть.

        Они переносятся в архивный файл рядом, в журнале остаются только более поздние — их сервис проиграет заново.
        """
        if not self.path or not self.path.exists() or not cutoff:
            return {'kept': 0, 'archived': 0}
        lines = self.path.read_text(encoding='utf-8').splitlines()
        cutoff = str(cutoff)[:19]
        kept = [line for line in lines if _received(line) >= cutoff]
        if len(kept) == len(lines):
            return {'kept': len(kept), 'archived': 0}
        archive = self.path.with_name(f"{self.path.stem}-{datetime.now():%Y%m%d-%H%M%S}{self.path.suffix}")
        self.path.replace(archive)
        self.path.write_text(''.join(line + '\n' for line in kept), encoding='utf-8')
        return {'kept': len(kept), 'archived': len(lines) - len(kept), 'archive': archive.name}

    def purchase(self, service, customer_id: str, product_id: str, event_id: str | None = None) -> str:
        if event_id and event_id in self.event_ids:
            return 'duplicate'
        if product_id not in service.sku_item:
            return 'unknown_product'
        self._write(service, {'kind': 'purchase', 'customer_id': customer_id, 'product_id': product_id, 'event_id': event_id})
        return 'accepted'

    def stock(self, service, product_id: str, available: float):
        self._write(service, {'kind': 'stock', 'product_id': product_id, 'available': float(available)})

    def item(self, service, body: dict) -> dict:
        if body['item_id'] in service.data.item_index:
            raise ValueError('Товар уже есть в каталоге')
        return self._write(service, {'kind': 'item', **body})

    def _write(self, service, record: dict):
        record = {**record, 'received_at': datetime.now().isoformat(timespec='seconds')}
        with self.lock:
            result = self._apply(service, record)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        return result

    def _apply(self, service, record: dict):
        kind = record['kind']
        if kind == 'purchase':
            service.add_purchase(record['customer_id'], record['product_id'])
            if record.get('event_id'):
                self.event_ids.add(record['event_id'])
            result = None
        elif kind == 'stock':
            result = service.set_stock(record['product_id'], record['available'])
        elif kind == 'item':
            result = service.add_item(record['item_id'], record['title'], record.get('description', ''), record.get('attributes', {}), record['skus'])
        else:
            raise ValueError(kind)
        self.counts[kind] += 1
        return result


def _received(line: str) -> str:
    try:
        return str(json.loads(line).get('received_at', ''))[:19]
    except ValueError:
        return ''
