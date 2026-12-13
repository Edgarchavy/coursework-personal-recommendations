"""Сверка закрытого customers.json сайта с историей покупок модели.

Файл выгружает обработка 1С «ДатасетРекомендаций» (кнопка «Связи покупателей для сайта»):
{"код покупателя из b_user.XML_ID": "id_…"}. Bitrix находит по нему customer_id вошедшего покупателя
и передаёт сервису только псевдоним.

Сверка показывает, совпадают ли псевдонимы с customer_id в обученной истории. Если ключ обезличивания другой,
доля связей с историей близка к нулю — файл нельзя выкладывать на сайт.
Отчёт содержит только счётчики; коды и псевдонимы не печатаются, кроме кодов, явно переданных в --code.

    python -m mysport_rec.customer_map <customers.json> [--prepared data/prepared] [--code 000123 --code 000456]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ID_PATTERN = re.compile(r'\Aid_[A-Za-z0-9_-]{43}\Z')  # то же правило, что в recommendations.php
PREPARED = Path('data/prepared')


def read_map(path: Path) -> dict:
    # utf-8-sig: BOM в файле Bitrix не прочитает, поэтому отмечаем его отдельно, а не падаем.
    raw = path.read_bytes()
    data = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('customers.json должен быть объектом {"код": "id_…"}')
    return {'mapping': data, 'bom': raw.startswith(b'\xef\xbb\xbf')}


def history_counts(prepared: Path) -> pd.Series:
    """Число покупок по customer_id в подготовленной истории модели."""
    purchases = pd.read_parquet(prepared / 'purchases.parquet', columns=['customer_id'])
    return purchases.customer_id.dropna().value_counts()


def check(mapping: dict, history: pd.Series, known: set | None = None, bom: bool = False) -> dict:
    valid = {code: value for code, value in mapping.items() if isinstance(code, str) and code.strip() and isinstance(value, str) and ID_PATTERN.match(value)}
    with_history = sum(1 for value in valid.values() if value in history.index)
    report = {
        'entries': len(mapping),
        'invalid': len(mapping) - len(valid),
        'repeated_ids': len(valid) - len(set(valid.values())),
        'with_history': with_history,
        'with_history_share': round(with_history / len(valid), 4) if valid else 0.0,
        'history_customers': int(len(history)),
        'history_customers_linked_share': round(len({v for v in valid.values() if v in history.index}) / len(history), 4) if len(history) else 0.0,
        'bom': bom,
    }
    if known is not None:
        report['known_customers'] = sum(1 for value in valid.values() if value in known)
    problems = []
    if bom:
        problems.append('файл начинается с BOM: json_decode в Bitrix его не прочитает')
    if report['invalid']:
        problems.append(f"записей неверного формата: {report['invalid']}")
    if report['repeated_ids']:
        problems.append(f"один псевдоним у нескольких кодов: {report['repeated_ids']}")
    if valid and not with_history:
        problems.append('ни один псевдоним не найден в истории: скорее всего, другой ключ обезличивания')
    report['problems'] = problems
    return report


def probe(mapping: dict, history: pd.Series, codes: list[str]) -> list[dict]:
    """Тестовые аккаунты: какой сценарий ожидать на сайте после входа."""
    result = []
    for code in codes:
        value = mapping.get(code.strip())
        linked = isinstance(value, str) and bool(ID_PATTERN.match(value))
        purchases = int(history.get(value, 0)) if linked else 0
        # Сервис отвечает history при покупках в истории; без связи сайт не передаёт customer_id — anonymous.
        expected = 'history' if purchases else 'profile или anonymous' if linked else 'anonymous'
        result.append({'code': code, 'linked': linked, 'purchases': purchases, 'expected_scenario': expected})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Сверка customers.json сайта с историей покупок модели')
    parser.add_argument('map', type=Path, help='customers.json из обработки 1С')
    parser.add_argument('--prepared', type=Path, default=PREPARED, help='папка подготовленных данных модели')
    parser.add_argument('--code', action='append', default=[], help='код тестового покупателя (XML_ID); можно несколько')
    args = parser.parse_args(argv)

    loaded = read_map(args.map)
    history = history_counts(args.prepared)
    customers = args.prepared / 'customers.parquet'
    known = set(pd.read_parquet(customers, columns=['customer_id']).customer_id.dropna()) if customers.exists() else None
    report = check(loaded['mapping'], history, known, loaded['bom'])
    fingerprint = None
    manifest = args.prepared / 'prepare_report.json'
    if manifest.exists():
        fingerprint = json.loads(manifest.read_text(encoding='utf-8')).get('key_fingerprint')

    print(f"Записей: {report['entries']}, неверного формата: {report['invalid']}")
    if 'known_customers' in report:
        print(f"Есть в справочнике покупателей модели: {report['known_customers']}")
    print(f"С историей покупок: {report['with_history']} ({report['with_history_share']:.1%} связей); "
          f"покрыто покупателей истории: {report['history_customers_linked_share']:.1%} из {report['history_customers']}")
    if fingerprint:
        print(f'key_fingerprint модели (вводится в форме 1С): {fingerprint}')
    for row in probe(loaded['mapping'], history, args.code):
        print(f"Код {row['code']}: {'связан' if row['linked'] else 'нет в файле'}, покупок в истории {row['purchases']}, ожидаемый сценарий: {row['expected_scenario']}")
    for problem in report['problems']:
        print('Проблема:', problem)
    return 1 if report['problems'] else 0


if __name__ == '__main__':
    sys.exit(main())
