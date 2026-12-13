"""Ежедневное обновление: новые фиды из 1С → сегменты → сборка → проверка → перезагрузка приложения → замер качества.

Принцип — ничего не ломать:
- фид с подозрительным содержимым (другой ключ обезличивания, слишком мало продаж, каталог сильно уменьшился,
  выгрузка старее уже загруженной) не загружается, работает вчерашняя версия;
- сборка пишет новый data/prepared рядом и подменяет его целиком, прежний остаётся в data/prepared.previous;
- приложение перечитывает данные только после проверки (выдача во всех сценариях, см. api.reload);
  если оно новые данные не приняло, data/prepared возвращается к прежнему, новые сегменты выключаются;
- качество на вчерашних покупках записывается каждый день, падение недели относительно месяца — тревога в отчёте.

    python -m mysport_rec.daily --inbox D:\\MYSPORT\\feeds [--app http://127.0.0.1:8710] [--keep 14]

Код возврата: 0 — обновлено или обновлять нечего, 1 — обновление остановлено (работает прежняя версия),
2 — обновлено, но есть тревога по качеству. Отчёт — artifacts/daily/<дата>.json и общий artifacts/daily/history.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from .feeds import FeedError, read_manifest
from .segments import ROOT, OUTPUT, SegmentError, add_feed, build, compact, segments, set_enabled

EVENTS_MIN_SHARE = 0.3   # продаж в фиде меньше 30% обычного — что-то не выгрузилось
CATALOG_MIN_SHARE = 0.8  # каталог уменьшился больше чем на 20% — что-то не выгрузилось
REGISTRY = '.imported.json'


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('rb') as stream:
        return sum(1 for line in stream if line.strip())


def imported(root: Path) -> set:
    path = root / REGISTRY
    return set(json.loads(path.read_text(encoding='utf-8'))) if path.exists() else set()


def remember(root: Path, folder: Path):
    names = imported(root) | {folder.name}
    (root / REGISTRY).write_text(json.dumps(sorted(names), ensure_ascii=False, indent=1), encoding='utf-8')


def pending(inbox: Path, root: Path) -> list[Path]:
    done = imported(root)
    folders = [folder for folder in inbox.iterdir() if folder.is_dir() and (folder / 'manifest.json').exists() and folder.name not in done] if inbox.exists() else []
    return sorted(folders, key=lambda folder: read_manifest(folder)['generated_at'])


def check_feed(folder: Path, root: Path) -> list[str]:
    """Проблемы фида до загрузки. Пустой список — можно загружать."""
    try:
        manifest = read_manifest(folder)
    except (FeedError, ValueError) as error:
        return [str(error)]
    problems = []
    current = [segment for segment in segments(root) if segment.enabled]
    if current:
        keys = {segment.meta.get('key_fingerprint') for segment in current}
        if manifest['key_fingerprint'] not in keys:
            problems.append('другой ключ обезличивания: покупатели в фиде не совпадут с историей')
        newest = max(segment.snapshot_at for segment in current)
        if datetime.fromisoformat(str(manifest['generated_at'])[:19]) <= newest.to_pydatetime():
            problems.append(f'выгрузка {manifest["generated_at"]} не новее уже загруженной ({newest})')
    events = count_lines(folder / 'events.jsonl')
    feeds = [segment for segment in current if segment.meta.get('kind') == 'feed']
    if feeds:
        usual = sorted(segment.meta['tables'].get('purchases', {}).get('rows', 0) for segment in feeds[-14:])[len(feeds[-14:]) // 2]
        if usual and events < EVENTS_MIN_SHARE * usual:
            problems.append(f'продаж в фиде {events}, обычно около {usual}')
    catalog = count_lines(folder / 'catalog.jsonl')
    if manifest['catalog'] == 'changes':
        if not current:
            problems.append('в первой выгрузке каталог должен быть полным (catalog: full)')
    elif catalog == 0:
        problems.append('пустой каталог')
    elif current:
        usual_skus = current[-1].meta['tables'].get('skus', {}).get('rows', 0)
        if usual_skus and catalog < CATALOG_MIN_SHARE * usual_skus:
            problems.append(f'в каталоге {catalog} SKU, в прошлой выгрузке {usual_skus}')
    return problems


def call_app(app: str, path: str, timeout: float = 900) -> dict:
    request = urllib.request.Request(app.rstrip('/') + path, data=b'{}', method='POST', headers={'Content-Type': 'application/json'})
    key = os.environ.get('MYSPORT_REC_API_KEY')
    if key:
        request.add_header('X-Api-Key', key)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as error:
        detail = error.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'{error.code}: {detail}') from error


def restore_previous(output: Path) -> bool:
    """Вернуть data/prepared к прежней сборке (новая сохраняется как .rejected для разбора)."""
    previous = output.with_name(output.name + '.previous')
    if not previous.exists():
        return False
    rejected = output.with_name(output.name + '.rejected')
    if rejected.exists():
        shutil.rmtree(rejected)
    output.rename(rejected)
    previous.rename(output)
    return True


def run(inbox: Path, root: Path = ROOT, output: Path = OUTPUT, app: str | None = None, keep: int = 14, reports: Path = Path('artifacts/daily'),
        quality: bool = True, reloader=None, model: Path = Path('artifacts/final/final.joblib')) -> tuple[int, dict]:
    report = {'started_at': datetime.now().isoformat(timespec='seconds'), 'inbox': str(inbox), 'imported': [], 'skipped': [], 'warnings': [], 'status': 'nothing'}
    code, added = 0, []
    try:
        for folder in pending(inbox, root):
            problems = check_feed(folder, root)
            if problems:
                report['skipped'].append({'feed': folder.name, 'problems': problems})
                code = 1
                break  # следующие фиды зависят от этого: окна событий перекрываются по порядку
            segment = add_feed(folder, root=root)
            remember(root, folder)
            added.append(segment.name)
            report['imported'].append({'feed': folder.name, 'segment': segment.name, 'period': [str(segment.start), str(segment.end)],
                                       'purchases': segment.meta['tables'].get('purchases', {}).get('rows', 0)})
        if not added:
            report['status'] = 'stopped' if code else 'nothing'
            return code, report
        merged = compact(root, keep)
        if merged:
            report['compacted'] = merged.meta['compacted']
        checked = build(root, output, check=True)
        if checked['errors']:
            for name in added:
                set_enabled(name, False, root)
            report.update(status='stopped', errors=checked['errors'])
            return 1, report
        built = build(root, output)
        report['build'] = {key: built[key] for key in ('warnings', 'schema', 'notes')}
        report['warnings'] += built['warnings']
        if app or reloader:
            try:
                report['reload'] = reloader() if reloader else call_app(app, '/v1/admin/reload')
            except Exception as error:
                restored = restore_previous(output)
                for name in added:
                    set_enabled(name, False, root)
                report.update(status='stopped', errors=[f'приложение не приняло новые данные: {error}'], restored_previous=restored)
                return 1, report
        report['status'] = 'updated'
        if quality:
            from .monitor import daily_quality, record
            from .service import Service
            try:
                row = daily_quality(Service(output, model))
            except Exception as error:  # замер не должен мешать обновлению: данные уже приняты приложением
                report['warnings'].append(f'качество за вчера не посчитано: {error}')
                return 2, report
            report['quality'] = row
            report['quality_trend'] = record(reports / 'quality.jsonl', row)
            if report['quality_trend'].get('status') == 'упало':
                report['warnings'].append(f"качество за неделю {report['quality_trend']['week_recall']:.2%} против обычного {report['quality_trend']['usual_recall']:.2%}")
                code = 2
        return code, report
    except (SegmentError, FeedError, OSError, ValueError) as error:
        report.update(status='stopped', errors=[str(error)])
        return 1, report
    finally:
        report['finished_at'] = datetime.now().isoformat(timespec='seconds')
        reports.mkdir(parents=True, exist_ok=True)
        (reports / f"{datetime.now():%Y-%m-%d}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        with (reports / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({key: report.get(key) for key in ('started_at', 'status', 'imported', 'skipped', 'warnings', 'errors')}, ensure_ascii=False, default=str) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inbox', type=Path, required=True, help='папка, куда 1С кладёт фиды (по папке на выгрузку)')
    parser.add_argument('--app', default=os.environ.get('MYSPORT_REC_APP', 'http://127.0.0.1:8710'))
    parser.add_argument('--keep', type=int, default=14, help='сколько свежих сегментов не склеивать')
    parser.add_argument('--no-quality', action='store_true', help='не считать качество за вчера')
    args = parser.parse_args()
    code, report = run(args.inbox, app=args.app, keep=args.keep, quality=not args.no_quality)
    print(json.dumps({key: report.get(key) for key in ('status', 'imported', 'skipped', 'warnings', 'errors', 'quality_trend')}, ensure_ascii=False, indent=1, default=str))
    sys.exit(code)


if __name__ == '__main__':
    main()
