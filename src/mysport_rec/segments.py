"""Сегменты данных: каждая выгрузка хранится отдельно, рабочий набор собирается из включённых сегментов.

Выгрузку можно заменить целиком, довыгрузить следующий период или временно отключить, не трогая остальные.
Две выгрузки «июнь–август» и «сентябрь–ноябрь» собираются в одну непрерывную историю июнь–ноябрь.

Сегмент (data/segments/<имя>/) — те же таблицы, что пишет prepare.py, и паспорт segment.json: период событий
[начало; конец), время снимка справочников, отпечаток ключа обезличивания и схема таблиц.

Как собирается рабочий набор (data/prepared):
- События (покупки, возвраты). Каждый сегмент отвечает за свой период. Где периоды пересекаются, остаются события
  более свежей выгрузки: так подхватываются поздно проведённые чеки и исправления. Дубли по event_id убираются.
- Справочники (товары, SKU, покупатели, цена и маржа, картинки). По ключу берётся строка самого свежего снимка,
  её пустые поля дополняются из более старых. Товар, которого уже нет в каталоге, но который есть в истории, остаётся.
- Остатки — только из самого свежего сегмента: старые остатки ничего не говорят о сегодняшнем дне.
- Схема. Колонки объединяются. Новый реквизит у старых строк пустой, пропавший реквизит сохраняет старые значения.
  Всё это попадает в отчёт сборки. Разные отпечатки ключа и пропавшие обязательные колонки останавливают сборку:
  такие данные нельзя складывать. Модель читает только известные ей признаки, поэтому новый реквизит попадёт
  в обучение, только когда его явно добавят в код и переобучат модель.

    python -m mysport_rec.segments add <ZIP> --name 2026-05_2026-11 [--replace]
    python -m mysport_rec.segments add-feed <папка фида> [--name feed-2026-11-25]
    python -m mysport_rec.segments import data/prepared --name base-2026-04
    python -m mysport_rec.segments compact --keep 14        # склеить старые сегменты в один
    python -m mysport_rec.segments list
    python -m mysport_rec.segments disable <имя> | enable <имя> | remove <имя>
    python -m mysport_rec.segments build [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path('data/segments')
OUTPUT = Path('data/prepared')
EVENT_TABLES = ('purchases', 'returns')
# search — поля для будущего собственного поиска (артикул производителя, штрихкоды, разделы сайта), в рекомендациях не участвуют.
SNAPSHOT_KEYS = {'items': 'item_id', 'skus': 'product_id', 'customers': 'customer_id', 'item_economics': 'item_id', 'images': 'item_id', 'search': 'product_id'}
LATEST_ONLY = ('availability',)
TABLES = EVENT_TABLES + tuple(SNAPSHOT_KEYS) + LATEST_ONLY
# Без этих колонок данные не сложить: по ним связываются события, товары и покупатели.
REQUIRED = {'purchases': ['event_id', 'customer_id', 'product_id', 'item_id', 'event_time', 'basket_id'],
            'returns': ['event_id', 'customer_id', 'product_id', 'event_time'],
            'items': ['item_id', 'model_id', 'title', 'is_packaging'],
            'skus': ['product_id', 'item_id', 'model_id', 'is_packaging'],
            'customers': ['customer_id'],
            'availability': ['product_id', 'available']}
FLAGS = {'items': ['is_premium', 'is_new_flag', 'is_super_price', 'is_shoes', 'is_packaging'], 'skus': ['is_packaging']}
MODEL_FEATURES = ['brand', 'tg', 'tpg1', 'tpg2', 'gender', 'season', 'year', 'color', 'sport']
NAME = re.compile(r'^[\w.\-]+$')
EARLIEST = '2000-01-01T00:00:00'


class SegmentError(ValueError):
    pass


@dataclass
class Segment:
    name: str
    path: Path
    meta: dict

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.meta['period_start'])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.meta['period_end'])

    @property
    def snapshot_at(self) -> pd.Timestamp:
        return pd.Timestamp(self.meta['snapshot_at'])

    @property
    def enabled(self) -> bool:
        return bool(self.meta.get('enabled', True))

    def has(self, table: str) -> bool:
        return (self.path / f'{table}.parquet').exists()

    def read(self, table: str) -> pd.DataFrame | None:
        return pd.read_parquet(self.path / f'{table}.parquet') if self.has(table) else None

    def save(self):
        (self.path / 'segment.json').write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding='utf-8')


def segments(root: Path = ROOT) -> list[Segment]:
    """Все сегменты от старого снимка к свежему."""
    if not root.exists():
        return []
    found = [Segment(folder.name, folder, json.loads((folder / 'segment.json').read_text(encoding='utf-8')))
             for folder in root.iterdir() if folder.is_dir() and not folder.name.startswith('.') and (folder / 'segment.json').exists()]
    return sorted(found, key=lambda segment: (segment.snapshot_at, segment.meta.get('added_at', '')))


def find(name: str, root: Path = ROOT) -> Segment:
    for segment in segments(root):
        if segment.name == name:
            return segment
    raise SegmentError(f'Нет сегмента {name}')


def describe(folder: Path) -> dict:
    """Строки и колонки каждой таблицы — паспорт схемы сегмента."""
    import pyarrow.parquet as pq
    result = {}
    for table in TABLES:
        path = folder / f'{table}.parquet'
        if path.exists():
            metadata = pq.read_metadata(path)
            schema = metadata.schema.to_arrow_schema()
            result[table] = {'rows': metadata.num_rows, 'columns': {field.name: str(field.type) for field in schema}}
    return result


def _install(incoming: Path, name: str, meta: dict, root: Path, replace: bool) -> Segment:
    target = root / name
    if target.exists():
        if not replace:
            shutil.rmtree(incoming)
            raise SegmentError(f'Сегмент {name} уже есть. Чтобы заменить его целиком, добавьте --replace')
        archive = root / '.replaced' / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        target.rename(archive)
        meta['replaced'] = str(archive)
    meta['tables'] = describe(incoming)
    segment = Segment(name, incoming, meta)
    segment.save()
    incoming.rename(target)
    return Segment(name, target, meta)


def _check_name(name: str):
    if not NAME.match(name):
        raise SegmentError('Имя сегмента — латиница, цифры, точка, дефис и подчёркивание, без пробелов')


def add_zip(zip_path: Path, name: str, root: Path = ROOT, replace: bool = False, economics: bool = True) -> Segment:
    """Готовит выгрузку из ZIP обработки сразу в сегмент. ZIP только читается."""
    from .prepare import prepare
    _check_name(name)
    incoming = root / f'.incoming-{name}'
    if incoming.exists():
        shutil.rmtree(incoming)
    summary = prepare(zip_path, incoming)
    if economics:
        from .economics import item_economics, read_register
        skus = pd.read_parquet(incoming / 'skus.parquet', columns=['product_id', 'item_id'])
        item_economics(read_register(zip_path), skus).to_parquet(incoming / 'item_economics.parquet', index=False)
    meta = {'name': name, 'source': zip_path.name, 'source_sha256': summary.get('source_sha256'), 'key_fingerprint': summary.get('key_fingerprint'),
            'schema_version': summary.get('schema_version'), 'period_start': summary.get('period_start') or EARLIEST,
            'period_end': summary.get('period_end_exclusive') or summary.get('generated_at'), 'snapshot_at': summary.get('generated_at'),
            'added_at': datetime.now().isoformat(timespec='seconds'), 'enabled': True}
    return _install(incoming, name, meta, root, replace)


def known_skus(root: Path = ROOT) -> pd.DataFrame | None:
    """Все SKU включённых сегментов (свежие поверх старых): к ним привязываются события фида с частичным каталогом."""
    frames = [segment.read('skus') for segment in segments(root) if segment.enabled and segment.has('skus')]
    frames = [frame[['product_id', 'item_id', 'is_packaging']] for frame in frames if frame is not None]
    return pd.concat(frames).drop_duplicates('product_id', keep='last') if frames else None


def add_feed(folder: Path, name: str | None = None, root: Path = ROOT, replace: bool = False) -> Segment:
    """Ежедневный фид из 1С (feeds.py) — новым сегментом. Имя по умолчанию — feed-<имя папки>."""
    from .feeds import prepare_feed
    name = name or f'feed-{folder.name}'
    _check_name(name)
    incoming = root / f'.incoming-{name}'
    if incoming.exists():
        shutil.rmtree(incoming)
    summary = prepare_feed(folder, incoming, known_skus(root))
    meta = {'name': name, 'source': str(folder), 'source_sha256': None, 'key_fingerprint': summary['key_fingerprint'], 'schema_version': summary['schema_version'],
            'period_start': summary['period_start'], 'period_end': summary['period_end_exclusive'], 'snapshot_at': summary['generated_at'],
            'added_at': datetime.now().isoformat(timespec='seconds'), 'enabled': True, 'kind': 'feed'}
    return _install(incoming, name, meta, root, replace)


def import_prepared(folder: Path, name: str, root: Path = ROOT, replace: bool = False, period_start: str | None = None, period_end: str | None = None) -> Segment:
    """Уже подготовленная папка (как data/prepared) становится сегментом. Период берётся из prepare_report.json или из аргументов."""
    _check_name(name)
    report_path = folder / 'prepare_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    snapshot = report.get('generated_at') or period_end
    start = period_start or report.get('period_start') or EARLIEST
    end = period_end or report.get('period_end_exclusive') or snapshot
    if not snapshot or not end:
        raise SegmentError('Нет prepare_report.json: укажите конец периода (--end)')
    incoming = root / f'.incoming-{name}'
    if incoming.exists():
        shutil.rmtree(incoming)
    incoming.mkdir(parents=True)
    for table in TABLES:
        if (folder / f'{table}.parquet').exists():
            shutil.copy2(folder / f'{table}.parquet', incoming / f'{table}.parquet')
    meta = {'name': name, 'source': str(folder), 'source_sha256': report.get('source_sha256'), 'key_fingerprint': report.get('key_fingerprint'),
            'schema_version': report.get('schema_version'), 'period_start': start, 'period_end': end, 'snapshot_at': snapshot,
            'added_at': datetime.now().isoformat(timespec='seconds'), 'enabled': True}
    return _install(incoming, name, meta, root, replace)


def set_enabled(name: str, enabled: bool, root: Path = ROOT) -> Segment:
    segment = find(name, root)
    segment.meta['enabled'] = enabled
    segment.save()
    return segment


def remove(name: str, root: Path = ROOT) -> Path:
    """Сегмент не удаляется насовсем, а переносится в .removed: его можно вернуть, переместив папку обратно."""
    segment = find(name, root)
    target = root / '.removed' / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    target.parent.mkdir(parents=True, exist_ok=True)
    segment.path.rename(target)
    return target


# --- сборка ---

def _schema_notes(table: str, parts: list[tuple[Segment, pd.DataFrame]], report: dict):
    """Какие колонки есть не во всех сегментах и где у колонки разный тип."""
    names = [segment.name for segment, _ in parts]
    columns = {}
    for segment, frame in parts:
        for column in frame.columns:
            columns.setdefault(column, []).append(segment.name)
    for column, present in columns.items():
        if len(present) == len(parts):
            continue
        absent = [name for name in names if name not in present]
        if names.index(present[0]) > names.index(absent[0]):
            text = f'{table}.{column}: новый реквизит, есть начиная с сегмента {present[0]}; в сегментах {", ".join(absent)} его нет — у этих строк он пустой'
        else:
            text = f'{table}.{column}: реквизита нет в сегментах {", ".join(absent)}'
            text += ' — значения взяты из более старых сегментов' if table in SNAPSHOT_KEYS else ' — у их строк он пустой'
        report['schema'].append(text)
    for column in columns:
        kinds = {str(frame[column].dtype) for _, frame in parts if column in frame and frame[column].notna().any()}
        if len(kinds) > 1:
            report['schema'].append(f'{table}.{column}: разные типы в сегментах ({", ".join(sorted(kinds))}) — приведено к общему')


def _aligned(frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Колонка с разными типами в сегментах: числа — к float, иначе к строке (пустые остаются пустыми)."""
    columns = {column for frame in frames for column in frame.columns}
    result = [frame.copy() for frame in frames]
    for column in columns:
        kinds = {frame[column].dtype for frame in result if column in frame and frame[column].notna().any()}
        if len(kinds) <= 1:
            continue
        if all(pd.api.types.is_numeric_dtype(kind) and not pd.api.types.is_bool_dtype(kind) for kind in kinds):
            for frame in result:
                if column in frame:
                    frame[column] = frame[column].astype(float)
        elif not all(pd.api.types.is_datetime64_any_dtype(kind) for kind in kinds):
            for frame in result:
                if column in frame:
                    frame[column] = frame[column].map(lambda value: None if pd.isna(value) else str(value)).astype(object)
    return result


def merge_events(chosen: list[Segment], table: str, report: dict) -> pd.DataFrame | None:
    parts = []
    with_table = [segment for segment in chosen if segment.has(table)]
    for position, segment in enumerate(with_table):
        frame = segment.read(table)
        times = pd.to_datetime(frame.event_time)
        own = (times >= segment.start) & (times < segment.end)
        keep = own.copy()
        for newer in with_table[position + 1:]:
            keep &= ~((times >= newer.start) & (times < newer.end))
        stats = report['events'].setdefault(segment.name, {})
        stats[table] = {'rows': len(frame), 'kept': int(keep.sum()), 'outside_period': int((~own).sum()), 'replaced_by_newer': int((own & ~keep).sum())}
        parts.append((segment, frame[keep].assign(_order=position)))
    if not parts:
        return None
    _schema_notes(table, parts, report)
    merged = pd.concat(_aligned([frame for _, frame in parts]), ignore_index=True, sort=False)
    before = len(merged)
    merged = merged.sort_values('_order', kind='stable').drop_duplicates('event_id', keep='last')
    if before != len(merged):
        report['notes'].append(f'{table}: убрано {before - len(merged)} повторов по event_id (оставлена более свежая выгрузка)')
    merged['event_time'] = pd.to_datetime(merged.event_time)
    return merged.drop(columns='_order').sort_values(['event_time', 'event_id'], kind='stable').reset_index(drop=True)


def merge_snapshots(chosen: list[Segment], table: str, key: str, report: dict) -> pd.DataFrame | None:
    parts = [(segment, segment.read(table)) for segment in chosen if segment.has(table)]
    if not parts:
        return None
    _schema_notes(table, parts, report)
    frames = _aligned([frame for _, frame in parts])
    order = list(dict.fromkeys(column for frame in reversed(frames) for column in frame.columns))
    merged = None
    for frame in reversed(frames):  # от свежего к старому
        frame = frame.drop_duplicates(key, keep='last').set_index(key)
        merged = frame if merged is None else merged.combine_first(frame)
    merged = merged.reset_index()[order]
    for column in FLAGS.get(table, []):
        if column in merged:
            merged[column] = merged[column].astype('boolean').fillna(False).astype(bool)
    return merged


def assemble(root: Path = ROOT, chosen: list[Segment] | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    chosen = [segment for segment in segments(root) if segment.enabled] if chosen is None else chosen
    report = {'built_at': datetime.now().isoformat(timespec='seconds'), 'segments': [], 'errors': [], 'warnings': [], 'schema': [], 'notes': [], 'events': {}, 'tables': {}}
    if not chosen:
        raise SegmentError('Нет включённых сегментов')
    for segment in chosen:
        report['segments'].append({'name': segment.name, 'period': [str(segment.start), str(segment.end)], 'snapshot_at': str(segment.snapshot_at), 'source': segment.meta.get('source')})
    fingerprints = {segment.meta.get('key_fingerprint') for segment in chosen}
    if len(fingerprints) > 1:
        report['errors'].append('Сегменты выгружены с разными ключами обезличивания: один и тот же покупатель в них назван по-разному, складывать их нельзя')
    by_start = sorted(chosen, key=lambda segment: segment.start)
    reach = by_start[0].end
    for segment in by_start[1:]:
        if segment.start > reach:
            report['warnings'].append(f'Разрыв в событиях: с {reach:%Y-%m-%d %H:%M} по {segment.start:%Y-%m-%d %H:%M} данных нет')
        elif segment.start < reach:
            report['notes'].append(f'Периоды пересекаются с {segment.start:%Y-%m-%d} по {min(reach, segment.end):%Y-%m-%d}: события берутся из более свежей выгрузки')
        reach = max(reach, segment.end)
    tables = {}
    for table in EVENT_TABLES:
        tables[table] = merge_events(chosen, table, report)
    for table, key in SNAPSHOT_KEYS.items():
        tables[table] = merge_snapshots(chosen, table, key, report)
    latest = [segment for segment in chosen if segment.has('availability')]
    tables['availability'] = latest[-1].read('availability') if latest else None
    if latest and latest[-1] is not chosen[-1]:
        report['warnings'].append(f'Остатки взяты из сегмента {latest[-1].name}: в самом свежем сегменте их нет')
    tables = {name: frame for name, frame in tables.items() if frame is not None}
    # Товар SKU берётся из самого свежего каталога: если артикул SKU поменялся, старые покупки переходят к новому артикулу.
    if 'skus' in tables:
        item_of = tables['skus'].set_index('product_id').item_id
        for table in EVENT_TABLES:
            if table in tables:
                frame = tables[table]
                mapped = frame.product_id.map(item_of)
                if 'item_id' not in frame:
                    frame['item_id'] = mapped
                    continue
                changed = int((mapped.notna() & frame.item_id.ne(mapped)).sum())
                frame['item_id'] = mapped.fillna(frame.item_id)
                if changed:
                    report['notes'].append(f'{table}: у {changed} строк артикул SKU взят из свежего каталога')
    # Модель SKU однозначно следует из артикула: если в старом сегменте колонки не было, она восстанавливается по товарам.
    if 'skus' in tables and 'items' in tables and 'model_id' in tables['items']:
        skus = tables['skus']
        restored = skus.item_id.map(tables['items'].drop_duplicates('item_id').set_index('item_id').model_id)
        skus['model_id'] = skus['model_id'].fillna(restored) if 'model_id' in skus else restored
    for table, columns in REQUIRED.items():
        if table not in tables:
            if table not in ('returns', 'availability'):
                report['errors'].append(f'Нет таблицы {table} ни в одном сегменте')
            continue
        for column in columns:
            if column not in tables[table]:
                report['errors'].append(f'{table}: нет обязательной колонки {column}')
            elif column != 'customer_id' and tables[table][column].isna().any():
                report['errors'].append(f'{table}.{column}: пустые значения в {int(tables[table][column].isna().sum())} строках')
    if 'items' in tables:
        fill = {column: round(float(tables['items'][column].notna().mean()), 4) if column in tables['items'] else 0.0 for column in MODEL_FEATURES}
        report['model_feature_fill'] = fill
        for column, share in fill.items():
            if share < 0.5:
                report['warnings'].append(f'Признак модели {column} заполнен у {share:.0%} товаров: у остальных модель видит «неизвестно»')
    report['tables'] = {name: {'rows': len(frame), 'columns': list(frame.columns)} for name, frame in tables.items()}
    return tables, report


def build(root: Path = ROOT, output: Path = OUTPUT, check: bool = False) -> dict:
    """Собирает рабочий набор. Старый набор сохраняется рядом как <папка>.previous, пока сборка не прошла — он не трогается."""
    tables, report = assemble(root)
    report['ok'] = not report['errors']
    if check or report['errors']:
        return report
    building = output.with_name(output.name + '.building')
    if building.exists():
        shutil.rmtree(building)
    building.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_parquet(building / f'{name}.parquet', index=False)
    purchases = tables['purchases']
    enabled = [segment for segment in segments(root) if segment.enabled]
    summary = {'source': 'segments', 'segments': [segment.name for segment in enabled], 'key_fingerprint': enabled[-1].meta.get('key_fingerprint'),
               'generated_at': enabled[-1].meta.get('snapshot_at'), 'period_start': str(min(segment.start for segment in enabled)),
               'period_end_exclusive': str(max(segment.end for segment in enabled)), 'purchases_kept': len(purchases),
               'returns_kept': len(tables.get('returns', [])), 'items': len(tables.get('items', [])), 'skus': len(tables.get('skus', [])),
               'customers': len(tables.get('customers', [])), 'first_purchase': str(purchases.event_time.min()), 'last_purchase': str(purchases.event_time.max())}
    (building / 'prepare_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (building / 'build_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    previous = output.with_name(output.name + '.previous')
    if output.exists():
        if previous.exists():
            shutil.rmtree(previous)
        output.rename(previous)
    building.rename(output)
    return report


def compact(root: Path = ROOT, keep: int = 14, name: str | None = None) -> Segment | None:
    """Склеивает все включённые сегменты, кроме keep самых свежих, в один — чтобы ежедневные фиды не копились сотнями.

    Склеенные сегменты переносятся в .compacted: их можно вернуть или удалить, исходные папки фидов остаются у 1С.
    """
    chosen = [segment for segment in segments(root) if segment.enabled]
    if len(chosen) <= keep + 1:
        return None
    old = chosen[:-keep] if keep else chosen
    tables, report = assemble(root, old)
    if report['errors']:
        raise SegmentError('; '.join(report['errors']))
    name = name or f"compact-{old[-1].snapshot_at:%Y-%m-%d}"
    _check_name(name)
    incoming = root / f'.incoming-{name}'
    if incoming.exists():
        shutil.rmtree(incoming)
    incoming.mkdir(parents=True)
    for table, frame in tables.items():
        frame.to_parquet(incoming / f'{table}.parquet', index=False)
    meta = {'name': name, 'source': 'compact', 'key_fingerprint': old[-1].meta.get('key_fingerprint'), 'schema_version': old[-1].meta.get('schema_version'),
            'period_start': str(min(segment.start for segment in old)), 'period_end': str(max(segment.end for segment in old)),
            'snapshot_at': str(max(segment.snapshot_at for segment in old)), 'added_at': datetime.now().isoformat(timespec='seconds'), 'enabled': True,
            'kind': 'compact', 'compacted': [segment.name for segment in old], 'report': {key: report[key] for key in ('warnings', 'schema', 'notes')}}
    segment = _install(incoming, name, meta, root, replace=True)
    archive = root / '.compacted' / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    archive.mkdir(parents=True, exist_ok=True)
    for item in old:
        if item.name != name:
            item.path.rename(archive / item.name)
    return segment


def print_report(report: dict):
    print('Сегменты:', ', '.join(f"{row['name']} ({row['period'][0][:10]} — {row['period'][1][:10]})" for row in report['segments']))
    for title, key in (('ОШИБКИ', 'errors'), ('Внимание', 'warnings'), ('Схема', 'schema'), ('Заметки', 'notes')):
        for line in report[key]:
            print(f'{title}: {line}')
    for name, row in report['tables'].items():
        print(f"  {name}: {row['rows']} строк")
    print('Готово' if report.get('ok') else 'Сборка остановлена')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT)
    commands = parser.add_subparsers(dest='command', required=True)
    add = commands.add_parser('add', help='подготовить ZIP обработки в новый сегмент')
    add.add_argument('zip', type=Path)
    add.add_argument('--name', required=True)
    add.add_argument('--replace', action='store_true', help='заменить сегмент с этим именем целиком')
    add.add_argument('--no-economics', action='store_true', help='не считать цену и маржу (быстрее)')
    feed = commands.add_parser('add-feed', help='ежедневный фид из 1С (папка) — новым сегментом')
    feed.add_argument('folder', type=Path)
    feed.add_argument('--name')
    feed.add_argument('--replace', action='store_true')
    squeezed = commands.add_parser('compact', help='склеить старые сегменты в один')
    squeezed.add_argument('--keep', type=int, default=14, help='сколько самых свежих сегментов оставить как есть')
    imported = commands.add_parser('import', help='сделать сегментом уже подготовленную папку')
    imported.add_argument('folder', type=Path)
    imported.add_argument('--name', required=True)
    imported.add_argument('--replace', action='store_true')
    imported.add_argument('--start')
    imported.add_argument('--end')
    commands.add_parser('list')
    for command in ('enable', 'disable', 'remove'):
        commands.add_parser(command).add_argument('name')
    built = commands.add_parser('build', help='собрать рабочий набор из включённых сегментов')
    built.add_argument('--output', type=Path, default=OUTPUT)
    built.add_argument('--check', action='store_true', help='только проверить и показать отчёт')
    args = parser.parse_args()
    if args.command == 'add':
        segment = add_zip(args.zip, args.name, args.root, args.replace, not args.no_economics)
        print(f'Добавлен сегмент {segment.name}: {segment.start:%Y-%m-%d} — {segment.end:%Y-%m-%d}')
    elif args.command == 'add-feed':
        segment = add_feed(args.folder, args.name, args.root, args.replace)
        print(f'Добавлен сегмент {segment.name}: {segment.start:%Y-%m-%d} — {segment.end:%Y-%m-%d}')
    elif args.command == 'compact':
        segment = compact(args.root, args.keep)
        print(f'Склеено в {segment.name}: {", ".join(segment.meta["compacted"])}' if segment else 'Склеивать нечего')
    elif args.command == 'import':
        segment = import_prepared(args.folder, args.name, args.root, args.replace, args.start, args.end)
        print(f'Добавлен сегмент {segment.name}: {segment.start:%Y-%m-%d} — {segment.end:%Y-%m-%d}')
    elif args.command == 'list':
        for segment in segments(args.root):
            rows = segment.meta.get('tables', {}).get('purchases', {}).get('rows', 0)
            print(f"{'вкл ' if segment.enabled else 'выкл'} {segment.name}: события {segment.start:%Y-%m-%d} — {segment.end:%Y-%m-%d}, "
                  f"снимок {segment.snapshot_at:%Y-%m-%d}, покупок {rows}, ключ {str(segment.meta.get('key_fingerprint'))[:12]}")
    elif args.command in ('enable', 'disable'):
        set_enabled(args.name, args.command == 'enable', args.root)
        print(f'Сегмент {args.name} {"включён" if args.command == "enable" else "выключен"}. Пересоберите набор: build')
    elif args.command == 'remove':
        print(f'Сегмент перенесён в {remove(args.name, args.root)}')
    elif args.command == 'build':
        print_report(build(args.root, args.output, args.check))


if __name__ == '__main__':
    main()
