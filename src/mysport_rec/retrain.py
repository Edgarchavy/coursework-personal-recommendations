"""Ежемесячное переобучение с проверкой и откатом.

1. Проверочная модель обучается без последних 28 дней и проверяется на них. Она должна достоверно обыгрывать свежую
   популярность у покупателей с историей и не уступать проверке прошлого поколения больше чем на 15% (периоды разные,
   поэтому допуск широкий: это защита от сломанного обучения, а не тонкое сравнение).
2. Если проверка пройдена, рабочая модель обучается тем же конфигом на всей истории и сохраняется новым поколением
   artifacts/generations/<дата>/ вместе с отчётом проверки.
3. artifacts/final/final.joblib заменяется целиком, прежний сохраняется как artifacts/final/previous.joblib, приложение
   перечитывает модель (api.reload). Если приложение новую модель не приняло — прежняя возвращается на место.

    python -m mysport_rec.retrain [--app http://127.0.0.1:8710] [--dry-run]
    python -m mysport_rec.retrain --rollback        # вернуть предыдущее поколение
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch

from .baselines import Popularity
from .evaluate import build_requests, evaluate, load_dataset
from .neural import DEFAULTS, NeuralScorer, paired_bootstrap, train_model

HOLDOUT_DAYS = 28
MIN_RELATIVE = 0.85
WORKING = {'use_ids': False, 'half_life': 7.0, 'use_long_popularity': True}  # схема рабочей модели (итоговый анализ 2 ноября)


def known_before(data, day: int) -> np.ndarray:
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < day]] = True
    return known


def check(data, config: dict, device: str, holdout_days: int = HOLDOUT_DAYS, limit: int | None = 20000) -> dict:
    """Проверочная модель на последних holdout_days днях против свежей популярности; цели — новые для покупателя товары."""
    end = int(data.item_days.max()) + 1
    start = end - holdout_days
    started = time.time()
    model, info = train_model(data, start, config, device, log=lambda _: None)
    requests = [r for r in build_requests(data, start, end, limit_per_segment=limit) if r.customer >= 0]
    known = known_before(data, start)
    rows = {}
    for name, scorer in (('neural', NeuralScorer('check', model, info, device, config['history'])), ('popularity', Popularity(data, 'pop_hl7', half_life=7.0))):
        details = []
        segments = evaluate(data, requests, scorer, known, details)
        rows[name] = {'segments': segments, 'details': details}
    warm = np.array([row[0] == 'warm' for row in rows['neural']['details']])
    recall = {name: np.array([row[1] for row in value['details']]) for name, value in rows.items()}
    losses = [step['loss'] for step in info['history']]
    return {'window': [start, end], 'requests': len(requests), 'train_seconds': round(time.time() - started, 1),
            'loss_first': losses[0], 'loss_last': losses[-1], 'loss_finite': bool(np.isfinite(losses).all()),
            'neural': rows['neural']['segments'], 'popularity': rows['popularity']['segments'],
            'warm_vs_popularity': paired_bootstrap(recall['neural'][warm], recall['popularity'][warm]) if warm.any() else None}


def decide(result: dict, previous: dict | None) -> list[str]:
    """Причины не выпускать новое поколение; пустой список — можно."""
    problems = []
    if not result['loss_finite'] or result['loss_last'] >= result['loss_first']:
        problems.append('обучение не сошлось: функция потерь не уменьшилась')
    duel = result.get('warm_vs_popularity')
    if duel is None:
        problems.append('нет покупателей с историей в проверочном окне')
    elif duel['low'] <= 0:
        problems.append(f"модель не обыгрывает популярность достоверно: разница {duel['difference']:+.4f} [{duel['low']:+.4f}; {duel['high']:+.4f}]")
    warm = result['neural'].get('warm', {}).get('recall@10')
    before = (previous or {}).get('neural', {}).get('warm', {}).get('recall@10')
    if warm is not None and before and warm < MIN_RELATIVE * before:
        problems.append(f'Recall@10 {warm:.4f} ниже прошлой проверки {before:.4f} больше чем на {1 - MIN_RELATIVE:.0%}')
    return problems


def latest_check(generations: Path) -> dict | None:
    checks = sorted(generations.glob('*/check.json')) if generations.exists() else []
    return json.loads(checks[-1].read_text(encoding='utf-8')) if checks else None


def save_model(model, info, data, config, until: int, path: Path, train_seconds: float):
    """Тот же формат, что у neural --stage final; пишется во временный файл и подменяется целиком."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    joblib.dump({'state': {key: value.cpu() for key, value in model.state_dict().items()}, 'config': config, 'vectorizer': info['vectorizer'], 'svd': info['svd'],
                 'item_ids': data.items.item_id.tolist(), 'trained_until': until, 'training': info['history'], 'train_seconds': train_seconds}, temporary)
    os.replace(temporary, path)


def publish(candidate: Path, final: Path, reload=None) -> dict:
    """Новое поколение — в рабочую папку; прежнее — previous.joblib. Если приложение не приняло модель, всё возвращается."""
    previous = final.with_name('previous.joblib')
    had_final = final.exists()
    if had_final:
        shutil.copy2(final, previous.with_suffix('.tmp'))
        os.replace(previous.with_suffix('.tmp'), previous)
    shutil.copy2(candidate, final.with_suffix('.tmp'))
    os.replace(final.with_suffix('.tmp'), final)
    if reload is None:
        return {'status': 'published'}
    try:
        return {'status': 'published', 'reload': reload()}
    except Exception as error:
        if had_final:
            shutil.copy2(previous, final.with_suffix('.tmp'))
            os.replace(final.with_suffix('.tmp'), final)
        return {'status': 'rolled_back', 'error': str(error)}


def rollback(final: Path, reload=None) -> dict:
    previous = final.with_name('previous.joblib')
    if not previous.exists():
        return {'status': 'nothing', 'error': 'нет previous.joblib'}
    rejected = final.with_name(f"rejected-{datetime.now():%Y%m%d-%H%M%S}.joblib")
    os.replace(final, rejected)
    shutil.copy2(previous, final)
    return {'status': 'rolled_back', 'rejected': rejected.name, 'reload': reload() if reload else None}


def run(prepared: Path, final: Path, generations: Path, device: str, reload=None, dry_run: bool = False, limit: int | None = 20000, holdout_days: int = HOLDOUT_DAYS) -> tuple[int, dict]:
    data = load_dataset(prepared)
    base = joblib.load(final)['config'] if final.exists() else {**DEFAULTS, **WORKING}
    config = {**DEFAULTS, **base}
    result = check(data, config, device, holdout_days, limit)
    previous = latest_check(generations)
    problems = decide(result, previous)
    stamp = datetime.now().strftime('%Y-%m-%d')
    report = {'started_at': datetime.now().isoformat(timespec='seconds'), 'config': config, 'check': result, 'previous_check_window': (previous or {}).get('window'),
              'problems': problems}
    if problems or dry_run:
        report['status'] = 'rejected' if problems else 'dry_run'
        return (1 if problems else 0), report
    started = time.time()
    until = int(data.item_days.max()) + 1
    model, info = train_model(data, until, config, device, log=lambda _: None)
    folder = generations / stamp
    save_model(model, info, data, config, until, folder / 'final.joblib', round(time.time() - started, 1))
    (folder / 'check.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    report['generation'] = str(folder)
    report['publish'] = publish(folder / 'final.joblib', final, reload)
    report['status'] = report['publish']['status']
    return (0 if report['status'] == 'published' else 1), report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--final', type=Path, default=Path('artifacts/final/final.joblib'))
    parser.add_argument('--generations', type=Path, default=Path('artifacts/generations'))
    parser.add_argument('--app', default=os.environ.get('MYSPORT_REC_APP', 'http://127.0.0.1:8710'))
    parser.add_argument('--no-reload', action='store_true', help='не просить приложение перечитать модель')
    parser.add_argument('--dry-run', action='store_true', help='только проверка, без нового поколения')
    parser.add_argument('--rollback', action='store_true', help='вернуть предыдущую модель')
    args = parser.parse_args()
    from .daily import call_app
    reload = None if args.no_reload else (lambda: call_app(args.app, '/v1/admin/reload'))
    if args.rollback:
        report, code = rollback(args.final, reload), 0
    else:
        code, report = run(args.prepared, args.final, args.generations, 'cuda' if torch.cuda.is_available() else 'cpu', reload, args.dry_run)
    reports = Path('artifacts/retrain')
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{datetime.now():%Y-%m-%d-%H%M}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps({key: report.get(key) for key in ('status', 'problems', 'generation', 'publish', 'error')}, ensure_ascii=False, indent=1, default=str))
    sys.exit(code)


if __name__ == '__main__':
    main()
