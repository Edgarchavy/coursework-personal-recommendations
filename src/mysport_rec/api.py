"""HTTP API и страница приложения. Модель загружается один раз при запуске.

Приложение рассчитано на работу на том же сервере, что и 1С: по умолчанию слушает только 127.0.0.1.
Если задан ключ MYSPORT_REC_API_KEY, каждый запрос к /v1 должен передать его в заголовке X-Api-Key.
Все изменения данных идут через журнал (state.py) и переживают перезапуск.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .profiles import PREVIOUS, Profiles, wrap
from .rules import RuleError, RuleSet, parse_ruleset, ruleset_raw
from .service import Service
from .state import Journal

ROOT = Path(os.environ.get('MYSPORT_REC_ROOT', Path(__file__).resolve().parents[2]))
PAGE = Path(__file__).with_name('demo.html')
MAX_BATCH = 5000


class RecommendationRequest(BaseModel):
    customer_id: str | None = None
    sex: str | None = Field(default=None, pattern='^(male|female)$')
    age_band: str | None = None
    page: str = 'home'
    context_item: str | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    requested_size: str | None = None
    channel: str = Field(default='demo', pattern='^(site|app|1c|demo)$')


class Purchase(BaseModel):
    customer_id: str
    product_id: str
    event_id: str | None = None


class Purchases(BaseModel):
    events: list[Purchase] = Field(max_length=MAX_BATCH)


class Stock(BaseModel):
    product_id: str
    available: float = Field(ge=0)


class StockRows(BaseModel):
    rows: list[Stock] = Field(max_length=MAX_BATCH)


class NewItem(BaseModel):
    item_id: str
    title: str
    description: str = ''
    attributes: dict = {}
    skus: list[dict]


class Rules(BaseModel):
    version: str
    enabled: bool = True
    rules: list[dict] = []
    max_brand_share: float = Field(default=0.5, gt=0, le=1)
    max_boosted_share: float = Field(default=0.3, gt=0, le=1)
    relevance_floor: float = Field(default=0.05, gt=0, le=1)
    groups: list[dict] = []
    cycles: list[dict] | None = None  # None — циклы покупки по умолчанию, [] — выключены


class DemoDate(BaseModel):
    date: dt.date | None = None  # None — вернуться к последнему дню данных


class Preview(BaseModel):
    body: Rules
    customer: RecommendationRequest | None = None


class NewProfile(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default='', max_length=2000)


def sanity_problems(service: Service) -> list[str]:
    """Быстрая проверка перед подменой: каталог не пуст, есть товары в наличии, все три сценария дают полный список."""
    problems = []
    if service.catalog.n < 100 and service.data.n_items >= 100:
        problems.append(f'в каталоге всего {service.catalog.n} товаров')
    if not service.active.any():
        problems.append('нет товаров, продававшихся за 60 дней')
    log_path, service.log_path = service.log_path, None
    try:
        customer = next((str(c) for position, c in enumerate(service.data.customer_ids) if len(service.data.history_days[position]) >= 3), None)
        for name, arguments in (('без карты', {}), ('анкета', {'sex': 'female', 'age_band': '25-34'}), ('с картой', {'customer_id': customer})):
            if name == 'с картой' and customer is None:
                continue
            size = len(service.recommend(top_k=10, **arguments)['recommendations'])
            if size < 10:
                problems.append(f'покупателю «{name}» нашлось только {size} товаров из 10')
    finally:
        service.log_path = log_path
    return problems


def parse_rules(body: Rules) -> RuleSet:
    try:
        return parse_ruleset(body.model_dump())
    except (RuleError, ValueError) as error:
        raise HTTPException(422, str(error)) from error


def create_app(service: Service | None = None, journal: Journal | None = None, api_key: str | None = None, profiles: Profiles | None = None) -> FastAPI:
    state = {'service': service, 'journal': journal or Journal(None), 'started': time.time(), 'replayed': {'applied': 0, 'skipped': 0}}
    profiles = profiles or Profiles(ROOT / 'artifacts' / 'profiles')
    api_key = os.environ.get('MYSPORT_REC_API_KEY') if api_key is None else api_key
    # Сервис держит данные в памяти; при таком потоке запросов проще и надёжнее выполнять обращения по одному.
    lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(_):
        if state['service'] is None:
            state['service'] = Service(ROOT / 'data' / 'prepared', ROOT / 'artifacts' / 'final' / 'final.joblib',
                                       ROOT / 'artifacts' / 'rules.json', ROOT / 'artifacts' / 'logs' / 'impressions.jsonl')
            state['journal'] = Journal(ROOT / 'artifacts' / 'state' / 'changes.jsonl')
            state['replayed'] = state['journal'].replay(state['service'])
        yield

    def check_key(x_api_key: str | None = Header(default=None)):
        if api_key and not (x_api_key and secrets.compare_digest(x_api_key, api_key)):
            raise HTTPException(401, 'Нужен ключ API в заголовке X-Api-Key')

    app = FastAPI(title='Персональные рекомендации MYSPORT', lifespan=lifespan)
    v1 = Depends(check_key)

    def current() -> Service:
        if state['service'] is None:
            raise HTTPException(503, 'Модель ещё не загружена')
        return state['service']

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/ready')
    def ready():
        current()
        return {'status': 'ready'}

    @app.get('/v1/status', dependencies=[v1])
    def status():
        item = current()
        lowest, highest = item.date_range()
        return {'model_version': item.model_version, 'rules_version': item.rules.version, 'rules_enabled': item.rules.enabled, 'as_of': str(item.as_of),
                'date_simulated': item.date_simulated, 'date_range': [str(lowest), str(highest)],
                'items': item.catalog.n, 'customers': len(item.customer_index), 'changes_since_load': dict(state['journal'].counts),
                'replayed_on_start': state['replayed'], 'uptime_seconds': round(time.time() - state['started']), 'api_key_required': bool(api_key),
                'trends': item.trends[:10]}

    @app.post('/v1/recommendations', dependencies=[v1])
    def recommendations(body: RecommendationRequest):
        with lock:
            return current().recommend(body.customer_id, body.sex, body.age_band, body.page, body.context_item, body.top_k, body.requested_size, channel=body.channel)

    @app.get('/v1/customers/{customer_id}/history', dependencies=[v1])
    def customer_history(customer_id: str, limit: int = 50):
        with lock:
            return current().customer_history(customer_id, min(max(limit, 1), 500))

    @app.get('/v1/items/{item_id}/similar', dependencies=[v1])
    def similar(item_id: str, customer_id: str | None = None, top_k: int = 10):
        try:
            with lock:
                return {'items': current().similar(item_id, top_k, customer_id)}
        except KeyError as error:
            raise HTTPException(404, 'Товар не найден') from error

    @app.get('/v1/items/{item_id}/complementary', dependencies=[v1])
    def complementary(item_id: str, customer_id: str | None = None, top_k: int = Query(default=6, ge=1, le=24), sex: str | None = None, age_band: str | None = None):
        try:
            with lock:
                return {'items': current().complementary(item_id, top_k, customer_id, sex, age_band)}
        except KeyError as error:
            raise HTTPException(404, 'Товар не найден') from error

    # --- данные из 1С ---

    @app.post('/v1/events/purchases', dependencies=[v1])
    def purchases(body: Purchases):
        result = {'accepted': 0, 'duplicate': 0, 'unknown_product': []}
        with lock:
            for event in body.events:
                outcome = state['journal'].purchase(current(), event.customer_id, event.product_id, event.event_id)
                if outcome == 'unknown_product':
                    result['unknown_product'].append(event.product_id)
                else:
                    result[outcome] += 1
        return result

    @app.post('/v1/stock', dependencies=[v1])
    def stock(body: StockRows):
        with lock:
            for row in body.rows:
                state['journal'].stock(current(), row.product_id, row.available)
        return {'accepted': len(body.rows)}

    @app.post('/v1/items', dependencies=[v1])
    def new_item(body: NewItem):
        try:
            with lock:
                return state['journal'].item(current(), body.model_dump())
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    # --- правила админки ---

    @app.get('/v1/rules', dependencies=[v1])
    def get_rules():
        rules = current().rules
        return {'version': rules.version, 'enabled': rules.enabled, 'max_brand_share': rules.max_brand_share, 'max_boosted_share': rules.max_boosted_share,
                'relevance_floor': rules.relevance_floor, 'groups': list(rules.groups.values()), 'cycles': [vars(cycle) for cycle in rules.cycles],
                'rules': [{**vars(rule), 'start': str(rule.start), 'end': str(rule.end) if rule.end else None, 'active': rule.active(current().as_of)} for rule in rules.rules]}

    @app.get('/v1/rules/options', dependencies=[v1])
    def rule_options():
        with lock:
            return {'as_of': str(current().as_of), **current().catalog.options()}

    @app.post('/v1/rules/preview', dependencies=[v1])
    def preview(body: Preview):
        parsed = parse_rules(body.body)
        request = body.customer or RecommendationRequest()
        arguments = (request.customer_id, request.sex, request.age_band, request.page, request.context_item, request.top_k, request.requested_size)
        with lock:
            item = current()
            before = item.rules
            was_log, item.log_path = item.log_path, None  # предпросмотр не является показом покупателю
            try:
                item.rules = RuleSet([], 'neutral', False, cycles=parsed.cycles)  # циклы не продвижение: сравниваем только правила
                neutral = item.recommend(*arguments)
                item.rules = parsed
                changed = item.recommend(*arguments)
            finally:
                item.rules, item.log_path = before, was_log
        return {'before': neutral['recommendations'], 'after': changed['recommendations']}

    @app.post('/v1/rules', dependencies=[v1])
    def set_rules(body: Rules):
        parsed = parse_rules(body)
        with lock:
            current().save_rules(body.model_dump(), parsed)
        return {'status': 'ok', 'version': body.version}

    # --- профили правил ---

    @app.get('/v1/profiles', dependencies=[v1])
    def list_profiles():
        return {'profiles': profiles.all(), 'active_version': current().rules.version}

    @app.get('/v1/profiles/{profile_id}', dependencies=[v1])
    def get_profile(profile_id: str):
        try:
            return profiles.get(profile_id)
        except KeyError as error:
            raise HTTPException(404, 'Профиль не найден') from error

    @app.post('/v1/profiles', dependencies=[v1])
    def save_profile(body: NewProfile):
        """Текущие правила админки сохраняются как новый профиль."""
        with lock:
            raw = ruleset_raw(current().rules)
        return profiles.add(body.name, body.description, raw)

    @app.post('/v1/profiles/import', dependencies=[v1])
    def import_profile(body: dict = Body(...)):
        try:
            return profiles.import_profile(body)
        except (RuleError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post('/v1/profiles/{profile_id}/apply', dependencies=[v1])
    def apply_profile(profile_id: str):
        try:
            profile = profiles.get(profile_id)
        except KeyError as error:
            raise HTTPException(404, 'Профиль не найден') from error
        raw = {**profile['rules'], 'version': f"{profile_id}@{dt.datetime.now():%Y-%m-%dT%H:%M:%S}"}
        parsed = parse_rules(Rules(**raw))
        with lock:
            if profile_id != PREVIOUS:
                profiles.remember_previous(ruleset_raw(current().rules))
            current().save_rules(raw, parsed)
        return {'status': 'ok', 'version': raw['version'], 'name': profile['name']}

    @app.get('/v1/profiles/{profile_id}/export', dependencies=[v1])
    def export_profile(profile_id: str):
        """Файл профиля для переноса в другое место. current — правила, которые действуют сейчас."""
        if profile_id == 'current':
            profile = wrap('Текущие правила', f'Выгружено {dt.datetime.now():%d.%m.%Y %H:%M}', ruleset_raw(current().rules))
        else:
            try:
                profile = {key: value for key, value in profiles.get(profile_id).items() if key != 'builtin'}
            except KeyError as error:
                raise HTTPException(404, 'Профиль не найден') from error
        filename = f"mysport-rules-{profile['id']}.json"
        return JSONResponse(profile, headers={'Content-Disposition': f'attachment; filename="{filename}"'})

    @app.delete('/v1/profiles/{profile_id}', dependencies=[v1])
    def delete_profile(profile_id: str):
        try:
            profiles.delete(profile_id)
        except KeyError as error:
            raise HTTPException(404, 'Профиль не найден') from error
        except RuleError as error:
            raise HTTPException(409, str(error)) from error
        return {'status': 'ok'}

    # --- обслуживание ---

    reloading = threading.Lock()

    @app.post('/v1/admin/reload', dependencies=[v1])
    def reload():
        """Перечитать data/prepared и модель после ночного обновления или переобучения, не останавливая приложение.

        Новый сервис собирается рядом со старым: пока он загружается, запросы обслуживает прежний. Если новый не
        загрузился или выдаёт пустые списки, остаётся прежний и возвращается 500 с причиной — сайт этого не заметит.
        """
        if not reloading.acquire(blocking=False):
            raise HTTPException(409, 'Перезагрузка уже идёт')
        try:
            old = current()
            started = time.time()
            try:
                fresh = Service(old.prepared, old.model_path, old.rules_path, old.log_path, old.device)
                problems = sanity_problems(fresh)
            except Exception as error:  # любая ошибка загрузки — оставить прежний сервис
                raise HTTPException(500, f'Новые данные не загрузились, работает прежняя версия: {error}') from error
            if problems:
                raise HTTPException(500, 'Новые данные не прошли проверку, работает прежняя версия: ' + '; '.join(problems))
            report_path = Path(old.prepared) / 'prepare_report.json'
            cutoff = json.loads(report_path.read_text(encoding='utf-8')).get('generated_at') if report_path.exists() else None
            journal = Journal(state['journal'].path)
            rotated = journal.rotate(cutoff)
            replayed = journal.replay(fresh)
            with lock:
                state['service'], state['journal'], state['replayed'] = fresh, journal, replayed
            return {'status': 'ok', 'model_version': fresh.model_version, 'items': fresh.catalog.n, 'items_unknown_to_model': fresh.unseen_items,
                    'as_of': str(fresh.as_of), 'journal': rotated, 'replayed': replayed, 'seconds': round(time.time() - started, 1)}
        finally:
            reloading.release()

    # --- только для страницы ---

    @app.post('/v1/demo/date', dependencies=[v1])
    def demo_date(body: DemoDate):
        """Как будто сегодня другая дата. Для показа на копии данных; рабочему сервису не нужно."""
        try:
            with lock:
                current().set_date(body.date)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return status()


    @app.get('/v1/demo/customers', dependencies=[v1])
    def demo_customers(min_days: int = 3, limit: int = 12):
        item = current()
        result = []
        for position, customer in enumerate(item.data.customer_ids):
            days = item.data.history_days[position]
            if len(set(days)) >= min_days:
                result.append({'customer_id': str(customer), 'lines': len(days), 'last_day_offset': int(item.today - days[-1])})
            if len(result) >= limit:
                break
        return {'customers': result}

    @app.get('/', response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding='utf-8')

    return app


app = create_app()
