"""Сервис выдачи: один конвейер на три сценария покупателя.

Кандидаты → обязательные фильтры (наличие, подавление) → поправка на размер → правила админки в пределах → разнообразие → журнал.
Данные 1С сервис хранит у себя: запрос к 1С в момент показа не нужен.

Схема выдачи: без данных — популярность группы без карты,
анкета — нейросеть без истории, история — нейросеть с 25% интересов, квотами, местом под другой цвет и сопутствующий товар.
"""
from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .baselines import Affinity, Cohort, PopularityState
from .evaluate import ACTIVE_DAYS, AGE_BANDS, SEXES, Request, load_dataset
from .neural import CATEGORICAL, HybridModel, calendar, cohort_popularity, encode_requests, extra_features, popularity_on
from .cycles import CycleRules
from .rules import NEUTRAL, RuleSet, cycle_settings, excluded, load_rules, multipliers, price_levels
from .signals import build_size_profile, choose_sku, co_purchases, complementary_types, detect_trends, similar_items, type_repeat_rates

SMOOTHING = 500.0
SAME_TYPE_DAYS = 30
SAME_TYPE_PENALTY = np.log(5.0)
REPEAT_ALLOWED_RATE = 0.15
MAX_PER_TYPE = 4  # на периоде настройки 4 вместо 3 дало +0,2 п.п. Recall@10 (mysport_rec.list_study, 25.11.2026)
BOOST_POWER = 1.0
BLEND_WEIGHT = 0.25  # доля интересов покупателя в смеси рангов: на итоговом тесте +0,22 п.п. Recall
AFFINITY = dict(gamma_type=0.5, gamma_brand=0.5, recency=1095.0)
# Стартовое значение, не замерено: товар без размера покупателя в наличии не скрывается, а получает вдвое меньший вес.
SIZE_PENALTY = np.log(2.0)
SIZE_CANDIDATES = 300
SLOT_COLOR_HISTORY = 20  # другой цвет ищется среди последних купленных моделей
SLOT_COMPLEMENT_DAYS = 90


class EverythingAvailable(dict):
    """Наличие при выбранной в прошлом дате: остатков на ту дату нет, поэтому любой SKU считается доступным."""

    def get(self, key, default=None):
        return 1.0

    def __getitem__(self, key):
        return 1.0


def as_text(value) -> str | None:
    """Пустой реквизит товара приходит как None или NaN; в ответе он должен быть null, а не NaN."""
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


@dataclass
class Catalog:
    n: int
    item_id: np.ndarray
    title: np.ndarray
    brand: np.ndarray
    tpg1: np.ndarray
    tpg2: np.ndarray
    gender: np.ndarray
    season: np.ndarray
    model_id: np.ndarray
    is_premium: np.ndarray
    margin_class: np.ndarray
    price: np.ndarray
    tg: np.ndarray
    sport: np.ndarray
    year: np.ndarray
    is_new: np.ndarray
    is_super_price: np.ndarray
    price_level: np.ndarray = None  # дешёвая, средняя или дорогая треть внутри типа ТПГ2

    # Реквизиты, по которым админка может задать правило, и их подписи на странице.
    RULE_FIELDS = {'brand': 'Бренд', 'tg': 'Товарная группа', 'tpg1': 'Группа ТПГ1', 'tpg2': 'Тип ТПГ2', 'gender': 'Пол', 'season': 'Сезон',
                   'sport': 'Вид спорта', 'year': 'Год коллекции'}

    def options(self) -> dict:
        """Значения реквизитов для формы правил: по убыванию числа товаров."""
        result = {}
        for name, title in self.RULE_FIELDS.items():
            values = pd.Series(self.sport).dropna().astype(str).str.split(',').explode() if name == 'sport' else pd.Series(getattr(self, name)).dropna().astype(str)
            counts = values[values.str.strip() != ''].value_counts()
            result[name] = {'title': title, 'values': [{'value': value, 'items': int(count)} for value, count in counts.items()]}
        prices = self.price[np.isfinite(self.price)]
        result['price'] = {'min': float(prices.min()) if len(prices) else 0.0, 'max': float(prices.max()) if len(prices) else 0.0}
        result['flags'] = {'premium': int(self.is_premium.astype(bool).sum()), 'new': int(self.is_new.astype(bool).sum()), 'super_price': int(self.is_super_price.astype(bool).sum())}
        levels = pd.Series(self.price_level if self.price_level is not None else []).value_counts()
        result['price_level'] = {level: int(levels.get(level, 0)) for level in ('low', 'mid', 'high')}
        return result


def build_catalog(items: pd.DataFrame, economics: pd.DataFrame) -> Catalog:
    """Каталог для выдачи и правил: реквизиты товаров, цена и класс маржи из item_economics."""
    column = lambda name, default: items[name].to_numpy(dtype=object) if name in items else np.full(len(items), default, dtype=object)
    price = economics.price.reindex(items.item_id).astype(float).to_numpy()
    tpg2 = items.tpg2.to_numpy(dtype=object)
    return Catalog(len(items), items.item_id.to_numpy(), items.title.to_numpy(), items.brand.to_numpy(dtype=object), items.tpg1.to_numpy(dtype=object), tpg2,
                   items.gender.to_numpy(dtype=object), items.season.to_numpy(dtype=object), items.model_id.to_numpy(), items.is_premium.to_numpy(),
                   economics.margin_class.reindex(items.item_id).fillna(-1).astype(int).to_numpy(), price,
                   column('tg', None), column('sport', None), column('year', None),
                   column('is_new_flag', False).astype(bool), column('is_super_price', False).astype(bool), price_levels(price, tpg2))


class Service:
    def __init__(self, prepared: Path, model_path: Path, rules_path: Path | None = None, log_path: Path | None = None, device: str = 'cpu'):
        self.device, self.log_path = device, log_path
        self.prepared, self.model_path = prepared, model_path  # для перезагрузки без остановки приложения
        self.data = data = load_dataset(prepared)
        items = data.items
        economics = pd.read_parquet(prepared / 'item_economics.parquet').set_index('item_id') if (prepared / 'item_economics.parquet').exists() else pd.DataFrame(columns=['price', 'margin_class'])
        self.catalog = build_catalog(items, economics)
        skus = pd.read_parquet(prepared / 'skus.parquet')
        skus = skus[skus.item_id.isin(data.item_index)]
        self.sku_item = dict(zip(skus.product_id, skus.item_id.map(data.item_index)))
        self.item_skus = defaultdict(list)
        for row in skus[['product_id', 'item_id', 'size_rb', 'size_eu', 'size_uk', 'size_us']].to_dict('records'):
            self.item_skus[data.item_index[row['item_id']]].append(row)
        self.size_of = dict(zip(skus.product_id, skus.size_rb))
        # По решению пользователя пока учитываются все склады; список для онлайна задаётся при внедрении.
        availability = pd.read_parquet(prepared / 'availability.parquet')
        self.available = availability.groupby('product_id').available.sum().to_dict()
        # «Сегодня» для сервиса: день после последней покупки в данных. На странице его можно сдвинуть назад (set_date).
        self.data_today = self.today = int(data.item_days.max()) + 1
        self.as_of = (pd.Timestamp('2000-01-01') + pd.Timedelta(days=self.today)).date()
        self.rules, self.rules_path = NEUTRAL, rules_path
        if rules_path and rules_path.exists():
            self.rules = load_rules(rules_path)
        self.customer_index = {customer: position for position, customer in enumerate(data.customer_ids)}
        # События после последней загрузки: {'kind': 'purchase', 'product_id', 'day'}. Вид события нужен,
        # чтобы позже добавить просмотры и клики, не меняя хранения (см. раздел о кликах в едином плане).
        self.extra_events = defaultdict(list)
        self.new_items: dict[str, int] = {}
        artifact = joblib.load(model_path)
        self.half_life = float(artifact['config']['half_life'])
        self.attach_sizes(prepared)
        # Картинки необязательны: файл собирает mysport_rec.images из выгрузки обработки «КартинкиДляРекомендаций».
        images = pd.read_parquet(prepared / 'images.parquet') if (prepared / 'images.parquet').exists() else pd.DataFrame(columns=['item_id', 'image_url'])
        self.image_of = {data.item_index[item]: url for item, url in zip(images.item_id, images.image_url) if item in data.item_index}
        self._prepare_statistics(prepared)
        self._load_model(artifact, model_path)

    def _prepare_statistics(self, prepared: Path):
        data = self.data
        self.cohort = Cohort(data, self.half_life, SMOOTHING)
        self.affinity = Affinity(data, self.cohort, **AFFINITY)
        frame = pd.DataFrame({'item': data.item_ids, 'day': data.item_days, 'customer_id': data.customers, 'basket_id': data.baskets})
        frame['tpg2'] = self.catalog.tpg2[frame.item.to_numpy()]
        frame.loc[frame.customer_id < 0, 'customer_id'] = np.nan
        self.lines = frame
        self.complements = complementary_types(frame)
        # Для блока на карточке — запасная таблица с меньшим порогом: у бутс, например, совместных чеков с гетрами меньше 200,
        # и основная таблица для них пуста. С порогом 40 сопутствующие есть у типов, на которые приходится 98,7% продаж.
        self.block_complements = {**complementary_types(frame, min_support=40), **self.complements}
        self.repeat_rates = type_repeat_rates(frame)
        self._date_statistics()
        self.type_items = defaultdict(list)
        for index, type_name in enumerate(self.catalog.tpg2):
            self.type_items[type_name].append(index)
        self.model_items = defaultdict(list)
        for index, model in enumerate(self.catalog.model_id):
            self.model_items[model].append(index)

    def _date_statistics(self):
        """Всё, что зависит от «сегодня» и считается без модели: популярность, ровесники, продаваемые товары, всплески."""
        data = self.data
        extra = self.catalog.n - data.n_items if hasattr(self, 'catalog') else 0  # товары, добавленные после загрузки
        self.popularity = np.concatenate([PopularityState(data, self.half_life).advance(self.today), np.zeros(extra)])
        self.affinity.begin_day(self.today)  # заодно считает self.cohort на сегодня
        start, end = np.searchsorted(data.item_days, [self.today - ACTIVE_DAYS, self.today])
        self.active = np.concatenate([np.zeros(data.n_items, dtype=bool), np.ones(extra, dtype=bool)])
        self.active[data.item_ids[start:end]] = True
        self.trends = detect_trends(self.lines[self.lines.day < self.today], self.today)
        # «С этим покупают»: какие товары лежали в одних чеках с этим, свежие чеки весят больше.
        self.bought_together = co_purchases(data.baskets, data.item_ids, data.item_days, self.today, pd.factorize(data.items.model_id)[0])
        self.as_of = (pd.Timestamp('2000-01-01') + pd.Timedelta(days=self.today)).date()

    def _date_features(self):
        """Признаки популярности для модели — те же строки, что она видела при обучении на начало этого дня и недели."""
        first = int(self.data.item_days.min())
        n_days, week = self.today - first + 1, (self.today - first) // 7
        by_sex, by_age = cohort_popularity(self.data, self.half_life, first, n_days)
        self.pop_log = torch.from_numpy(popularity_on(self.data, self.half_life, self.today)).to(self.device)
        self.sex_log, self.age_log = torch.from_numpy(by_sex[week]).to(self.device), torch.from_numpy(by_age[week]).to(self.device)
        self.extras = {name: torch.from_numpy(rows[week]).to(self.device) for name, rows in extra_features(self.data, self.config, first, n_days).items()}

    def date_range(self) -> tuple[date, date]:
        """Какие даты можно выбрать: нужен год истории до даты (не больше половины всех данных), позже последнего дня данных нельзя."""
        to_date = lambda day: (pd.Timestamp('2000-01-01') + pd.Timedelta(days=int(day))).date()
        first = int(self.data.item_days.min())
        return to_date(first + min(365, (self.data_today - first) // 2)), to_date(self.data_today)

    def set_date(self, value: date | None):
        """Демонстрация: как будто сегодня value. История, популярность и календарь берутся на эту дату.

        Модель обучена на всех данных, включая более поздние, поэтому это показ поведения, а не проверка качества.
        Остатков на прошлую дату нет, поэтому при сдвиге даты наличие не учитывается.
        """
        lowest, highest = self.date_range()
        if value is not None and not lowest <= value <= highest:
            raise ValueError(f'Дата должна быть от {lowest} до {highest}')
        self.today = self.data_today if value is None else (pd.Timestamp(value) - pd.Timestamp('2000-01-01')).days
        self._date_statistics()
        self._date_features()

    @property
    def date_simulated(self) -> bool:
        return self.today != self.data_today

    def _stock(self) -> dict:
        return EverythingAvailable() if self.date_simulated else self.available

    def _load_model(self, artifact: dict, path: Path):
        """Модель может быть старше данных: каждый день в каталоге появляются товары, а переобучение — раз в месяц.

        Товары, которые модель видела при обучении, получают свои векторы; новые — вектор той же сетью по характеристикам
        и тексту, как в add_item. Порядок векторов — порядок товаров в данных, на нём считаются признаки популярности.
        """
        self.config, self.vectorizer, self.svd = artifact['config'], artifact['vectorizer'], artifact['svd']
        self.model_version = f'{path.stem}-{artifact["trained_until"]}'
        state = artifact['state']
        cats = {name: state['categories'][:, index].numpy() - 1 for index, name in enumerate(CATEGORICAL)}
        self.model = HybridModel(cats, state['text'].numpy(), state['known'].numpy(), self.config, ()).to(self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        trained = list(artifact['item_ids'])
        self.model_vocabulary = self._vocabulary(trained, state['categories'].numpy())
        with torch.no_grad():
            trained_vectors = self.model.encode_items()
        current = self.data.items.item_id.tolist()
        if current == trained:
            self.vectors, self.content, self.unseen_items = trained_vectors, state['text'].numpy(), 0
        else:
            position = {item: index for index, item in enumerate(trained)}
            known = np.array([position.get(item, -1) for item in current])
            seen, unseen = np.flatnonzero(known >= 0), np.flatnonzero(known < 0)
            vectors = torch.zeros((len(current), trained_vectors.shape[1]), device=self.device)
            content = np.zeros((len(current), state['text'].shape[1]), dtype=np.float32)
            vectors[torch.from_numpy(seen).to(self.device)] = trained_vectors[torch.from_numpy(known[seen]).to(self.device)]
            content[seen] = state['text'].numpy()[known[seen]]
            if len(unseen):
                rows = self.data.items.iloc[unseen]
                new_vectors, new_text = self._encode_items(rows.to_dict('records'), (rows.title.fillna('') + ' ' + rows.description.fillna('') + ' ' + rows.composition.fillna('')).tolist())
                vectors[torch.from_numpy(unseen).to(self.device)] = new_vectors
                content[unseen] = new_text
            self.vectors, self.content, self.unseen_items = vectors, content, int(len(unseen))
        self._date_features()
        codes = self.data.categories
        self.similar_categories = {key: codes[key] for key in ('tg', 'tpg2', 'brand', 'gender')}
        self.similar_categories['gender_unisex'] = np.array([value == 'Мужской, Женский' for value in self.catalog.gender])
        self.category_maps = {name: {value: code for code, value in enumerate(pd.factorize(self.data.items[name], sort=True)[1])} for name in CATEGORICAL}

    def _vocabulary(self, trained: list, stored: np.ndarray) -> dict:
        """Значение реквизита → код в словаре модели (как при обучении, со сдвигом +1; 0 — неизвестно).

        Словарь в файле модели не хранится, поэтому он восстанавливается по товарам, которые модель видела: их коды
        лежат в модели, а значения реквизитов — в данных.
        """
        items = self.data.items.set_index('item_id')
        result = {}
        for index, name in enumerate(CATEGORICAL):
            frame = pd.DataFrame({'value': items[name].reindex(trained).to_numpy(), 'code': stored[:, index]}).dropna()
            frame = frame[frame.code > 0]
            result[name] = frame.groupby('value').code.agg(lambda codes: codes.value_counts().idxmax()).to_dict()
        return result

    def _encode_items(self, attributes: list[dict], texts: list[str]) -> tuple[torch.Tensor, np.ndarray]:
        """Векторы товаров, которых модель не видела, — по характеристикам и тексту; новое значение реквизита — «неизвестно»."""
        codes = torch.tensor([[int(self.model_vocabulary[name].get(row.get(name), 0)) for name in CATEGORICAL] for row in attributes], device=self.device)
        size = [self.model.embeddings[name].num_embeddings for name in CATEGORICAL]
        codes = torch.minimum(codes, torch.tensor(size, device=self.device) - 1)
        text = self.svd.transform(self.vectorizer.transform(texts)).astype(np.float32)
        text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-6)
        with torch.no_grad():
            parts = [self.model.embeddings[name](codes[:, index]) for index, name in enumerate(CATEGORICAL)]
            if self.config['use_text']:
                parts.append(torch.from_numpy(text).to(self.device))
            vectors = torch.nn.functional.normalize(self.model.item_mlp(torch.cat(parts, dim=1)), dim=1)
        return vectors, text

    # --- история ---

    def history(self, customer_id: str | None) -> tuple[np.ndarray, np.ndarray, list]:
        days, items, lines = [], [], []
        position = self.customer_index.get(customer_id)
        if position is not None:
            # Покупки после выбранной даты покупатель ещё не сделал.
            history = zip(self.data.history_days[position], self.data.history_items[position])
            pairs = [(day, item) for day, item in history if day < self.today]
            days, items = [day for day, _ in pairs], [item for _, item in pairs]
        for event in self.extra_events.get(customer_id, []):
            if event['kind'] != 'purchase' or event['day'] > self.today:
                continue
            days.append(event['day'])
            items.append(self.sku_item[event['product_id']])
            lines.append((event['day'], event['product_id']))
        return np.asarray(days, dtype=np.int32), np.asarray(items, dtype=np.int32), lines

    def size_profile(self, customer_id, days, items, lines):
        # В истории покупателя строки хранятся по артикулу; SKU нужен для размера, поэтому читаем его из журнала покупок.
        rows = [(day, self.catalog.tpg1[self.sku_item[product]], self.size_of.get(product)) for day, product in lines]
        rows += [row for row in self.purchased_sizes.get(customer_id, []) if row[0] < self.today]
        return build_size_profile(rows, today=self.today)

    def attach_sizes(self, prepared: Path):
        """Размеры прошлых покупок: читаем отдельно, чтобы не держать SKU всех строк в основных массивах."""
        frame = pd.read_parquet(prepared / 'purchases.parquet', columns=['customer_id', 'product_id', 'event_time']).dropna(subset=['customer_id'])
        frame = frame[frame.product_id.isin(self.sku_item)]
        days = (pd.to_datetime(frame.event_time).dt.normalize() - pd.Timestamp('2000-01-01')).dt.days.to_numpy()
        self.purchased_sizes = defaultdict(list)
        for customer, day, product in zip(frame.customer_id, days, frame.product_id):
            self.purchased_sizes[customer].append((int(day), self.catalog.tpg1[self.sku_item[product]], self.size_of.get(product)))

    # --- базовые оценки ---

    def neural_scores(self, days: np.ndarray, items: np.ndarray, sex: int, age: int) -> np.ndarray:
        request = Request(self.today, 0, sex, age, False, days, items, np.empty(0, dtype=np.int32))
        encoded = encode_requests([request], self.config['history'], require_target=False)
        batch = {key: torch.from_numpy(value).to(self.device) for key, value in encoded.items() if key != 'targets'}
        batch['calendar'] = torch.from_numpy(calendar(encoded['days'])).to(self.device)
        with torch.no_grad():
            users = self.model.encode_users(batch, self.vectors)
            # Новые товары после загрузки есть в векторах, но не в признаках популярности: для них популярность нулевая.
            extras = {name: self._padded(row).unsqueeze(0) for name, row in self.extras.items()}
            scores = self.model.scores(users, self.vectors, self._padded(self.pop_log).unsqueeze(0), self._padded(self.sex_log[sex]).unsqueeze(0),
                                       self._padded(self.age_log[age]).unsqueeze(0), extras)
        return scores.squeeze(0).cpu().numpy().astype(np.float64)

    def _padded(self, row: torch.Tensor) -> torch.Tensor:
        missing = len(self.vectors) - len(row)
        return torch.cat([row, torch.zeros(missing, device=row.device, dtype=row.dtype)]) if missing > 0 else row

    def anonymous_scores(self) -> np.ndarray:
        """Покупатель без карты и анкеты: что покупают сейчас такие же покупатели без карты (6,48% против 4,08% у общей популярности)."""
        return np.log(self.cohort.probabilities(SEXES.index('unknown'), AGE_BANDS.index('unknown')) + 1e-9)

    def blended_scores(self, neural: np.ndarray, days: np.ndarray, items: np.ndarray, sex: int, age: int) -> np.ndarray:
        """Смесь рангов нейросети и интересов покупателя (тип и бренд из истории).

        Порядок берётся из смеси, а значения — из нейросети: k-й по смеси товар получает k-ю по величине оценку нейросети.
        Так правила админки и индекс соответствия работают в той же шкале, что и без смеси.
        """
        request = Request(self.today, 0, sex, age, False, days, items, np.empty(0, dtype=np.int32))
        interests = np.asarray(self.affinity.score(request), dtype=np.float64)
        if len(interests) < len(neural):
            interests = np.concatenate([interests, np.zeros(len(neural) - len(interests))])
        ranks = np.empty(len(neural))
        ranks[np.argsort(-neural)] = np.arange(len(neural))
        other = np.empty(len(neural))
        other[np.argsort(-interests)] = np.arange(len(neural))
        mixed = (1 - BLEND_WEIGHT) / (60 + ranks) + BLEND_WEIGHT / (60 + other)
        result = np.empty(len(neural))
        result[np.argsort(-mixed)] = np.sort(neural)[::-1]
        return result

    # --- конвейер ---

    def recommend(self, customer_id: str | None = None, sex: str | None = None, age_band: str | None = None, page: str = 'home', context_item: str | None = None,
                  top_k: int = 10, requested_size: str | None = None, include_trends: bool = True, channel: str = 'demo') -> dict:
        started = time.perf_counter()
        sex_code = SEXES.index(sex) if sex in SEXES else SEXES.index('unknown')
        age_code = AGE_BANDS.index(age_band) if age_band in AGE_BANDS else AGE_BANDS.index('unknown')
        days, items, lines = self.history(customer_id)
        scenario = 'history' if len(items) else 'profile' if (sex_code != SEXES.index('unknown') or age_code != AGE_BANDS.index('unknown')) else 'anonymous'
        if scenario == 'history':
            base, source = self.blended_scores(self.neural_scores(days, items, sex_code, age_code), days, items, sex_code, age_code), 'neural'
        elif scenario == 'profile':
            base, source = self.neural_scores(days, items, sex_code, age_code), 'neural'
        else:
            base, source = self.anonymous_scores(), 'popular'
        scored = time.perf_counter()
        if len(base) < self.catalog.n:  # новые товары без продаж: у статистических сигналов для них нет данных, оценка минимальная
            base = np.concatenate([base, np.full(self.catalog.n - len(base), base.min())])
        mask = self.active.copy()
        final = base.copy()
        # Подавление: купленный товар не показываем; тип, купленный недавно, опускаем, если он обычно не докупается.
        lowered = {}
        if len(items):
            for item, day in zip(items.tolist(), days.tolist()):
                mask[item] = False
                type_name = self.catalog.tpg2[item]
                if self.today - day <= SAME_TYPE_DAYS and self.repeat_rates.get(type_name, 0) < REPEAT_ALLOWED_RATE:
                    related = self.type_items.get(type_name, [])
                    final[related] = base[related] - SAME_TYPE_PENALTY
            # Цикл покупки: такой же товар тому же человеку (тот же пол) ниже, пока не прошёл цикл. Куртку на жену или подростку не трогает.
            lowered = self.cycle_rules.items(days, items, self.today)
            final = self.cycle_rules.apply(final, days, items, self.today)
        context_index = self.data.item_index.get(context_item) if context_item else None
        if context_index is not None:
            mask[context_index] = False
        own = self.own_brands(items)
        factor, applied = multipliers(self.rules, self.catalog, self.as_of, scenario, own)
        mask &= ~excluded(self.rules, self.catalog, self.as_of, scenario, own)  # «Не показывать»: из списка, мест и всплесков
        best = final[mask].max() if mask.any() else 0.0
        # Порог: нерелевантное поднять нельзя, но опустить правило может любой товар.
        floor = best + np.log(self.rules.relevance_floor)
        lift = np.where((factor > 1) & (final < floor), 1.0, factor)
        boosted = final + BOOST_POWER * np.log(lift)
        boosted[~mask] = -np.inf

        chosen, rejected = self._select(boosted, final, lift, applied, customer_id, days, items, lines, top_k, requested_size, source)
        if scenario == 'history' and top_k >= 5:
            self._insert_slots(chosen, boosted, final, customer_id, days, items, lines, top_k, requested_size, lowered)
        if lowered:
            lowered_ids = {str(self.catalog.item_id[index]) for index in lowered}
            for card in chosen:
                if card['item_id'] in lowered_ids:
                    card['cycle'] = True
        if include_trends and scenario != 'history':
            self._insert_trends(chosen, final, mask, customer_id, days, items, lines, top_k, requested_size)
        finished = time.perf_counter()
        response = {'request_id': uuid.uuid4().hex, 'scenario': scenario, 'channel': channel, 'page': page, 'as_of': str(self.as_of), 'date_simulated': self.date_simulated, 'model_version': self.model_version, 'rules_version': self.rules.version,
                    'rules_enabled': self.rules.enabled, 'availability_source': 'dataset_snapshot', 'recommendations': chosen, 'rejected': rejected,
                    'timings_ms': {'scoring': round((scored - started) * 1000, 2), 'total': round((finished - started) * 1000, 2)}}
        self._log(response, customer_id)
        return response

    def _select(self, boosted, base, lift, applied, customer_id, days, items, lines, top_k, requested_size, source):
        profile = self.size_profile(customer_id, days, items, lines)
        order = np.argsort(-boosted)
        result, used_models, brand_count, type_count, boosted_count = [], set(), defaultdict(int), defaultdict(int), 0
        rejected = defaultdict(int)
        brand_limit = max(1, int(np.ceil(self.rules.max_brand_share * top_k)))
        boosted_limit = max(1, int(self.rules.max_boosted_share * top_k))
        best_base = float(np.nanmax(base[np.isfinite(boosted)])) if np.isfinite(boosted).any() else 0.0
        # Размер — поправка, а не фильтр: у лучших кандидатов товар без размера покупателя в наличии опускается ниже.
        # Скрывать его нельзя: угаданный набор размеров не содержит фактический примерно в трети покупок.
        skus = {}
        head = [int(index) for index in order[:SIZE_CANDIDATES] if np.isfinite(boosted[index])]
        for index in head:
            skus[index] = self._sku(index, profile, requested_size)
        adjusted = {index: boosted[index] - (SIZE_PENALTY if skus[index][1] == 'other_size' else 0.0) for index in head}
        order = sorted(head, key=lambda index: -adjusted[index]) + [int(index) for index in order[SIZE_CANDIDATES:]]
        # Добор при узком ассортименте: сначала все квоты, затем без квоты типа, затем без квоты бренда.
        # Наличие, явно выбранный размер и квота поднятых правилом товаров не ослабляются никогда.
        taken = set()
        for use_type_quota, use_brand_quota in ((True, True), (False, True), (False, False)):
            first_pass = use_type_quota
            for index in order:
                if not np.isfinite(boosted[index]) or len(result) >= top_k:
                    break
                index = int(index)
                if index in taken:
                    continue
                model = self.catalog.model_id[index]
                if model in used_models:
                    rejected['same_model'] += first_pass
                    continue
                brand, type_name = self.catalog.brand[index], self.catalog.tpg2[index]
                if use_brand_quota and brand_count[brand] >= brand_limit:
                    rejected['brand_quota'] += first_pass
                    continue
                if use_type_quota and type_count[type_name] >= MAX_PER_TYPE:
                    rejected['type_quota'] += first_pass
                    continue
                is_boosted = lift[index] > 1
                if is_boosted and boosted_count >= boosted_limit:
                    rejected['boost_quota'] += first_pass
                    continue
                sku, status = skus[index] if index in skus else self._sku(index, profile, requested_size)
                if sku is None:
                    rejected[status] += first_pass
                    continue
                taken.add(index)
                used_models.add(model)
                brand_count[brand] += 1
                type_count[type_name] += 1
                boosted_count += int(is_boosted)
                result.append(self._card(index, sku, status, source, base[index], boosted[index], lift[index], applied[index], best_base))
            if len(result) >= top_k:
                break
        return result, dict(rejected)

    def _sku(self, index, profile, requested_size=None):
        if requested_size:
            return choose_sku(self.item_skus[index], {str(requested_size).upper(): 1.0}, self._stock(), strict=True)
        return choose_sku(self.item_skus[index], profile.probable(self.catalog.tpg1[index]), self._stock())

    def _insert_slots(self, chosen, boosted, base, customer_id, days, items, lines, top_k, requested_size, lowered=None):
        """Покупателю с историей: одно место под другой цвет купленной модели и одно под сопутствующий товар.

        Другой цвет на итоговом тесте поднял Recall и втрое расширил число разных товаров в выдаче. Сопутствующий берётся
        из совместных покупок с купленным за 90 дней (смесь частоты и оценки для покупателя): на периоде настройки такое
        место угадывает почти вдвое чаще, чем товар сопутствующего типа (mysport_rec.list_study, 25.11.2026).
        """
        profile = self.size_profile(customer_id, days, items, lines)
        taken = {card['item_id'] for card in chosen}
        models = {self.catalog.model_id[self.data.item_index[card['item_id']]] for card in chosen if card['item_id'] in self.data.item_index}
        best = float(np.nanmax(base[np.isfinite(boosted)])) if np.isfinite(boosted).any() else 0.0
        extra = []

        def add(candidates, source):
            for index in sorted(candidates, key=lambda i: -boosted[i]):
                model = self.catalog.model_id[index]
                if not np.isfinite(boosted[index]) or self.catalog.item_id[index] in taken or model in models or index in (lowered or {}):
                    continue  # отдельное место не обходит цикл покупки: другой цвет той же куртки — та же куртка
                sku, status = self._sku(index, profile, requested_size)
                if sku is None:
                    continue
                extra.append(self._card(index, sku, status, source, base[index], boosted[index], 1.0, [], best))
                taken.add(self.catalog.item_id[index])
                models.add(model)
                return

        recent = items[-SLOT_COLOR_HISTORY:].tolist()
        add({other for item in recent for other in self.model_items[self.catalog.model_id[item]]}, 'other_color')
        together = defaultdict(float)
        for item in items[days >= self.today - SLOT_COMPLEMENT_DAYS].tolist():
            if item in self.bought_together:
                others, scores, counts = self.bought_together[item]
                for other, score in zip(others[counts >= 2].tolist(), scores[counts >= 2].tolist()):
                    together[other] += score
        candidates = np.array([index for index in together if np.isfinite(boosted[index])], dtype=np.int64)
        if len(candidates):
            cooc, mine = np.empty(len(candidates)), np.empty(len(candidates))
            cooc[np.argsort(-np.array([together[index] for index in candidates]))] = np.arange(len(candidates))
            mine[np.argsort(-boosted[candidates])] = np.arange(len(candidates))
            before = len(extra)
            for index in candidates[np.argsort(-(1 / (10 + cooc) + 1 / (10 + mine)))].tolist():
                add([index], 'complementary')
                if len(extra) > before:
                    break
        if extra:
            del chosen[top_k - len(extra):]
            chosen.extend(extra)

    def _card(self, index, sku, status, source, base, final, lift, rules, best):
        price = self.catalog.price[index]
        return {'item_id': str(self.catalog.item_id[index]), 'product_id': sku['product_id'], 'title': str(self.catalog.title[index]), 'brand': as_text(self.catalog.brand[index]),
                'type': as_text(self.catalog.tpg2[index]), 'season': as_text(self.catalog.season[index]), 'size': as_text(sku.get('size_rb')), 'size_status': status,
                'price': None if np.isnan(price) else round(float(price), 2), 'available': float(self.available.get(sku['product_id'], 0)), 'source': source,
                'base_score': round(float(base), 4), 'match_index': round(100 * float(np.exp(min(base - best, 0))), 1),
                'final_score': round(float(final), 4), 'rule_multiplier': round(float(lift), 3), 'rules': list(rules) if lift != 1 else [], 'image': self.image_of.get(index)}

    def _insert_trends(self, chosen, base, mask, customer_id, days, items, lines, top_k, requested_size):
        """Всплескам даём 1–2 места, а не прибавку к оценке: так их легко контролировать и отключить."""
        profile = self.size_profile(customer_id, days, items, lines)
        taken = {card['item_id'] for card in chosen}
        models = {self.catalog.model_id[self.data.item_index[card['item_id']]] for card in chosen if card['item_id'] in self.data.item_index}
        added = 0
        for trend in self.trends:
            if added >= 2:
                return
            candidates = [i for i in self.type_items.get(trend['type'], []) if mask[i]]
            for index in sorted(candidates, key=lambda i: -base[i]):
                if self.catalog.item_id[index] in taken or self.catalog.model_id[index] in models:
                    continue
                sku, status = self._sku(index, profile, requested_size)
                if sku is None:
                    continue
                card = self._card(index, sku, status, 'trend', base[index], base[index], 1.0, [], base[mask].max())
                card['trend'] = trend
                position = min(4 + added * 4, len(chosen))
                if len(chosen) >= top_k and chosen:
                    chosen.pop()
                chosen.insert(position, card)
                added += 1
                break

    def own_brands(self, items) -> set:
        """Бренды, которые покупатель уже брал: для условия правила own_brand."""
        return {str(brand) for brand in self.catalog.brand[np.asarray(items, dtype=np.int64)] if isinstance(brand, str)} if len(items) else set()

    def _hidden(self, customer_id: str | None, items) -> np.ndarray:
        """Исключённые правилами товары для блоков карточки; сценарий — по тому, есть ли у покупателя история."""
        return excluded(self.rules, self.catalog, self.as_of, 'history' if len(items) else 'anonymous' if not customer_id else 'profile', self.own_brands(items))

    def similar(self, item_id: str, top_k: int = 10, customer_id: str | None = None) -> list[dict]:
        index = self.data.item_index[item_id]
        days, items, lines = self.history(customer_id)
        profile = self.size_profile(customer_id, days, items, lines)
        hidden = self._hidden(customer_id, items)
        model = self.catalog.model_id[index]
        result, models = [], {model}
        for other in similar_items(index, self.content, self.similar_categories, limit=200):
            other = int(other)
            if not self.active[other] or hidden[other] or self.catalog.model_id[other] in models:
                continue
            sku, status = choose_sku(self.item_skus[other], profile.probable(self.catalog.tpg1[other]), self._stock())
            if sku is None:
                continue
            models.add(self.catalog.model_id[other])
            result.append(self._card(other, sku, status, 'similar', 0.0, 0.0, 1.0, [], 0.0))
            if len(result) >= top_k:
                break
        return result

    def complementary(self, item_id: str, top_k: int = 6, customer_id: str | None = None, sex: str | None = None, age_band: str | None = None) -> list[dict]:
        """Блок «С этим покупают» на карточке товара.

        Кандидаты — товары, которые лежали в одних чеках с этим (не меньше двух чеков). Порядок — смесь рангов частоты
        совместных покупок и оценки модели для покупателя: на чеках периода настройки так угадывается 12,5% чеков против
        7,3% у прежнего способа (самый популярный товар каждого сопутствующего типа). Не хватило — добор по сопутствующим
        типам по кругу, затем по популярности (не больше двух товаров одного типа). Купленное покупателем и другие цвета этой модели не предлагаются.
        """
        index = self.data.item_index[item_id]
        days, items, lines = self.history(customer_id)
        profile = self.size_profile(customer_id, days, items, lines)
        sex_code = SEXES.index(sex) if sex in SEXES else SEXES.index('unknown')
        age_code = AGE_BANDS.index(age_band) if age_band in AGE_BANDS else AGE_BANDS.index('unknown')
        personal = self.neural_scores(days, items, sex_code, age_code)
        if len(personal) < self.catalog.n:
            personal = np.concatenate([personal, np.full(self.catalog.n - len(personal), personal.min())])
        allowed = self.active & ~self._hidden(customer_id, items)
        allowed[[i for i in self.model_items[self.catalog.model_id[index]]]] = False
        if len(items):
            allowed[items] = False
        result, models = [], set()

        def add(candidate, source):
            if not allowed[candidate] or self.catalog.model_id[candidate] in models:
                return False
            sku, status = choose_sku(self.item_skus[candidate], profile.probable(self.catalog.tpg1[candidate]), self._stock())
            if sku is None:
                return False
            models.add(self.catalog.model_id[candidate])
            result.append(self._card(candidate, sku, status, source, personal[candidate], personal[candidate], 1.0, [], 0.0))
            return True

        if index in self.bought_together:
            others, together, counts = self.bought_together[index]
            keep = (counts >= 2) & allowed[others]
            others, together = others[keep], together[keep]
            if len(others):
                ranks, mine = np.empty(len(others)), np.empty(len(others))
                ranks[np.argsort(-together)] = np.arange(len(others))
                mine[np.argsort(-personal[others])] = np.arange(len(others))
                for candidate in others[np.argsort(-(1 / (10 + ranks) + 1 / (10 + mine)))].tolist():
                    if add(candidate, 'bought_together') and len(result) >= top_k:
                        return result
        # Добор по кругу: по одному товару каждого сопутствующего типа, затем по второму — чтобы блок не состоял из одних гетр.
        complements = self.block_complements.get(self.catalog.tpg2[index], [])
        queues = {name: sorted((i for i in self.type_items.get(name, []) if allowed[i]), key=lambda i: -personal[i]) for name, _ in complements}
        for _ in range(2):
            for type_name, lift in complements:
                queue = queues[type_name]
                while queue:
                    if add(queue.pop(0), 'complementary'):
                        result[-1]['lift'] = round(lift, 2)
                        break
                if len(result) >= top_k:
                    return result
        # Последний запас — популярное, не больше двух товаров одного типа.
        per_type = defaultdict(int)
        for card in result:
            per_type[card['type']] += 1
        for candidate in np.argsort(-self.popularity).tolist():
            if len(result) >= top_k:
                break
            if per_type[self.catalog.tpg2[candidate]] >= 2:
                continue
            if add(candidate, 'popular'):
                per_type[self.catalog.tpg2[candidate]] += 1
        return result

    # --- изменения без обучения ---

    def add_purchase(self, customer_id: str, product_id: str):
        if product_id not in self.sku_item:
            raise KeyError(product_id)
        self.extra_events[customer_id].append({'kind': 'purchase', 'product_id': product_id, 'day': self.today})

    def add_item(self, item_id: str, title: str, description: str, attributes: dict, skus: list[dict]) -> dict:
        """Новый товар без продаж: вектор считается той же сетью по содержанию, обучение не нужно."""
        if item_id in self.data.item_index:
            raise ValueError('Товар уже есть в каталоге')
        vector, text = self._encode_items([attributes], [f'{title} {description}'])
        self.vectors = torch.cat([self.vectors, vector])
        zero = torch.zeros(1, device=self.device)
        self.pop_log = torch.cat([self.pop_log, zero])
        self.sex_log = torch.cat([self.sex_log, torch.zeros(self.sex_log.shape[0], 1, device=self.device)], dim=1)
        self.age_log = torch.cat([self.age_log, torch.zeros(self.age_log.shape[0], 1, device=self.device)], dim=1)
        catalog = self.catalog
        index = catalog.n
        catalog.n += 1
        catalog.item_id = np.append(catalog.item_id, item_id)
        catalog.title = np.append(catalog.title, title)
        catalog.brand = np.append(catalog.brand, attributes.get('brand'))
        catalog.tpg1 = np.append(catalog.tpg1, attributes.get('tpg1'))
        catalog.tpg2 = np.append(catalog.tpg2, attributes.get('tpg2'))
        catalog.gender = np.append(catalog.gender, attributes.get('gender'))
        catalog.season = np.append(catalog.season, attributes.get('season'))
        catalog.model_id = np.append(catalog.model_id, item_id)
        catalog.is_premium = np.append(catalog.is_premium, bool(attributes.get('premium')))
        catalog.margin_class = np.append(catalog.margin_class, -1)
        catalog.price = np.append(catalog.price, float(attributes.get('price', np.nan)))
        catalog.tg = np.append(catalog.tg, attributes.get('tg'))
        catalog.sport = np.append(catalog.sport, attributes.get('sport'))
        catalog.year = np.append(catalog.year, attributes.get('year'))
        catalog.is_new = np.append(catalog.is_new, bool(attributes.get('new', True)))
        catalog.is_super_price = np.append(catalog.is_super_price, bool(attributes.get('super_price')))
        catalog.price_level = np.append(catalog.price_level, 'unknown')
        if attributes.get('image'):
            self.image_of[index] = str(attributes['image'])
        self.popularity = np.append(self.popularity, 0.0)
        self.active = np.append(self.active, True)
        self.data.item_index[item_id] = index
        self.type_items[attributes.get('tpg2')].append(index)
        self.model_items[item_id].append(index)
        for sku in skus:
            self.sku_item[sku['product_id']] = index
            self.size_of[sku['product_id']] = sku.get('size_rb')
            self.available[sku['product_id']] = float(sku.get('available', 0))
            self.item_skus[index].append({'item_id': item_id, **sku})
        self.content = np.vstack([self.content, text])
        for key, value in (('tg', attributes.get('tg')), ('tpg2', attributes.get('tpg2')), ('brand', attributes.get('brand')), ('gender', attributes.get('gender'))):
            self.similar_categories[key] = np.append(self.similar_categories[key], self.category_maps[key].get(value, -1))
        self.similar_categories['gender_unisex'] = np.append(self.similar_categories['gender_unisex'], attributes.get('gender') == 'Мужской, Женский')
        self.new_items[item_id] = index
        return {'item_id': item_id, 'index': index}

    def set_stock(self, product_id: str, available: float):
        self.available[product_id] = available

    def reload_rules(self, rules: RuleSet | None = None):
        if rules is not None:
            self.rules = rules
        elif self.rules_path and self.rules_path.exists():
            self.rules = load_rules(self.rules_path)
        else:
            self.rules = NEUTRAL

    @property
    def cycle_rules(self) -> CycleRules:
        """Циклы покупки по типам; пересчитываются, когда меняются правила или каталог."""
        key = (id(self.rules), self.catalog.n)
        if getattr(self, '_cycle_key', None) != key:
            days, strength = cycle_settings(self.rules, self.catalog)
            self._cycle_rules, self._cycle_key = CycleRules(self.catalog.tpg2, self.catalog.gender, days, strength), key
        return self._cycle_rules

    def save_rules(self, raw: dict, rules: RuleSet):
        """Правила из админки сохраняются в файл, чтобы пережить перезапуск; файл пишется целиком через временный."""
        self.rules = rules
        if not self.rules_path:
            return
        self.rules_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.rules_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding='utf-8')
        temporary.replace(self.rules_path)

    def customer_history(self, customer_id: str, limit: int = 50) -> dict:
        """История покупателя так, как её видит модель: из копии базы и полученная после загрузки."""
        days, items, _ = self.history(customer_id)
        known = customer_id in self.customer_index
        after_load = {self.sku_item[event['product_id']] for event in self.extra_events.get(customer_id, []) if event['kind'] == 'purchase'}
        rows = [{'days_ago': int(self.today - day), 'item_id': str(self.catalog.item_id[index]), 'title': str(self.catalog.title[index]), 'type': as_text(self.catalog.tpg2[index]),
                 'brand': as_text(self.catalog.brand[index]), 'image': self.image_of.get(index), 'after_load': bool(index in after_load and day == self.today)}
                for day, index in zip(days.tolist(), items.tolist())]
        return {'customer_id': customer_id, 'known': known or bool(rows), 'purchases': len(rows), 'items': rows[::-1][:limit]}

    def _log(self, response: dict, customer_id):
        if not self.log_path:
            return
        record = {'request_id': response['request_id'], 'scenario': response['scenario'], 'channel': response['channel'], 'page': response['page'], 'model_version': response['model_version'], 'rules_version': response['rules_version'],
                  'has_customer': customer_id is not None, 'timings_ms': response['timings_ms'],
                  'positions': [{'position': n + 1, 'item_id': c['item_id'], 'product_id': c['product_id'], 'source': c['source'], 'base': c['base_score'], 'final': c['final_score'], 'rules': c['rules']} for n, c in enumerate(response['recommendations'])]}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
