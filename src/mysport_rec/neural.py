"""Гибридная нейросеть: товар по содержанию, покупатель по истории, профилю и календарю.

Оценка = скалярное произведение векторов + обучаемый вес × лог свежей популярности товара на дату запроса.
Популярность считается только по прошлому, поэтому сеть учит личное отклонение от текущего спроса.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F

from .baselines import TEST, VALIDATION, Affinity, Cohort, Popularity, run, show
from .evaluate import ACTIVE_DAYS, AGE_BANDS, SEXES, Dataset, Request, build_requests, evaluate, load_dataset, to_day

CATEGORICAL = ('brand', 'tg', 'tpg1', 'tpg2', 'gender', 'season', 'sport', 'year', 'color')
DEFAULTS = dict(dim=128, hidden=256, text_dim=128, history=30, batch=2048, epochs=12, lr=2e-3, weight_decay=1e-5, temperature=0.07,
                id_dropout=0.5, history_dropout=0.15, profile_dropout=0.3, half_life=14.0, use_ids=True, use_text=True, use_history=True,
                use_profile=True, use_calendar=True, use_popularity=True, use_cohort_popularity=True, use_season_prior=False, use_last_year=False, use_long_popularity=False, seed=42)


def item_text(items: pd.DataFrame) -> list[str]:
    return (items.title.fillna('') + ' ' + items.description.fillna('') + ' ' + items.composition.fillna('')).tolist()


def text_features(items: pd.DataFrame, known: np.ndarray, dim: int, seed: int) -> tuple[np.ndarray, TfidfVectorizer, TruncatedSVD]:
    """Словарь и сжатие обучаются только на товарах с продажами до границы обучения."""
    texts = item_text(items)
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform([texts[i] for i in np.flatnonzero(known)])
    svd = TruncatedSVD(n_components=dim, random_state=seed).fit(matrix)
    result = svd.transform(vectorizer.transform(texts)).astype(np.float32)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-6), vectorizer, svd


def popularity_matrix(data: Dataset, half_life: float) -> tuple[np.ndarray, int]:
    """log(1 + популярность) на начало каждого дня: покупки этого дня и позже в строку не входят."""
    first = int(data.item_days.min())
    n_days = int(data.item_days.max()) - first + 2
    decay = 0.5 ** (1 / half_life)
    result = np.zeros((n_days, data.n_items), dtype=np.float32)
    counts = np.zeros(data.n_items, dtype=np.float64)
    start = 0
    for offset in range(n_days):
        result[offset] = np.log1p(counts)
        counts *= decay
        end = np.searchsorted(data.item_days, first + offset + 1)
        counts += np.bincount(data.item_ids[start:end], minlength=data.n_items)
        start = end
    return result, first


def popularity_on(data: Dataset, half_life: float, day: int) -> np.ndarray:
    """Одна строка popularity_matrix для дня day: покупка вчера с весом 1, раньше — с затуханием."""
    end = np.searchsorted(data.item_days, day)
    weights = 0.5 ** ((day - 1 - data.item_days[:end]) / half_life)
    return np.log1p(np.bincount(data.item_ids[:end], weights=weights, minlength=data.n_items)).astype(np.float32)


def cohort_popularity(data: Dataset, half_life: float, first: int, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Свежая популярность по полу и по возрасту на начало каждой недели. Неизвестная группа получает общую популярность."""
    n_weeks = n_days // 7 + 1
    decay = 0.5 ** (7 / half_life)
    by_sex = np.zeros((n_weeks, len(SEXES), data.n_items), dtype=np.float32)
    by_age = np.zeros((n_weeks, len(AGE_BANDS), data.n_items), dtype=np.float32)
    sex_counts = np.zeros((len(SEXES), data.n_items))
    age_counts = np.zeros((len(AGE_BANDS), data.n_items))
    unknown_sex, unknown_age = SEXES.index('unknown'), AGE_BANDS.index('unknown')
    start = 0
    for week in range(n_weeks):
        total = sex_counts.sum(axis=0)
        by_sex[week] = np.log1p(sex_counts)
        by_age[week] = np.log1p(age_counts)
        by_sex[week, unknown_sex] = by_age[week, unknown_age] = np.log1p(total)
        sex_counts *= decay
        age_counts *= decay
        end = np.searchsorted(data.item_days, first + (week + 1) * 7)
        items = data.item_ids[start:end]
        sex_counts += np.bincount(data.sex[start:end] * data.n_items + items, minlength=sex_counts.size).reshape(sex_counts.shape)
        age_counts += np.bincount(data.age[start:end] * data.n_items + items, minlength=age_counts.size).reshape(age_counts.shape)
        start = end
    return by_sex, by_age


def extra_features(data: Dataset, config: dict, first: int, n_days: int) -> dict:
    """Дополнительные признаки сезона на начало каждой недели; каждая строка видит только прошлое."""
    n_weeks = n_days // 7 + 1
    result = {}
    if config.get('use_season_prior'):
        codes = data.categories['tpg2'] + 1
        n_types = codes.max() + 1
        week_of_year = ((data.item_days + 5) // 7) % 52
        table = np.zeros((n_types, 52))
        rows = np.zeros((n_weeks, n_types), dtype=np.float32)
        start = 0
        for week in range(n_weeks):
            day = first + week * 7
            smooth = table + np.roll(table, 1, axis=1) + np.roll(table, -1, axis=1) + 1.0
            share = smooth / smooth.sum(axis=0, keepdims=True)
            rows[week] = np.log(np.clip(share[:, ((day + 5) // 7) % 52] / share.mean(axis=1), 0.1, 10.0))
            end = np.searchsorted(data.item_days, day + 7)
            np.add.at(table, (codes[data.item_ids[start:end]], week_of_year[start:end]), 1.0)
            start = end
        result['season_prior'] = rows[:, codes]
    if config.get('use_last_year'):
        rows = np.zeros((n_weeks, data.n_items), dtype=np.float32)
        for week in range(n_weeks):
            day = first + week * 7
            start, end = np.searchsorted(data.item_days, [day - 365 - 7, day - 365 + 21])
            rows[week] = np.log1p(np.bincount(data.item_ids[start:end], minlength=data.n_items))
        result['last_year'] = rows
    if config.get('use_long_popularity'):
        rows = np.zeros((n_weeks, data.n_items), dtype=np.float32)
        counts = np.zeros(data.n_items)
        decay = 0.5 ** (7 / 90.0)
        start = 0
        for week in range(n_weeks):
            rows[week] = np.log1p(counts)
            counts *= decay
            end = np.searchsorted(data.item_days, first + (week + 1) * 7)
            counts += np.bincount(data.item_ids[start:end], minlength=data.n_items)
            start = end
        result['long_popularity'] = rows
    return result


def active_matrix(data: Dataset, first: int, n_days: int) -> np.ndarray:
    result = np.zeros((n_days, data.n_items), dtype=bool)
    for offset in range(n_days):
        day = first + offset
        start, end = np.searchsorted(data.item_days, [day - ACTIVE_DAYS, day])
        result[offset, data.item_ids[start:end]] = True
    return result


def calendar(days: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * (np.asarray(days) % 365.25) / 365.25
    return np.stack([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=-1).astype(np.float32)


def encode_requests(requests: list[Request], history: int, require_target: bool = True) -> dict:
    n = len(requests)
    items = np.full((n, history), -1, dtype=np.int64)
    ages = np.zeros((n, history), dtype=np.float32)
    days = np.zeros(n, dtype=np.int64)
    sex = np.zeros(n, dtype=np.int64)
    age = np.zeros(n, dtype=np.int64)
    n_target = max(len(r.target) for r in requests)
    targets = np.full((n, min(n_target, 12)), -1, dtype=np.int64)
    for i, request in enumerate(requests):
        days[i], sex[i], age[i] = request.day, request.sex, request.age
        if len(request.history_items):
            taken = request.history_items[-history:]
            items[i, :len(taken)] = taken
            ages[i, :len(taken)] = request.day - request.history_days[-history:]
        seen = set(request.history_items.tolist())
        novel = [item for item in request.target.tolist() if item not in seen][:targets.shape[1]]
        targets[i, :len(novel)] = novel
    keep = (targets >= 0).any(axis=1) if require_target else np.ones(n, dtype=bool)
    return {'items': items[keep], 'ages': ages[keep], 'days': days[keep], 'sex': sex[keep], 'age': age[keep], 'targets': targets[keep]}


class HybridModel(nn.Module):
    def __init__(self, cats: dict, text: np.ndarray, known: np.ndarray, config: dict, popularity_matrix_shape: tuple):
        super().__init__()
        self.config = config
        self.register_buffer('text', torch.from_numpy(text))
        self.register_buffer('known', torch.from_numpy(known))
        self.embeddings = nn.ModuleDict()
        self.register_buffer('categories', torch.stack([torch.from_numpy(cats[name] + 1).long() for name in CATEGORICAL], dim=1))
        width = 0
        for index, name in enumerate(CATEGORICAL):
            size = int(self.categories[:, index].max()) + 2
            dimension = min(32, max(4, int(size ** 0.5) * 2))
            self.embeddings[name] = nn.Embedding(size, dimension)
            width += dimension
        if config['use_text']:
            width += text.shape[1]
        dim, hidden = config['dim'], config['hidden']
        self.item_ids = nn.Embedding(len(known) + 1, dim, padding_idx=0) if config['use_ids'] else None
        self.item_mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, dim))
        user_in = 0
        if config['use_history']:
            user_in += dim + 2
        if config['use_profile']:
            self.sex = nn.Embedding(len(SEXES), 8)
            self.age = nn.Embedding(len(AGE_BANDS), 8)
            user_in += 16
        if config['use_calendar']:
            user_in += 4
        user_in = max(user_in, 1)
        self.user_mlp = nn.Sequential(nn.Linear(user_in, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, dim))
        self.log_half_life = nn.Parameter(torch.tensor(float(np.log(180.0))))
        self.popularity_weight = nn.Parameter(torch.tensor(1.0))
        self.sex_popularity_weight = nn.Parameter(torch.tensor(0.0))
        self.age_popularity_weight = nn.Parameter(torch.tensor(0.0))
        self.extra_names = [name for name, key in (('season_prior', 'use_season_prior'), ('last_year', 'use_last_year'), ('long_popularity', 'use_long_popularity')) if config.get(key)]
        self.extra_weights = nn.Parameter(torch.zeros(len(self.extra_names)))
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(config['temperature']))))

    def encode_items(self, training: bool = False) -> torch.Tensor:
        parts = [self.embeddings[name](self.categories[:, index]) for index, name in enumerate(CATEGORICAL)]
        if self.config['use_text']:
            parts.append(self.text)
        vectors = self.item_mlp(torch.cat(parts, dim=1))
        if self.item_ids is not None:
            ids = (torch.arange(len(self.known), device=vectors.device) + 1) * self.known.long()
            id_vectors = self.item_ids(ids)
            if training:
                keep = torch.rand(len(ids), 1, device=vectors.device) >= self.config['id_dropout']
                id_vectors = id_vectors * keep
            vectors = vectors + id_vectors
        return F.normalize(vectors, dim=1)

    def encode_users(self, batch: dict, item_vectors: torch.Tensor, training: bool = False) -> torch.Tensor:
        parts = []
        n = len(batch['days'])
        if self.config['use_history']:
            mask = batch['items'] >= 0
            if training:
                drop = torch.rand(n, 1, device=mask.device) < self.config['history_dropout']
                mask = mask & ~drop
            vectors = item_vectors[batch['items'].clamp(min=0)]
            weights = torch.exp(-batch['ages'] / self.log_half_life.exp()) * mask
            total = weights.sum(dim=1, keepdim=True)
            pooled = (vectors * weights.unsqueeze(-1)).sum(dim=1) / total.clamp(min=1e-6)
            length = torch.log1p(mask.sum(dim=1, keepdim=True).float())
            parts += [pooled, length, (total > 0).float()]
        if self.config['use_profile']:
            parts += [self.sex(batch['sex']), self.age(batch['age'])]
        if self.config['use_calendar']:
            parts.append(batch['calendar'])
        if not parts:
            parts.append(torch.zeros(n, 1, device=batch['days'].device))
        return F.normalize(self.user_mlp(torch.cat(parts, dim=1)), dim=1)

    def scores(self, users: torch.Tensor, items: torch.Tensor, popularity: torch.Tensor, sex_popularity=None, age_popularity=None, extras=None) -> torch.Tensor:
        logits = users @ items.T / self.log_temperature.exp()
        if self.config['use_popularity']:
            logits = logits + self.popularity_weight * popularity
        if self.config['use_cohort_popularity'] and sex_popularity is not None:
            logits = logits + self.sex_popularity_weight * sex_popularity + self.age_popularity_weight * age_popularity
        if extras:
            for index, name in enumerate(self.extra_names):
                logits = logits + self.extra_weights[index] * extras[name]
        return logits


def batch_of(tensors: dict, index: torch.Tensor, device) -> dict:
    return {key: value[index].to(device) for key, value in tensors.items()}


def train_model(data: Dataset, until: int, config: dict, device: str, log=print) -> tuple[HybridModel, dict]:
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < until]] = True
    text, vectorizer, svd = text_features(data.items, known, config['text_dim'], config['seed'])
    popularity, first = popularity_matrix(data, config['half_life'])
    active = active_matrix(data, first, len(popularity))
    train = build_requests(data, int(data.item_days.min()), until)
    train = [r for r in train if r.customer >= 0]
    encoded = encode_requests(train, config['history'])
    log(f"train visits {len(encoded['days'])}, known items {known.sum()}")
    tensors = {key: torch.from_numpy(value) for key, value in encoded.items()}
    tensors['calendar'] = torch.from_numpy(calendar(encoded['days']))
    by_sex, by_age = cohort_popularity(data, config['half_life'], first, len(popularity))
    pop_tensor = torch.from_numpy(popularity).to(device)
    sex_tensor, age_tensor = torch.from_numpy(by_sex).to(device), torch.from_numpy(by_age).to(device)
    extras = extra_features(data, config, first, len(popularity))
    extra_tensors = {name: torch.from_numpy(value).to(device) for name, value in extras.items()}
    active_tensor = torch.from_numpy(active).to(device)
    model = HybridModel(data.categories, text, known, config, popularity.shape).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    total_steps = config['epochs'] * max(1, len(encoded['days']) // config['batch'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config['lr'], total_steps=total_steps, pct_start=0.1)
    history = []
    generator = torch.Generator().manual_seed(config['seed'])
    for epoch in range(config['epochs']):
        started = time.time()
        model.train()
        order = torch.randperm(len(encoded['days']), generator=generator)
        total, steps = 0.0, 0
        for start in range(0, len(order) - config['batch'] + 1, config['batch']):
            batch = batch_of(tensors, order[start:start + config['batch']], device)
            # Скрываем часть профиля, чтобы модель работала и при неполной анкете; пол и возраст скрываются независимо.
            size = len(batch['sex'])
            batch['sex'] = torch.where(torch.rand(size, device=device) < config['profile_dropout'], SEXES.index('unknown'), batch['sex'])
            batch['age'] = torch.where(torch.rand(size, device=device) < config['profile_dropout'], AGE_BANDS.index('unknown'), batch['age'])
            items = model.encode_items(training=True)
            users = model.encode_users(batch, items, training=True)
            offsets = batch['days'] - first
            weeks = offsets // 7
            raw = model.scores(users, items, pop_tensor[offsets], sex_tensor[weeks, batch['sex']], age_tensor[weeks, batch['age']], {name: value[weeks] for name, value in extra_tensors.items()})
            # Только продающиеся в этот день товары; чужие цели корзины и уже купленное не считаем отрицательными.
            allowed = active_tensor[offsets].clone()
            rows = torch.arange(len(raw), device=device)
            targets = batch['targets']
            target_mask = targets >= 0
            history_mask = batch['items'] >= 0
            allowed[rows.unsqueeze(1).expand_as(batch['items'])[history_mask], batch['items'][history_mask]] = False
            excluded = torch.zeros_like(allowed)
            excluded[rows.unsqueeze(1).expand_as(targets)[target_mask], targets[target_mask]] = True
            negatives = torch.logsumexp(raw.masked_fill(~allowed | excluded, -1e4), dim=1)
            positive_rows = rows.unsqueeze(1).expand_as(targets)[target_mask]
            positive_logits = raw[positive_rows, targets[target_mask]]
            loss = (torch.logaddexp(negatives[positive_rows], positive_logits) - positive_logits).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            steps += 1
        row = {'epoch': epoch + 1, 'loss': total / max(steps, 1), 'seconds': round(time.time() - started, 1),
               'half_life_days': model.log_half_life.exp().item(), 'popularity_weight': model.popularity_weight.item(),
               'sex_popularity_weight': model.sex_popularity_weight.item(), 'age_popularity_weight': model.age_popularity_weight.item(),
               'temperature': model.log_temperature.exp().item()}
        history.append(row)
        log(json.dumps(row))
    return model, {'history': history, 'popularity': popularity, 'by_sex': by_sex, 'by_age': by_age, 'extras': extras, 'first_day': first, 'known_items': int(known.sum()), 'vectorizer': vectorizer, 'svd': svd}


class NeuralScorer:
    def __init__(self, name: str, model: HybridModel, info: dict, device: str, history: int):
        self.name, self.model, self.device, self.first, self.history = name, model.eval(), device, info['first_day'], history
        self.popularity = torch.from_numpy(info['popularity']).to(device)
        self.by_sex, self.by_age = torch.from_numpy(info['by_sex']).to(device), torch.from_numpy(info['by_age']).to(device)
        self.extras = {name: torch.from_numpy(value).to(device) for name, value in info.get('extras', {}).items()}
        self.lags = {'history': 0, 'popularity': 0, 'cohort': 0}  # искусственная задержка данных для замера свежести
        with torch.no_grad():
            self.items = model.encode_items()
        self.pop_row = None

    def begin_day(self, day: int):
        self.pop_row = self.popularity[max(day - self.first - self.lags['popularity'], 0)].unsqueeze(0)
        self.week = max(day - self.first - self.lags['cohort'], 0) // 7
        self.extra_row = {name: value[max(day - self.first - self.lags['popularity'], 0) // 7].unsqueeze(0) for name, value in self.extras.items()}

    @torch.no_grad()
    def score(self, request: Request) -> np.ndarray:
        if self.lags['history'] and len(request.history_days):
            cut = np.searchsorted(request.history_days, request.day - self.lags['history'])
            request = Request(request.day, request.customer, request.sex, request.age, request.online, request.history_days[:cut], request.history_items[:cut], request.target, request.store)
        encoded = encode_requests([request], self.history, require_target=False)
        batch = {key: torch.from_numpy(value).to(self.device) for key, value in encoded.items()}
        batch.pop('targets')  # цели нужны только обучению, модель их не видит
        batch['calendar'] = torch.from_numpy(calendar(encoded['days'])).to(self.device)
        users = self.model.encode_users(batch, self.items)
        sex_row = self.by_sex[self.week, request.sex].unsqueeze(0)
        age_row = self.by_age[self.week, request.age].unsqueeze(0)
        return self.model.scores(users, self.items, self.pop_row, sex_row, age_row, self.extra_row).squeeze(0).cpu().numpy()


def paired_bootstrap(first: np.ndarray, second: np.ndarray, rounds: int = 2000, seed: int = 42) -> dict:
    """Разница средних между двумя алгоритмами на одних запросах, с 95% интервалом."""
    rng = np.random.default_rng(seed)
    difference = first - second
    means = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(rounds)]
    return {'difference': float(difference.mean()), 'low': float(np.percentile(means, 2.5)), 'high': float(np.percentile(means, 97.5))}


def compare_with_baselines(data: Dataset, requests: list[Request], known: np.ndarray, neural_scorer) -> dict:
    """Парная проверка на тестовом периоде; параметры простых алгоритмов выбраны на validation."""
    half_life, smoothing, gamma_type, gamma_brand, recency = 14.0, 500.0, 0.5, 0.5, 1095.0
    scorers = {'popularity': Popularity(data, 'pop_decay14', half_life=half_life),
               'cohort': Cohort(data, half_life, smoothing, 1.0),
               'cohort_affinity': Affinity(data, Cohort(data, half_life, smoothing, 1.0), gamma_type, gamma_brand, recency)}
    neural_details = []
    evaluate(data, requests, neural_scorer, known, neural_details)
    segments = np.array([row[0] for row in neural_details])
    neural_recall = np.array([row[1] for row in neural_details])
    neural_ndcg = np.array([row[2] for row in neural_details])
    result = {}
    for name, scorer in scorers.items():
        details = []
        evaluate(data, requests, scorer, known, details)
        recall = np.array([row[1] for row in details])
        ndcg = np.array([row[2] for row in details])
        result[name] = {}
        for segment in ('warm', 'new_customer', 'anonymous'):
            chosen = segments == segment
            result[name][segment] = {'requests': int(chosen.sum()), 'recall_neural': float(neural_recall[chosen].mean()), 'recall_other': float(recall[chosen].mean()),
                                     'recall_difference': paired_bootstrap(neural_recall[chosen], recall[chosen]),
                                     'ndcg_neural': float(neural_ndcg[chosen].mean()), 'ndcg_other': float(ndcg[chosen].mean()),
                                     'ndcg_difference': paired_bootstrap(neural_ndcg[chosen], ndcg[chosen])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/neural'))
    parser.add_argument('--stage', choices=['validation', 'test', 'final'], default='validation')
    parser.add_argument('--tuning-requests', type=int, default=8000)
    parser.add_argument('--name', default='hybrid')
    parser.add_argument('--config', default='{}', help='JSON с изменениями параметров')
    args = parser.parse_args()
    config = {**DEFAULTS, **json.loads(args.config)}
    args.output.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = load_dataset(args.prepared)
    if args.stage == 'final':
        start = end = int(data.item_days.max()) + 1  # рабочая модель обучается на всей истории, метрик у неё нет
    else:
        window = VALIDATION if args.stage == 'validation' else TEST
        start, end = to_day(window[0]), to_day(window[1])
    log_path = args.output / f'{args.name}_{args.stage}.log'

    def log(message):
        print(message, flush=True)
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(str(message) + '\n')

    log(f'device {device}, config {json.dumps(config, ensure_ascii=False)}')
    started = time.time()
    model, info = train_model(data, start, config, device, log)
    train_seconds = round(time.time() - started, 1)
    if args.stage == 'final':
        joblib.dump({'state': {key: value.cpu() for key, value in model.state_dict().items()}, 'config': config, 'vectorizer': info['vectorizer'], 'svd': info['svd'],
                     'item_ids': data.items.item_id.tolist(), 'trained_until': start, 'training': info['history'], 'train_seconds': train_seconds}, args.output / f'{args.name}.joblib')
        log(f'saved {args.name}.joblib, train_seconds {train_seconds}')
        return
    limit = args.tuning_requests if args.stage == 'validation' else None
    requests = build_requests(data, start, end, limit_per_segment=limit)
    known = np.zeros(data.n_items, dtype=bool)
    known[data.item_ids[data.item_days < start]] = True
    scorer = NeuralScorer(args.name, model, info, device, config['history'])
    row = run(scorer, data, requests, known)
    show(row)
    row.update(stage=args.stage, config=config, train_seconds=train_seconds, training=info['history'], known_items=info['known_items'])
    (args.output / f'{args.name}_{args.stage}.json').write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding='utf-8')
    if args.stage == 'test':
        torch.save({'state': model.state_dict(), 'config': config}, args.output / f'{args.name}.pt')
        comparison = compare_with_baselines(data, requests, known, scorer)
        (args.output / f'{args.name}_comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
