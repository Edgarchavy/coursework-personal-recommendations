"""Профили правил: сохранённые наборы настроек админки, которые можно применить, выгрузить файлом и загрузить в другом месте.

Профиль — это всё, что настраивается в админке: правила, группы, циклы покупки, ограничения списка, общий переключатель.
Встроенные профили лежат рядом с кодом (папка profiles/) и не меняются из админки. Свои профили хранятся в
artifacts/profiles. Перед каждым применением профиля текущие правила сохраняются как «Предыдущие правила», поэтому
неудачный эксперимент отменяется одним нажатием.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from .rules import RuleError, parse_ruleset

BUILTIN = Path(__file__).with_name('profiles')
FORMAT = 'mysport-rec-profile'
PREVIOUS = 'previous'


def summary(rules: dict) -> dict:
    return {'rules': len(rules.get('rules', [])), 'groups': len(rules.get('groups', [])),
            'cycles': len(rules['cycles']) if rules.get('cycles') is not None else None, 'enabled': bool(rules.get('enabled', True))}


def wrap(name: str, description: str, rules: dict, profile_id: str | None = None) -> dict:
    return {'format': FORMAT, 'format_version': 1, 'id': profile_id or 'u-' + uuid.uuid4().hex[:10], 'name': name.strip() or 'Без названия',
            'description': description.strip(), 'created_at': datetime.now().isoformat(timespec='seconds'), 'rules': rules}


def validate(profile: dict) -> dict:
    """Проверяет профиль так же, как правила при сохранении. Принимает и голый набор правил (как в rules.json)."""
    if not isinstance(profile, dict):
        raise RuleError('Файл профиля — JSON-объект')
    if profile.get('format') != FORMAT:
        if 'rules' in profile and isinstance(profile['rules'], list):
            profile = wrap('Загруженные правила', '', profile)
        else:
            raise RuleError('Это не профиль правил: нет поля format или списка правил')
    rules = profile.get('rules')
    if not isinstance(rules, dict):
        raise RuleError('В профиле нет набора правил')
    parse_ruleset(rules)
    return profile


class Profiles:
    def __init__(self, folder: Path | None, builtin: Path = BUILTIN):
        self.folder, self.builtin = folder, builtin

    def _files(self):
        for folder, builtin in ((self.builtin, True), (self.folder, False)):
            if folder and folder.exists():
                for path in sorted(folder.glob('*.json')):
                    yield path, builtin

    def all(self) -> list[dict]:
        result = []
        for path, builtin in self._files():
            try:
                profile = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            result.append({'id': profile['id'], 'name': profile['name'], 'description': profile.get('description', ''), 'created_at': profile.get('created_at'),
                           'builtin': builtin, 'previous': profile['id'] == PREVIOUS, **summary(profile['rules'])})
        # Встроенные первыми, затем свои от новых к старым; «Предыдущие правила» — в самом конце.
        return sorted(result, key=lambda row: (row['previous'], not row['builtin'], '' if row['builtin'] else _desc(row['created_at'])))

    def get(self, profile_id: str) -> dict:
        for path, builtin in self._files():
            profile = json.loads(path.read_text(encoding='utf-8'))
            if profile.get('id') == profile_id:
                return {**profile, 'builtin': builtin}
        raise KeyError(profile_id)

    def save(self, profile: dict) -> dict:
        if not self.folder:
            raise RuleError('Папка профилей не задана')
        profile = validate(profile)
        profile = {key: value for key, value in profile.items() if key != 'builtin'}
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.folder / f"{profile['id']}.tmp"
        temporary.write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding='utf-8')
        temporary.replace(self.folder / f"{profile['id']}.json")
        return profile

    def add(self, name: str, description: str, rules: dict) -> dict:
        return self.save(wrap(name, description, rules))

    def import_profile(self, profile: dict) -> dict:
        """Загруженный файл всегда становится новым своим профилем: встроенный или чужой с тем же id не перезаписывается."""
        profile = validate(profile)
        return self.save({**profile, 'id': 'u-' + uuid.uuid4().hex[:10], 'imported_at': datetime.now().isoformat(timespec='seconds')})

    def remember_previous(self, rules: dict):
        self.save(wrap('Предыдущие правила', 'Правила, которые действовали до последнего применения профиля', rules, PREVIOUS))

    def delete(self, profile_id: str):
        profile = self.get(profile_id)
        if profile['builtin']:
            raise RuleError('Встроенный профиль удалить нельзя')
        (self.folder / f'{profile_id}.json').unlink()


def _desc(text: str | None) -> str:
    """Ключ сортировки «новые первыми» для строки даты."""
    return ''.join(chr(0x10FFFF - ord(char)) for char in (text or ''))
