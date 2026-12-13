"""Сверка customers.json сайта с историей модели: формат, другой ключ, тестовые аккаунты."""
import json

import pandas as pd

from mysport_rec.customer_map import check, main, probe

A = 'id_' + 'A' * 43
B = 'id_' + 'B' * 43
OTHER = 'id_' + 'Z' * 43


def history():
    return pd.Series({A: 3, B: 1})


def test_matching_key_links_history():
    report = check({'000123': A, '000456': B, '000789': OTHER}, history())
    assert report['with_history'] == 2
    assert report['history_customers_linked_share'] == 1.0
    assert report['problems'] == []


def test_other_key_is_reported():
    report = check({'000123': OTHER}, history())
    assert report['with_history'] == 0
    assert any('ключ' in problem for problem in report['problems'])


def test_invalid_entries_and_bom_are_problems():
    report = check({'': A, '1': 'id_short', '2': 5, '3': A}, history(), bom=True)
    assert report['invalid'] == 3
    assert report['bom']
    assert len(report['problems']) == 2


def test_probe_expected_scenarios():
    rows = {row['code']: row for row in probe({'1': A, '2': OTHER}, history(), ['1', '2', '3'])}
    assert rows['1']['expected_scenario'] == 'history' and rows['1']['purchases'] == 3
    assert rows['2']['linked'] and rows['2']['purchases'] == 0
    assert rows['3']['expected_scenario'] == 'anonymous'


def test_cli_prints_counts_not_ids(tmp_path, capsys):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    pd.DataFrame({'customer_id': [A, A, B, None]}).to_parquet(prepared / 'purchases.parquet', index=False)
    path = tmp_path / 'customers.json'
    path.write_text(json.dumps({'000123': A}), encoding='utf-8')
    assert main([str(path), '--prepared', str(prepared), '--code', '000123']) == 0
    out = capsys.readouterr().out
    assert A not in out
    assert 'ожидаемый сценарий: history' in out
