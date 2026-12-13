"""Запуск приложения рекомендаций: python -m mysport_rec.server [--host 127.0.0.1] [--port 8710].

По умолчанию приложение доступно только с этого же компьютера, на котором работает и 1С.
Открывать порт наружу без ключа API (MYSPORT_REC_API_KEY) и TLS нельзя.
"""
from __future__ import annotations

import argparse
import os

import uvicorn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=os.environ.get('MYSPORT_REC_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('MYSPORT_REC_PORT', '8710')))
    args = parser.parse_args()
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not os.environ.get('MYSPORT_REC_API_KEY'):
        parser.error('Для адреса, доступного из сети, задайте ключ в переменной MYSPORT_REC_API_KEY')
    uvicorn.run('mysport_rec.api:app', host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
