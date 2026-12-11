"""Loopback HTTP prototype for synthetic student records."""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

MAX_BODY = 8192
NOTICE = 'Синтетический прототип для обсуждения поддержки студентов.'


def create_handler(bundle):
    model = bundle['model']
    threshold = bundle['threshold']
    features = bundle['features']
    categories = bundle['categories']

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            content = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == '/health':
                self.reply(200, {'status': 'ok', 'model': bundle['name']})
            elif self.path == '/schema':
                self.reply(200, {'required_features': features, 'categories': categories,
                                 'threshold': threshold, 'notice': NOTICE})
            else:
                self.reply(404, {'error': 'Use GET /health, GET /schema or POST /predict'})

        def do_POST(self):
            if self.path != '/predict':
                self.reply(404, {'error': 'Use POST /predict'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 1 or length > MAX_BODY:
                    raise ValueError(f'Content-Length must be between 1 and {MAX_BODY}')
                record = json.loads(self.rfile.read(length))
                if not isinstance(record, dict) or set(record) != set(features):
                    raise ValueError('Provide exactly the fields from GET /schema')
                for key in features:
                    value = record[key]
                    if key in categories:
                        if not isinstance(value, str) or value not in categories[key]:
                            raise ValueError(f'Invalid category for {key}')
                    elif (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                        raise ValueError(f'{key} must be a finite nonnegative number')
                    elif key.endswith('_pct') and value > 100:
                        raise ValueError(f'{key} must be between 0 and 100')
                    elif key in ('scholarship', 'tuition_debt') and value not in (0, 1):
                        raise ValueError(f'{key} must be 0 or 1')
                    elif key == 'stress_index' and not 1 <= value <= 10:
                        raise ValueError('stress_index must be between 1 and 10')
            except (ValueError, OverflowError) as error:
                self.reply(400, {'error': str(error)})
                return
            score = float(model.predict_proba(pd.DataFrame([record], columns=features))[0, 1])
            self.reply(200, {'dropout': int(score >= threshold), 'risk_score': score,
                             'threshold': threshold, 'notice': NOTICE})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('model.joblib'))
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    with HTTPServer(('127.0.0.1', args.port), create_handler(bundle)) as server:
        print(f'http://127.0.0.1:{args.port}/schema', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
