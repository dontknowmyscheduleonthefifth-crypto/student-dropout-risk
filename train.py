"""Train, compare and export models for the synthetic dropout competition."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

SEED = 42
EXCLUDED = ['id', 'gender', 'international', 'first_generation']
CATEGORICAL = ['program']


def models(columns):
    numeric = [col for col in columns if col not in CATEGORICAL]

    def pipe(model, polynomial=False):
        transform = StandardScaler()
        if polynomial:
            transform = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler())
        return make_pipeline(ColumnTransformer([
            ('numeric', transform, numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL),
        ]), model)

    linear = pipe(LogisticRegression(C=1, max_iter=1000))
    quadratic = pipe(LogisticRegression(C=0.01, max_iter=1000), polynomial=True)
    boosting = pipe(HistGradientBoostingClassifier(
        max_iter=170, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=0.05, l2_regularization=4,
        random_state=SEED))
    return {
        'majority': DummyClassifier(strategy='most_frequent'),
        'logistic': linear,
        'logistic_balanced': pipe(LogisticRegression(C=1, max_iter=1000, class_weight='balanced')),
        'logistic_quadratic': quadratic,
        'hist_gradient_boosting': boosting,
        'ensemble': VotingClassifier([('linear', linear), ('quadratic', quadratic), ('boost', boosting)],
                                     voting='soft', weights=[3, 2, 1]),
    }


def metrics(actual, predicted):
    return {
        'macro_f1': float(f1_score(actual, predicted, average='macro', zero_division=0)),
        'risk_recall': float(recall_score(actual, predicted, zero_division=0)),
        'risk_precision': float(precision_score(actual, predicted, zero_division=0)),
        'risk_f1': float(f1_score(actual, predicted, zero_division=0)),
        'confusion_matrix': confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    train = pd.read_csv(args.data / 'train.csv')
    test = pd.read_csv(args.data / 'test.csv')
    sample = pd.read_csv(args.data / 'sample_submission.csv')
    if (list(sample.columns) != ['id', 'dropout'] or len(test) != 2400
            or not all(table['id'].notna().all() and table['id'].is_unique for table in (train, test, sample))
            or set(test['id']) != set(sample['id']) or set(train['id']) & set(test['id'])
            or set(train['dropout']) != {0, 1} or set(train.columns) - {'dropout'} != set(test.columns)):
        raise ValueError('Unexpected input schema, IDs, or target')
    features = [c for c in test if c not in EXCLUDED]
    x, y = train[features], train['dropout']
    if x.isna().any().any() or test[features].isna().any().any():
        raise ValueError('Unexpected missing values in the competition features')
    dev_x, hold_x, dev_y, hold_y = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = models(features)
    rows = {}
    for name, model in candidates.items():
        scores = cross_val_predict(model, dev_x, dev_y, cv=inner, method='predict_proba')[:, 1]
        thresholds = [0.5] if name == 'majority' else np.linspace(0.10, 0.90, 161)
        threshold = float(max(thresholds, key=lambda t: (
            f1_score(dev_y, scores >= t, average='macro'), -abs(t - 0.5))))
        oof = metrics(dev_y, scores >= threshold)
        model.fit(dev_x, dev_y)
        hold = metrics(hold_y, model.predict_proba(hold_x)[:, 1] >= threshold)
        rows[name] = {'threshold': threshold, 'oof': oof, 'holdout': hold}
        print(f'{name:24} threshold {threshold:.3f} | OOF F1 {oof["macro_f1"]:.4f} '
              f'| holdout F1 {hold["macro_f1"]:.4f} | holdout recall {hold["risk_recall"]:.4f}', flush=True)

    winner = max(rows, key=lambda name: rows[name]['oof']['macro_f1'])
    model, threshold = candidates[winner], rows[winner]['threshold']
    model.fit(x, y)
    predictions = model.predict_proba(test[features])[:, 1]
    result = sample[['id']].assign(dropout=(pd.Series(predictions, index=test['id'])
                                          .reindex(sample['id']).to_numpy() >= threshold).astype(int))
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / 'submission.csv', index=False, encoding='utf-8')
    report = {'selected': winner, 'development_rows': len(dev_x), 'holdout_rows': len(hold_x),
              'class_counts': y.value_counts().sort_index().to_dict(),
              'test_predictions': result['dropout'].value_counts().sort_index().to_dict(), 'models': rows}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    joblib.dump({'model': model, 'threshold': threshold, 'features': features, 'categorical': CATEGORICAL,
                 'categories': {c: sorted(x[c].unique().tolist()) for c in CATEGORICAL}, 'name': winner},
                args.output / 'model.joblib', compress=3)
    print(f'Selected {winner}; predicted risk cases: {result.dropout.sum()}')


if __name__ == '__main__':
    main()
