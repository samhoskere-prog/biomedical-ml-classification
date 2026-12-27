"""AI-assisted educational error audit of the existing benchmark, not clinical advice.
Run from the repository root: python error_analysis.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = Path(__file__).resolve().parent / 'results'
FEATURES = ['mean radius', 'mean texture', 'mean concavity', 'mean concave points']


def main():
    OUT.mkdir(exist_ok=True)
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, (data.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=SEED, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Reproduce v1.1 threshold selection on training data alone.
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
    rows = []
    for t in np.linspace(.01, .99, 99):
        tn, fp, fn, tp = confusion_matrix(y_train, oof >= t, labels=[0, 1]).ravel()
        rows.append(dict(threshold=t, sensitivity=tp/(tp+fn), specificity=tn/(tn+fp)))
    validation = pd.DataFrame(rows)
    feasible = validation[validation.sensitivity >= .97]
    rank = ['specificity', 'sensitivity', 'threshold']
    if feasible.empty:
        feasible = validation
        rank = ['sensitivity', 'specificity', 'threshold']
    chosen = float(feasible.sort_values(rank, ascending=False).iloc[0].threshold)
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]

    # IDs are row indices of the public dataset, not patient identifiers.
    audit = pd.DataFrame({'sample_index': X_test.index, 'actual': y_test.to_numpy(),
                          'malignancy_score': prob})
    for name, t in [('default', .50), ('selected', chosen)]:
        pred = (prob >= t).astype(int)
        audit[name + '_prediction'] = pred
        audit[name + '_outcome'] = np.select(
            [(audit.actual == 1) & (pred == 0), (audit.actual == 0) & (pred == 1)],
            ['FN', 'FP'], default='Correct')
    audit['changed'] = audit.default_prediction != audit.selected_prediction
    audit = audit.sort_values('malignancy_score').reset_index(drop=True)
    audit.to_csv(OUT/'error_audit_predictions.csv', index=False, float_format='%.6f')
    errors = audit[(audit.default_outcome != 'Correct') | (audit.selected_outcome != 'Correct')].copy()
    errors.to_csv(OUT/'error_audit_cases.csv', index=False, float_format='%.6f')

    # Compare originally missed malignant samples to malignant training samples.
    # These are descriptive differences, not explanations of model causality.
    reference = X_train.loc[y_train == 1, FEATURES]
    profiles = []
    for case in errors[errors.actual == 1].itertuples(index=False):
        for feature in FEATURES:
            value = float(X_test.loc[case.sample_index, feature])
            profiles.append({'sample_index': case.sample_index, 'feature': feature,
                             'sample_value': value, 'malignant_train_mean': reference[feature].mean(),
                             'malignant_train_sd': reference[feature].std(),
                             'z_vs_malignant_train': (value-reference[feature].mean())/reference[feature].std(),
                             'selected_outcome': case.selected_outcome})
    pd.DataFrame(profiles).to_csv(OUT/'error_audit_features.csv', index=False, float_format='%.6f')

    fig, ax = plt.subplots(figsize=(9, 4.7))
    for label, name, color in [(0, 'Actual benign', '#377eb8'), (1, 'Actual malignant', '#d95f02')]:
        scores = audit.loc[audit.actual == label, 'malignancy_score'].to_numpy()
        # Spread points vertically by their within-class sorted rank for legibility.
        y_plot = label + np.linspace(-.15, .15, len(scores))
        ax.scatter(scores, y_plot, label=name, color=color, alpha=.75, s=22)
    ax.axvline(.50, color='#444444', linestyle='--', label='Default 0.50')
    ax.axvline(chosen, color='#008060', linestyle=':', linewidth=2, label=f'Selected {chosen:.2f}')
    ax.set(xlim=(-.02, 1.02), ylim=(-.3, 1.35), yticks=[0,1], yticklabels=['Benign','Malignant'],
           xlabel='Model-estimated malignancy probability (not clinically calibrated)',
           title='Exploratory holdout error audit: decision thresholds')
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.19), ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT/'error_audit_scores.png', dpi=160); plt.close(fig)
    print(f'Training-selected threshold: {chosen:.2f}')
    print('\nMisclassified at either threshold:')
    print(errors.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print('\nOriginal false negatives corrected:', int(((audit.default_outcome == 'FN') & (audit.selected_outcome == 'Correct')).sum()))
    print('Remaining false negatives:', int((audit.selected_outcome == 'FN').sum()))
    print('New false positives:', int(((audit.default_outcome != 'FP') & (audit.selected_outcome == 'FP')).sum()))
    print('\nFeature comparison (descriptive, not causal):')
    print(pd.DataFrame(profiles).to_string(index=False, float_format=lambda x: f'{x:.3f}'))

if __name__ == '__main__':
    main()
