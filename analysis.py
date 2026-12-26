"""Reproducible educational benchmark; not a clinical diagnostic system."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score,
    precision_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = Path(__file__).resolve().parent / 'results'

def main():
    OUT.mkdir(exist_ok=True)
    data = load_breast_cancer(as_frame=True)
    X = data.data
    # sklearn encodes malignant as zero; explicitly make it our positive class.
    y = (data.target == 0).astype(int)
    assert X.shape == (569, 30) and X.isna().sum().sum() == 0
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    # Scaling occurs within each CV fold and is fitted only on training data.
    models = {
        'Majority baseline': DummyClassifier(strategy='most_frequent'),
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        'Random forest': RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv,
            scoring={'auc':'roc_auc','recall':'recall','balanced_accuracy':'balanced_accuracy'})
        rows.append({'model':name,'cv_auc_mean':scores['test_auc'].mean(),
                     'cv_auc_sd':scores['test_auc'].std(),
                     'cv_recall_mean':scores['test_recall'].mean(),
                     'cv_balanced_accuracy_mean':scores['test_balanced_accuracy'].mean()})
    cv_results = pd.DataFrame(rows).sort_values('cv_auc_mean', ascending=False)
    cv_results.to_csv(OUT/'cross_validation.csv', index=False, float_format='%.6f')
    # Choose model using training CV, not holdout performance.
    winner = cv_results.iloc[0]['model']
    model = models[winner].fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]
    baseline = models['Majority baseline'].fit(X_train,y_train)
    base_pred = baseline.predict(X_test)
    holdout = pd.DataFrame([{'model':winner,'accuracy':accuracy_score(y_test,pred),
        'balanced_accuracy':balanced_accuracy_score(y_test,pred),
        'malignant_recall':recall_score(y_test,pred),
        'malignant_precision':precision_score(y_test,pred,zero_division=0),
        'roc_auc':roc_auc_score(y_test,prob)},
        {'model':'Majority baseline','accuracy':accuracy_score(y_test,base_pred),
        'balanced_accuracy':balanced_accuracy_score(y_test,base_pred),
        'malignant_recall':recall_score(y_test,base_pred),
        'malignant_precision':precision_score(y_test,base_pred,zero_division=0),
        'roc_auc':roc_auc_score(y_test,baseline.predict_proba(X_test)[:,1])}])
    holdout.to_csv(OUT/'holdout_metrics.csv',index=False,float_format='%.6f')
    pd.DataFrame({'split':['train','test'],'samples':[len(y_train),len(y_test)],
        'malignant':[int(y_train.sum()),int(y_test.sum())]}).to_csv(OUT/'data_summary.csv',index=False)
    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Benign','Malignant'],cmap='Blues',ax=ax,colorbar=False)
    ax.set_title(f'Holdout confusion matrix\n{winner}'); fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,5))
    RocCurveDisplay.from_predictions(y_test,prob,ax=ax,name=winner)
    ax.plot([0,1],[0,1],'--',color='gray',label='Chance'); ax.legend(); ax.set_title('Holdout ROC curve'); fig.tight_layout(); fig.savefig(OUT/'roc_curve.png',dpi=160); plt.close(fig)
    # Exploratory plots use training data only.
    fig, ax = plt.subplots(figsize=(7,4))
    for label, title in [(0,'Benign'),(1,'Malignant')]:
        ax.hist(X_train.loc[y_train==label,'mean radius'],bins=20,alpha=.65,label=title)
    ax.set(xlabel='Mean nuclear radius (dataset units)',ylabel='Training samples',title='Training data: mean radius by diagnosis'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'feature_distribution.png',dpi=160); plt.close(fig)
    print(cv_results.to_string(index=False)); print('\nHoldout:\n',holdout.to_string(index=False))

if __name__ == '__main__':
    main()
