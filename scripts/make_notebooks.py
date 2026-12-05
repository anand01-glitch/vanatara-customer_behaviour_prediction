"""Generate the three analysis notebooks (thin wrappers around the tested src/ code)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src.utils.config import load_config
cfg = load_config()
sns.set_theme(style="whitegrid")"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [
        nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells
    ]
    return n


eda = nb(
    [
        (
            "md",
            "# 01 - Exploratory Data Analysis\nRun `python -m src.pipeline --stages data features` first. "
            "All production logic lives in `src/`; this notebook only explores the outputs.",
        ),
        ("code", SETUP),
        (
            "code",
            "tx = pd.read_csv(Path(cfg['paths']['interim_dir'])/'transactions_clean.csv', parse_dates=['invoice_date'])\n"
            "table = pd.read_csv(Path(cfg['paths']['processed_dir'])/'customer_features.csv', index_col='customer_id')\n"
            "print(tx.shape, table.shape); tx.head()",
        ),
        ("md", "## Univariate summaries (recency, frequency, monetary)"),
        (
            "code",
            "table[['recency_days','frequency','monetary_total','monetary_avg','avg_basket_size']].describe().T",
        ),
        (
            "code",
            "fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))\n"
            "sns.histplot(table.recency_days, ax=ax[0]); sns.histplot(table.frequency.clip(upper=30), ax=ax[1])\n"
            "sns.histplot(np.log1p(table.monetary_total), ax=ax[2]); ax[2].set_xlabel('log1p(monetary_total)'); plt.show()",
        ),
        ("md", "## Bivariate: features vs churn"),
        (
            "code",
            "num = table.drop(columns=['country'])\n"
            "corr = num.corr()[['churn','clv_target']].drop(['churn','clv_target']).sort_values('churn', key=abs, ascending=False)\n"
            "corr.head(15)",
        ),
        ("code", "sns.boxplot(data=table, x='churn', y='recency_days'); plt.show()"),
        (
            "md",
            "## Multicollinearity (VIF)\nVIF_j = 1 / (1 - R^2_j) where R^2_j regresses feature j on all others. "
            "Tree models tolerate collinearity; it matters for the logistic-regression baseline.",
        ),
        (
            "code",
            "from sklearn.linear_model import LinearRegression\n"
            "from src.features.constants import FEATURE_COLUMNS\n"
            "X = table[FEATURE_COLUMNS]; X = X.loc[:, X.std() > 0]\n"
            "Xs = (X - X.mean())/X.std()\n"
            "vif = {c: 1/(1-LinearRegression().fit(Xs.drop(columns=c), Xs[c]).score(Xs.drop(columns=c), Xs[c])+1e-9) for c in Xs}\n"
            "pd.Series(vif).sort_values(ascending=False).head(10)",
        ),
        ("md", "## Country and seasonal distribution"),
        (
            "code",
            "print(tx[tx.customer_id.notna()].groupby('country').line_total.sum().sort_values(ascending=False).head(8))\n"
            "tx.set_index('invoice_date').line_total.resample('MS').sum().plot(title='Monthly net revenue'); plt.show()",
        ),
        (
            "md",
            "## Hypotheses for the modeling stage\n"
            "1. Recency relative to a customer's usual purchase gap (`recency_ratio`) predicts churn better than raw recency.\n"
            "2. A falling 12-month order-frequency slope (`freq_trend` < 0) precedes churn.\n"
            "3. High return rate is associated with higher churn.\n"
            "4. Seasonal (peak-month concentrated) shoppers churn more outside their peak season.\n"
            "5. Gradient-boosted trees will beat logistic regression by a modest AUC margin; ANN/LSTM will not beat trees at this sample size.",
        ),
    ]
)

fe = nb(
    [
        (
            "md",
            "# 02 - Feature Engineering\nFeatures are built by `src.features.builder` with strict point-in-time discipline "
            "(only data before the cutoff). Leakage is unit-tested in `tests/test_features.py`.",
        ),
        (
            "code",
            SETUP + "\nfrom src.features.builder import build_customer_features, build_labels\n"
            "from src.features.constants import FEATURE_COLUMNS, FRIENDLY_NAMES",
        ),
        (
            "code",
            "tx = pd.read_csv(Path(cfg['paths']['interim_dir'])/'transactions_clean.csv', parse_dates=['invoice_date'])\n"
            "cutoff = cfg['features']['cutoff_date']\n"
            "feats = build_customer_features(tx, cutoff)\n"
            "labels = build_labels(tx, feats.index, cutoff, cfg['features']['churn_horizon_days'])\n"
            "print(feats.shape, 'churn rate', labels.churn.mean().round(3))",
        ),
        ("md", "## Feature justification"),
        (
            "code",
            "pd.DataFrame({'feature': list(FRIENDLY_NAMES), 'meaning': list(FRIENDLY_NAMES.values())})",
        ),
        (
            "md",
            "## Leakage check\nChanging the cutoff must change features; adding post-cutoff rows must not.",
        ),
        (
            "code",
            "future = tx[tx.invoice_date >= cutoff]\n"
            "again = build_customer_features(pd.concat([tx[tx.invoice_date < cutoff]]), cutoff)\n"
            "pd.testing.assert_frame_equal(feats, again.loc[feats.index]); print('no leakage: OK')",
        ),
        (
            "code",
            "feats.join(labels).groupby('churn')[['recency_days','frequency','recency_ratio','freq_trend','return_rate']].mean()",
        ),
    ]
)

models = nb(
    [
        (
            "md",
            "# 03 - Model Experiments\nResults are read from the experiment log produced by `python -m src.pipeline --stages train` "
            "- tables are regenerated from logs, never re-typed.",
        ),
        ("code", SETUP + "\nfrom src.utils.runlog import read_log"),
        (
            "code",
            "log = read_log(cfg['paths']['artifacts_dir'])\n"
            "test = log[(log.split=='test') & (log.task=='churn')].sort_values(['roc_auc','recall'], ascending=False)\n"
            "test[['model','roc_auc','recall','precision','f1','accuracy','threshold','train_seconds']]",
        ),
        (
            "code",
            "cv = log[(log.split=='cv_train')][['model','roc_auc','roc_auc_std']].sort_values('roc_auc', ascending=False); cv",
        ),
        ("code", "log[(log.task=='clv') & (log.split=='test')].dropna(axis=1, how='all')"),
        (
            "code",
            "from IPython.display import Image, display\n"
            "for f in ['loss_ann','loss_lstm','loss_autoencoder']:\n"
            "    display(Image(str(Path(cfg['paths']['docs_dir'])/'figures'/f'{f}.png')))",
        ),
        (
            "code",
            "pd.read_csv(Path(cfg['paths']['artifacts_dir'])/'segment_profiles.csv').round(1)",
        ),
        (
            "code",
            "display(Image(str(Path(cfg['paths']['docs_dir'])/'figures'/'shap_summary.png')))",
        ),
    ]
)

for name, book in [
    ("01_eda", eda),
    ("02_feature_engineering", fe),
    ("03_model_experiments", models),
]:
    nbf.write(book, OUT / f"{name}.ipynb")
    print("wrote", name)
