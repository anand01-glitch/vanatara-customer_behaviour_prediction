"""Synthetic generator that mimics the Online Retail II schema.

Used automatically when the real UCI dataset is unavailable (offline machines, CI, tests).
The generator reproduces the messy characteristics described in PRD section 5.3: missing
customer IDs, cancellations (invoice prefix 'C'), zero prices, administrative stock codes
and exact duplicate rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.constants import CATEGORIES

_WORDS = {
    "bags": ["JUMBO BAG", "SHOPPER BAG", "PURSE", "WALLET"],
    "lighting": ["LIGHT CHAIN", "LANTERN", "LAMP SHADE", "LED BULB"],
    "cards_wrap": ["GREETING CARD", "WRAP PAPER", "GIFT TAG", "RIBBON"],
    "kitchen": ["TEA CUP", "MUG", "CAKE PLATE", "STORAGE JAR"],
    "candles_home": ["CANDLE HOLDER", "PICTURE FRAME", "CUSHION COVER", "CLOCK"],
    "toys_games": ["PUZZLE", "TOY BLOCK", "PLAYING CARDS", "DOLL"],
    "christmas": ["CHRISTMAS DECORATION", "XMAS STAR", "SANTA FIGURE", "ADVENT CALENDAR"],
    "garden": ["GARDEN POT", "WATERING CAN", "BIRD FEEDER", "PLANT MARKER"],
    "jewellery": ["NECKLACE", "BRACELET", "EARRINGS", "BEAD SET"],
    "other": ["VINTAGE TIN", "METAL SIGN", "NOTEBOOK", "KEY RING"],
}
_COUNTRIES = [
    "United Kingdom",
    "Germany",
    "France",
    "EIRE",
    "Netherlands",
    "Spain",
    "Belgium",
    "Australia",
]
_COUNTRY_P = [0.84, 0.045, 0.04, 0.03, 0.015, 0.01, 0.01, 0.01]


def generate_transactions(
    n_customers: int = 3000, start: str = "2009-12-01", end: str = "2011-12-09", seed: int = 42
) -> pd.DataFrame:
    """Return a raw transaction frame with the same columns as Online Retail II."""
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    span = (t1 - t0).days

    # product catalogue
    n_sku = 500
    sku_cat = rng.choice(
        len(CATEGORIES), n_sku, p=[0.1, 0.1, 0.12, 0.14, 0.12, 0.08, 0.12, 0.08, 0.08, 0.06]
    )
    sku_price = np.round(np.exp(rng.normal(1.0, 0.7, n_sku)).clip(0.2, 60), 2)
    sku_code = [f"{rng.integers(10000, 99999)}{chr(65 + i % 5)}" for i in range(n_sku)]
    sku_desc = [f"{rng.choice(_WORDS[CATEGORIES[c]])} {i % 17}" for i, c in enumerate(sku_cat)]
    by_cat = {c: np.where(sku_cat == i)[0] for i, c in enumerate(CATEGORIES)}

    rows: list[tuple] = []
    inv_no = 489000
    for cid in range(12346, 12346 + n_customers):
        country = rng.choice(_COUNTRIES, p=_COUNTRY_P)
        rate = float(np.exp(rng.normal(-0.7, 0.7)))  # orders per 30 days
        first = t0 + pd.Timedelta(days=float(rng.beta(1.0, 1.3) * span * 0.97))
        life = float(rng.exponential(1700 / (0.5 + rate)))  # days until the customer lapses
        stop = first + pd.Timedelta(days=life)
        cat_w = rng.dirichlet(np.ones(len(CATEGORIES)) * 0.4)
        wholesale = rng.random() < 0.12
        qty_scale = rng.choice([1, 3, 6, 12], p=[0.45, 0.3, 0.15, 0.1]) * (4 if wholesale else 1)
        line_mu = np.exp(rng.normal(1.4, 0.5))
        disc_prone = rng.random() < 0.35
        ret_p = float(rng.beta(1, 14))

        t = first
        orders = []
        while t < min(stop, t1):
            orders.append(t)
            month = t.month
            seas = 1.8 if month in (10, 11) else 1.0
            fade = 1.0
            days_left = (stop - t).days
            if days_left < 75:
                fade = 0.35 + 0.65 * days_left / 75  # gradual disengagement
            mean_gap = 30 / (rate * seas * fade + 1e-6)
            gap = rng.gamma(3.0, mean_gap / 3.0)  # fairly regular purchase rhythm
            t = t + pd.Timedelta(days=max(gap, 0.3))
        for ot in orders:
            inv_no += 1
            ot = ot + pd.Timedelta(hours=float(rng.uniform(8, 17)))
            n_lines = 1 + rng.poisson(line_mu)
            inv = str(inv_no)
            cust_known = rng.random() > 0.01
            for _ in range(n_lines):
                c = CATEGORIES[rng.choice(len(CATEGORIES), p=cat_w)]
                sku = int(rng.choice(by_cat[c])) if len(by_cat[c]) else int(rng.integers(n_sku))
                qty = int(rng.geometric(0.35) * qty_scale)
                price = sku_price[sku] * (0.8 if disc_prone and rng.random() < 0.5 else 1.0)
                rows.append(
                    (
                        inv,
                        sku_code[sku],
                        sku_desc[sku],
                        qty,
                        ot,
                        round(price, 2),
                        cid if cust_known else np.nan,
                        country,
                    )
                )
            if rng.random() < 0.03:  # admin line
                rows.append((inv, "POST", "POSTAGE", 1, ot, 18.0, cid, country))
            if rng.random() < ret_p:  # return invoice a few days later
                inv_no += 1
                rt = ot + pd.Timedelta(days=int(rng.integers(1, 12)))
                sku = int(rng.integers(n_sku))
                rows.append(
                    (
                        f"C{inv_no}",
                        sku_code[sku],
                        sku_desc[sku],
                        -int(rng.geometric(0.4) * qty_scale),
                        rt,
                        sku_price[sku],
                        cid,
                        country,
                    )
                )

    df = pd.DataFrame(
        rows,
        columns=[
            "invoice",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "price",
            "customer_id",
            "country",
        ],
    )
    # extra guests without customer id (guest checkouts)
    guest = df.sample(frac=0.15, random_state=seed).copy()
    guest["customer_id"] = np.nan
    guest["invoice"] = "9" + guest["invoice"].str.lstrip("C")
    # data quality problems
    zero = df.sample(n=max(5, len(df) // 4000), random_state=seed + 1).index
    df.loc[zero, "price"] = 0.0
    dups = df.sample(frac=0.003, random_state=seed + 2)
    df = pd.concat([df, guest, dups], ignore_index=True)
    return df.sort_values("invoice_date").reset_index(drop=True)
