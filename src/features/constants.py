"""Shared constants for feature engineering (also used by API schemas)."""

from __future__ import annotations

CATEGORIES = [
    "bags",
    "lighting",
    "cards_wrap",
    "kitchen",
    "candles_home",
    "toys_games",
    "christmas",
    "garden",
    "jewellery",
    "other",
]

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "christmas": ("CHRISTMAS", "XMAS", "SANTA", "ADVENT", "SNOW", "REINDEER"),
    "bags": ("BAG", "PURSE", "WALLET", "SHOPPER", "SATCHEL"),
    "lighting": ("LIGHT", "LAMP", "LANTERN", "BULB", "LED"),
    "cards_wrap": ("CARD", "WRAP", "RIBBON", "GIFT", "TAG", "PAPER"),
    "kitchen": ("MUG", "CUP", "TEA", "PLATE", "BOWL", "JAR", "SPOON", "CAKE", "KITCHEN"),
    "candles_home": ("CANDLE", "HOLDER", "FRAME", "CUSHION", "CLOCK", "MIRROR", "DOORMAT"),
    "toys_games": ("TOY", "GAME", "PUZZLE", "DOLL", "PLAYING", "BLOCK"),
    "garden": ("GARDEN", "PLANT", "FLOWER", "WATERING", "BIRD", "POT"),
    "jewellery": ("NECKLACE", "BRACELET", "EARRING", "RING", "BEAD", "JEWEL"),
}

TOP_COUNTRIES = ["United Kingdom", "Germany", "France", "EIRE", "Netherlands"]

BASE_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg",
    "clv_historical",
    "avg_basket_size",
    "tenure_days",
    "freq_trend",
    "gap_mean",
    "gap_var",
    "recency_ratio",
    "seasonal_concentration",
    "return_rate",
    "discount_sensitivity",
    "orders_last_90d",
    "spend_last_90d",
    "engagement_score",
]
CATEGORY_FEATURES = [f"cat_share_{c}" for c in CATEGORIES]
COUNTRY_FEATURES = [f"country_{c}" for c in [*TOP_COUNTRIES, "Other"]]
FEATURE_COLUMNS = BASE_FEATURES + CATEGORY_FEATURES + COUNTRY_FEATURES

# Spending-pattern subset used by the anomaly-detection autoencoder
SPEND_FEATURES = [
    "frequency",
    "monetary_total",
    "monetary_avg",
    "avg_basket_size",
    "return_rate",
    "discount_sensitivity",
    "gap_mean",
    "orders_last_90d",
    "spend_last_90d",
]

FRIENDLY_NAMES = {
    "recency_days": "days since last purchase",
    "frequency": "number of orders",
    "monetary_total": "total spend",
    "monetary_avg": "average order value",
    "clv_historical": "historical net value",
    "avg_basket_size": "average basket size",
    "tenure_days": "customer tenure",
    "freq_trend": "recent change in order frequency",
    "gap_mean": "average days between orders",
    "gap_var": "irregularity of ordering",
    "recency_ratio": "time since last order relative to usual rhythm",
    "seasonal_concentration": "seasonal buying concentration",
    "return_rate": "return rate",
    "discount_sensitivity": "reliance on discounted items",
    "orders_last_90d": "orders in the last 90 days",
    "spend_last_90d": "spend in the last 90 days",
    "engagement_score": "overall engagement score",
}
