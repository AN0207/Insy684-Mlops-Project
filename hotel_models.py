"""Original hotel booking ensemble used in the INSY 684 training flow."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

MONTH_NAMES = (
    "January February March April May June July August September October November December"
).split()
MONTH_NUM = {name: number for number, name in enumerate(MONTH_NAMES, 1)}
RANDOM_STATE = 67


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, booking-time feature construction; safe within CV folds."""
    LEAKY_OR_POST_BOOKING = [
        "reservation_status", "reservation_status_date", "assigned_room_type",
        "booking_changes", "days_in_waiting_list",
        "required_car_parking_spaces", "total_of_special_requests",
    ]

    def __init__(self, drop_deposit_type=False):
        self.drop_deposit_type = drop_deposit_type

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = X.copy()
        month_number = d["arrival_date_month"].map(MONTH_NUM)
        arrival = pd.to_datetime({
            "year": d["arrival_date_year"], "month": month_number,
            "day": d["arrival_date_day_of_month"]
        }, errors="raise")

        # Missing values whose interpretation is established in the EDA.
        d["children"] = d["children"].fillna(0)
        d["country"] = d["country"].fillna("UNKNOWN")
        d["meal"] = d["meal"].replace("Undefined", "SC")
        d["market_segment"] = d["market_segment"].replace("Undefined", "UNKNOWN")
        d["agent"] = d["agent"].map(
            lambda value: "NO_AGENT" if pd.isna(value) else str(int(value))
        )
        d["has_agent"] = (d["agent"] != "NO_AGENT").astype(int)
        d["has_company"] = d["company"].notna().astype(int)

        # Customer and stay aggregates.
        d["total_nights"] = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]
        d["zero_night_stay"] = (d["total_nights"] == 0).astype(int)
        d["weekend_ratio"] = d["stays_in_weekend_nights"] / d["total_nights"].replace(0, np.nan)
        d["total_guests"] = d["adults"] + d["children"] + d["babies"]
        d["is_family"] = ((d["children"] + d["babies"]) > 0).astype(int)
        d["has_babies"] = (d["babies"] > 0).astype(int)
        d["adr_per_guest"] = d["adr"] / d["total_guests"].replace(0, np.nan)

        # Historical behaviour (assumed to reflect *prior* bookings at prediction time).
        d["history_count"] = (d["previous_cancellations"]
                              + d["previous_bookings_not_canceled"])
        d["has_history"] = (d["history_count"] > 0).astype(int)
        d["historical_cancel_rate"] = (
            d["previous_cancellations"] / d["history_count"].replace(0, np.nan)
        ).fillna(0)

        # Nonlinearity: bucket lead time, log-transform large positive quantities.
        d["lead_time_bucket"] = pd.cut(
            d["lead_time"], bins=[-np.inf, 7, 30, 90, 180, 365, np.inf],
            labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
        ).astype(str)
        d["lead_time_log"] = np.log1p(d["lead_time"].clip(lower=0))
        d["adr_log"] = np.log1p(d["adr"].clip(lower=0))
        d["total_nights_log"] = np.log1p(d["total_nights"].clip(lower=0))

        # Travel market and interactions.
        d["is_domestic"] = (d["country"] == "PRT").astype(int)
        d["hotel_market_segment"] = (d["hotel"].astype(str) + " | "
                                     + d["market_segment"].astype(str))
        d["long_lead_group"] = ((d["lead_time"] > 180)
                                & (d["market_segment"] == "Groups")).astype(int)

        # Cyclic calendar features. Month and week number are not used as independent raw fields.
        d["arrival_dayofweek"] = arrival.dt.dayofweek.astype(str)
        d["is_weekend_arrival"] = (arrival.dt.dayofweek >= 5).astype(int)
        d["month_sin"] = np.sin(2 * np.pi * month_number / 12)
        d["month_cos"] = np.cos(2 * np.pi * month_number / 12)

        drop_cols = self.LEAKY_OR_POST_BOOKING + [
            "is_canceled", "company", "distribution_channel",
            "arrival_date_year", "arrival_date_month", "arrival_date_week_number",
            "arrival_date_day_of_month",
        ]
        if self.drop_deposit_type:
            drop_cols.append("deposit_type")
        d = d.drop(columns=drop_cols, errors="ignore")
        numeric = d.select_dtypes(include="number").columns
        d.loc[:, numeric] = d.loc[:, numeric].replace([np.inf, -np.inf], np.nan)
        return d


class QuantileCapper(BaseEstimator, TransformerMixin):
    """Upper-tail winsorization; learns limits only when fit() is called."""
    def __init__(self, upper_quantile=0.995):
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        self.upper_bounds_ = np.nanquantile(array, self.upper_quantile, axis=0)
        self.n_features_in_ = array.shape[1]
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


class FineTuneStayValueEngineer(BookingFeatureEngineer):
    def transform(self, X):
        features = super().transform(X)

        features["estimated_stay_value"] = (
            features["adr"] * features["total_nights"]
        )

        return features


def to_dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def build_preparation(train_features, *, tree_version):
    # Infer column types from the training partition using the original column order.
    base_features = BookingFeatureEngineer().transform(train_features)
    numeric = base_features.select_dtypes(include="number").columns.tolist()
    categorical = base_features.select_dtypes(exclude="number").columns.tolist()
    capped = [
        "adr", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "babies", "previous_cancellations", "previous_bookings_not_canceled",
        "history_count", "total_nights", "total_guests", "adr_per_guest",
    ]
    other = [column for column in numeric if column not in capped]
    engineer = BookingFeatureEngineer()

    # Extra Trees V2 replaces the domestic indicator with capped estimated stay value.
    if tree_version:
        other.remove("is_domestic")
        capped.append("estimated_stay_value")
        engineer = FineTuneStayValueEngineer()

    clipped_numeric = Pipeline([
        ("cap", QuantileCapper(upper_quantile=0.995)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    other_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)),
    ])
    columns = ColumnTransformer([
        ("capped_num", clipped_numeric, capped),
        ("other_num", other_numeric, other),
        ("categorical", categories, categorical),
    ])
    return Pipeline([("feature_engineering", engineer), ("preprocessing", columns)])


def fit_ensemble(train, valid):
    """Refit the two frozen configurations on the original development period."""
    train_features = train.drop(columns="is_canceled")
    development = pd.concat([train, valid], ignore_index=True)
    features = development.drop(columns="is_canceled")
    target = development["is_canceled"].astype(int)
    tree = Pipeline([
        ("prepare", build_preparation(train_features, tree_version=True)),
        ("model", ExtraTreesClassifier(
            n_estimators=90, max_depth=18, min_samples_leaf=4,
            max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])
    mlp = Pipeline([
        ("prepare", build_preparation(train_features, tree_version=False)),
        ("to_dense", FunctionTransformer(to_dense, accept_sparse=True)),
        ("model", MLPClassifier(
            hidden_layer_sizes=(48,), alpha=0.01142030649919016, learning_rate_init=0.001,
            max_iter=90, early_stopping=True, random_state=RANDOM_STATE,
        )),
    ])
    with threadpool_limits(limits=2):
        tree.fit(features, target)
        mlp.fit(features, target)
    return tree, mlp


def cancellation_probability(tree, mlp, bookings):
    """Average the two probabilities of cancellation in their original 50/50 weights."""
    return (tree.predict_proba(bookings)[:, 1] + mlp.predict_proba(bookings)[:, 1]) / 2
