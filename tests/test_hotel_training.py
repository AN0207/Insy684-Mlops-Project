import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from hotel_data import load_bookings, prepare_bookings, validate_target
from hotel_models import BookingFeatureEngineer, QuantileCapper, cancellation_probability


class HotelTrainingTests(unittest.TestCase):
    def test_input_csv_must_have_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bookings.csv"
            path.write_text("hotel,lead_time\nResort Hotel,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing target column"):
                load_bookings(path)

    def test_rejects_missing_and_invalid_labels(self):
        for labels, message in (([1, None], "missing"), ([0, 2], "only 0 and 1")):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, message):
                validate_target(pd.DataFrame({"is_canceled": labels}))

    def test_cleaning_and_date_cutoffs_preserve_same_day_bookings(self):
        def booking(key, month, day, adults=1, rate=80):
            return {
                "key": key, "arrival_date_year": 2017, "arrival_date_month": month,
                "arrival_date_day_of_month": day, "adults": adults, "children": 0,
                "babies": 0, "adr": rate, "is_canceled": 0,
            }

        last_train = booking("train", "January", 5)
        bookings = pd.DataFrame([
            booking("test-1", "May", 5), booking("last-valid", "May", 4),
            last_train, booking("first-valid", "January", 6), booking("test-2", "May", 5),
            last_train, booking("no-guests", "May", 5, adults=0),
            booking("bad-rate", "January", 5, rate=-1),
        ])
        train, valid, test = prepare_bookings(bookings)
        self.assertEqual(train["key"].tolist(), ["train"])
        self.assertEqual(valid["key"].tolist(), ["first-valid", "last-valid"])
        self.assertEqual(test["key"].tolist(), ["test-1", "test-2"])

    def test_feature_engineering_ignores_information_after_booking(self):
        bookings = pd.DataFrame([{
            "hotel": "Resort Hotel", "arrival_date_year": 2017, "arrival_date_month": "May",
            "arrival_date_day_of_month": 5, "lead_time": 1, "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2, "adults": 2, "children": np.nan, "babies": 0,
            "meal": "BB", "country": "PRT", "market_segment": "Direct", "agent": None,
            "company": None, "previous_cancellations": 1, "previous_bookings_not_canceled": 3,
            "adr": 80, "reservation_status": "Canceled", "is_canceled": 1,
        }])
        engineer = BookingFeatureEngineer()
        features = engineer.transform(bookings)
        changed = bookings.assign(reservation_status="Check-Out", is_canceled=0)
        pd.testing.assert_frame_equal(features, engineer.transform(changed))
        self.assertNotIn("reservation_status", features)
        self.assertNotIn("is_canceled", features)
        self.assertEqual(features.loc[0, "total_nights"], 3)
        self.assertEqual(features.loc[0, "historical_cancel_rate"], 0.25)

    def test_outlier_cap_stays_fixed_on_unseen_bookings(self):
        capper = QuantileCapper(upper_quantile=0.75).fit([[0], [4], [8], [12]])
        np.testing.assert_allclose(capper.transform([[1], [1000]]), [[1], [9]])

    def test_ensemble_averages_cancellation_probabilities(self):
        features = np.zeros((4, 1))
        tree = DummyClassifier(strategy="prior").fit(features, [0, 0, 0, 1])
        mlp = DummyClassifier(strategy="prior").fit(features, [0, 0, 1, 1])
        np.testing.assert_allclose(cancellation_probability(tree, mlp, features), [0.375] * 4)
