import numpy as np
import pandas as pd
import unittest
from .config import FEATURES, CATEGORICAL, GROUPS
from .preprocessing import make_preprocessor, model_frame, transform, feature_columns

class TestPreprocessing(unittest.TestCase):

    def test_models(self):

        df = pd.DataFrame({c: [1., 2., np.nan] for c in FEATURES if c not in CATEGORICAL})

        for c in CATEGORICAL: 
            df[c] = ['a', 'b', 'unseen']

        df['weeks_since_last_drop'] = [150., np.nan, 10.]
        df['y_h4'] = [0, 1, 0]

        for model in ('logistic_regression', 'random_forest', 'xgboost'):
            frame = model_frame(df, model)
            p = make_preprocessor(model)

            p.fit(frame.iloc[:2])
            x = transform(p, frame.iloc[2:])

            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape[1], len(p.get_feature_names_out()))
            self.assertNotIn('y_h4', frame)
            self.assertEqual(df.weeks_since_last_drop.iloc[0], 150.)

            if model != 'xgboost':
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(frame.weeks_since_last_drop.iloc[0], 104.)
            else: self.assertTrue(np.isnan(x).any())

        self.assertNotIn('price', feature_columns('logistic_regression'))
        self.assertFalse(set(GROUPS['drop_history']) & set(feature_columns('xgboost', 'drop_history')))

if __name__ == '__main__': 
    unittest.main()
