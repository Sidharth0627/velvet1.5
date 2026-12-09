import pandas as pd
import unittest
from .data import add_labels, split_masks

class LabelsTest(unittest.TestCase):

    def test_labels_and_boundary(self):

        df = pd.DataFrame({'product_id':['a']*5+['b']*5,'seller_id':['s']*10,
            'week_start':list(pd.date_range('2014-12-13',periods=5,freq='7D'))*2,
            'price':[10,10,9.7,9.2,9.4,20,19,20,20,20]})
        add_labels(df)

        self.assertEqual(df.loc[0,'y_h1'],0)
        self.assertEqual(df.loc[0,'y_h4'],1)
        self.assertEqual(df.loc[5,'y_h1'],1)
        self.assertTrue(pd.isna(df.loc[4,'y_h1']))
        self.assertFalse(split_masks(df,4)['train'].any())

    def test_gap(self):

        df = pd.DataFrame({'product_id':['a']*2,'seller_id':['s']*2,'week_start':pd.to_datetime(['2015-01-03','2015-01-17']),'price':[10,8]})
        add_labels(df)
        
        self.assertTrue(df.y_h1.isna().all())

if __name__ == '__main__':
    unittest.main()
