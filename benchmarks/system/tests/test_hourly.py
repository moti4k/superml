import unittest

import numpy as np
from ml_system import hourly


class HourlyTest(unittest.TestCase):
    def test_alignment(self):
        x = np.arange(336.)[None,:]
        local, day, scale = hourly.design(x, False)
        full, day2, scale2 = hourly.design(x, True)
        np.testing.assert_array_equal(day[0], np.tile(np.arange(312.,336.), 2))
        np.testing.assert_array_equal(full[:, :local.shape[1]], local)
        np.testing.assert_allclose(full[:,local.shape[1]]*scale[0,0]+day[0],np.arange(168.,216.),atol=1e-4)
        np.testing.assert_array_equal(scale,scale2)
        np.testing.assert_array_equal(day,day2)
        other = x.copy()
        other[:, :168] *= 3.
        np.testing.assert_array_equal(local, hourly.design(other, False)[0])
        with self.assertRaises(ValueError):
            hourly.design(x[:,:-1],True)

    def test_prefix_independence(self):
        x = np.random.default_rng(42).normal(size=(6,336))
        y = x[:,:48]
        models = {k:hourly.fit(x,y,k=='week',42) for k in ('local','week')}
        b = dict(models=models,selected='blend')
        np.testing.assert_array_equal(hourly.forecast(b,x)[:1],hourly.forecast(b,x[:1]))
