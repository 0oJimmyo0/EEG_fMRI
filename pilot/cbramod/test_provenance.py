"""A ridge search must be separately declared from the supervised recipe."""
import unittest


def validate_grid(addendum, used):
    if addendum.get('grid') != list(used):
        raise ValueError('Ridge grid is absent or differs from the sealed declaration')


class Provenance(unittest.TestCase):
    def test_missing_or_changed_grid_rejected(self):
        used = (0.1, 1., 10.)
        with self.assertRaises(ValueError):
            validate_grid({'hyperparameter_grid': 'none'}, used)
        with self.assertRaises(ValueError):
            validate_grid({'grid': [0.1, 1.]}, used)
        validate_grid({'grid': [0.1, 1., 10.]}, used)


if __name__ == '__main__':
    unittest.main()
