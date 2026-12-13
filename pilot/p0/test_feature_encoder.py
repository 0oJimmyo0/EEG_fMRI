import unittest

from extract_cbramod_missing import require_token_encoder


class EncoderAPIRegressionTests(unittest.TestCase):
    def test_regression_wrapper_is_not_accepted_as_token_encoder(self):
        class Regressor:
            backbone = object()
            head = object()

        with self.assertRaisesRegex(TypeError, "official CBraMod encoder"):
            require_token_encoder(Regressor())

    def test_raw_encoder_is_passed_through(self):
        class CBraMod:
            pass

        encoder = CBraMod()
        self.assertIs(require_token_encoder(encoder), encoder)


if __name__ == "__main__":
    unittest.main()
