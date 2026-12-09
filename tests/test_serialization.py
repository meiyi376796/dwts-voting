import json
import unittest

import numpy as np

from dwts_voting.serialization import json_safe


class SerializationTests(unittest.TestCase):
    def test_numpy_and_nonfinite_values_are_strict_json_safe(self):
        value = {
            "integer": np.int64(2),
            "flag": np.bool_(True),
            "array": np.array([1.0, np.nan]),
            3: np.float64(-np.inf),
        }
        converted = json_safe(value)
        self.assertEqual(converted["integer"], 2)
        self.assertIs(converted["flag"], True)
        self.assertEqual(converted["array"][0], 1.0)
        self.assertIsNone(converted["array"][1])
        self.assertIsNone(converted["3"])
        json.dumps(converted, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
