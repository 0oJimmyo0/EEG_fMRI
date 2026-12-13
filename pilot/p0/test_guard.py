import unittest

from guard import folds, require_scans, roles


def fixture():
    people = [f"sub{i:02d}" for i in range(22)]
    scans = {p: [f"{p}-scan01"] for p in people}
    scans["sub06"] += ["sub06-scan02"]
    scans["sub08"] += ["sub08-scan02"]
    scans["sub07"] += ["sub07-scan02"]
    scans["sub15"] += ["sub15-scan02"]
    scans["sub17"] += ["sub17-scan02"]
    scans["sub18"] += ["sub18-scan02"]
    scans["sub19"] += ["sub19-scan02"]
    train_people = set(people[:12])
    dev_people = set(people[12:17])
    return {
        "train": [s for p in people if p in train_people for s in scans[p]],
        "dev": [s for p in people if p in dev_people for s in scans[p]],
        "test": [s for p in people if p not in train_people | dev_people for s in scans[p]],
    }


class GuardTests(unittest.TestCase):
    def test_full_partition_and_group_folds(self):
        split = fixture()
        allowed = roles(split)
        selected = folds(split)
        self.assertEqual(sum(len(x[1]) for x in selected), 15)
        self.assertEqual([len({s.split('-', 1)[0] for s in x[1]}) for x in selected], [3] * 4)
        with self.assertRaises(ValueError):
            require_scans([split["test"][0]], "train", allowed)
        with self.assertRaises(ValueError):
            require_scans([split["dev"][0]], "train", allowed)

    def test_duplicate_and_wrong_role_rejected(self):
        allowed = roles(fixture())
        with self.assertRaises(ValueError):
            require_scans(["sub00-scan01", "sub00-scan01"], "train", allowed)
        with self.assertRaises(ValueError):
            require_scans(["sub00-scan01"], "dev", allowed)

    def test_overlapping_participants_rejected(self):
        split = fixture()
        split["dev"].append(split["train"][0])
        with self.assertRaises(ValueError):
            roles(split)


if __name__ == "__main__":
    unittest.main()
