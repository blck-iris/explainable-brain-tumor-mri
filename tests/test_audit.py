import unittest

from tools.audit_split import audit


class AuditTests(unittest.TestCase):
    def test_renamed_copy_and_conflicting_label(self):
        a = dict(sha256="a" * 64, label=0, path="no/sample.png")
        b = dict(sha256="b" * 64, label=1)
        c = dict(a, label=1, path="yes/copy.png")
        result = audit({"train": [a], "val": [b], "test": [c]})
        self.assertEqual(result["unique_files"], 2)
        self.assertEqual(result["duplicate_groups"], [
            dict(locations=["train[0]", "test[0]"], cross_partition=True, conflicting_labels=True)])
        self.assertNotIn("sample.png", str(result))

    def test_clean_and_invalid(self):
        data = {name: [dict(sha256=d * 64, label=0)]
                for name, d in zip(("train", "val", "test"), "abc")}
        self.assertEqual(audit(data)["duplicate_groups"], [])
        data["train"][0]["sha256"] = ""
        with self.assertRaises(ValueError):
            audit(data)
