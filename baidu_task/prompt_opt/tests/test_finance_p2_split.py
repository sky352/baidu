import unittest

from data_selection.split_finance_p2_validation import (
    partition_label_conflicts,
    sample_text,
    split_rows,
)


def row(text, label):
    return {
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": label},
        ]
    }


class FinanceP2SplitTest(unittest.TestCase):
    def test_split_is_reproducible_stratified_and_group_safe(self):
        rows = [row("negative-%d" % i, "0") for i in range(8)]
        rows += [row("positive-%d" % i, "1") for i in range(4)]
        rows += [row("duplicate", "0"), row("duplicate", "0")]

        first_dev, first_holdout = split_rows(rows, dev_ratio=0.5, seed=42)
        second_dev, second_holdout = split_rows(rows, dev_ratio=0.5, seed=42)

        self.assertEqual(first_dev, second_dev)
        self.assertEqual(first_holdout, second_holdout)
        self.assertFalse({sample_text(x) for x in first_dev} & {sample_text(x) for x in first_holdout})
        self.assertEqual(len(first_dev) + len(first_holdout), len(rows))
        self.assertTrue(any(x["messages"][-1]["content"] == "1" for x in first_dev))
        self.assertTrue(any(x["messages"][-1]["content"] == "1" for x in first_holdout))

    def test_conflicting_duplicate_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            split_rows([row("same", "0"), row("same", "1")], dev_ratio=0.5, seed=42)

    def test_conflicting_duplicate_labels_can_be_quarantined(self):
        clean, conflicts = partition_label_conflicts(
            [row("same", "0"), row("same", "1"), row("usable", "0")]
        )
        self.assertEqual([sample_text(x) for x in clean], ["usable"])
        self.assertEqual(len(conflicts), 2)


if __name__ == "__main__":
    unittest.main()
