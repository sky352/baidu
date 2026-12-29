import unittest

from data_selection.prepare_human_review_uct import manual_label, stratified_split


def row(index: int, group: str, label: str):
    return {
        "样本编号": f"QOR-{index:04d}",
        "样本类型": group,
        "人工标注": label,
        "人工最终标签（0/1）": "",
        "原始业务标签": label,
    }


class PrepareHumanReviewUCTTest(unittest.TestCase):
    def test_final_label_takes_precedence(self):
        sample = row(1, "a", "0")
        sample["人工最终标签（0/1）"] = "1"
        self.assertEqual(manual_label(sample), "1")

    def test_split_is_exact_reproducible_and_disjoint(self):
        rows = [row(i, "a" if i % 2 else "b", "1" if i % 3 else "0") for i in range(800)]
        train_a, dev_a = stratified_split(rows, dev_size=240, seed=42)
        train_b, dev_b = stratified_split(list(reversed(rows)), dev_size=240, seed=42)
        self.assertEqual(len(train_a), 560)
        self.assertEqual(len(dev_a), 240)
        self.assertEqual(
            [item["样本编号"] for item in train_a],
            [item["样本编号"] for item in train_b],
        )
        self.assertEqual(
            [item["样本编号"] for item in dev_a],
            [item["样本编号"] for item in dev_b],
        )
        self.assertFalse(
            {item["样本编号"] for item in train_a}
            & {item["样本编号"] for item in dev_a}
        )


if __name__ == "__main__":
    unittest.main()
