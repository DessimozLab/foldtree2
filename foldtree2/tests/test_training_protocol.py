"""Regression tests for the approved notebook held-out protocol."""

import unittest

import torch

from foldtree2.src.training.training_protocol import held_out_split


class TrainingProtocolTests(unittest.TestCase):
    def test_matches_notebook_without_changing_global_rng(self):
        dataset = range(20089)
        before = torch.random.get_rng_state().clone()
        training, validation = held_out_split(dataset)
        expected = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(7)).tolist()
        self.assertEqual(len(training), 18080)
        self.assertEqual(len(validation), 2009)
        self.assertEqual(validation.indices, expected[:2009])
        self.assertEqual(training.indices, expected[2009:])
        self.assertFalse(set(training.indices) & set(validation.indices))
        self.assertEqual(set(training.indices) | set(validation.indices), set(dataset))
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_small_split_and_invalid_inputs(self):
        self.assertEqual(len(held_out_split(range(15))[1]), 2)
        self.assertEqual(len(held_out_split(range(2))[1]), 1)
        for dataset, fraction in [(range(1), .1), (range(10), 0), (range(10), 1)]:
            with self.assertRaises(ValueError):
                held_out_split(dataset, fraction)

    def test_group_split_keeps_groups_together(self):
        # 100 structures: 20 families of 5 + 0 singletons; 10% val.
        group_ids = [i // 5 for i in range(100)]
        dataset = range(100)
        before = torch.random.get_rng_state().clone()
        training, validation = held_out_split(dataset, 0.1, seed=42, group_ids=group_ids)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        train_idx, val_idx = training.indices, validation.indices
        self.assertEqual(sorted(train_idx + val_idx), list(range(100)))
        # No family crosses the boundary.
        train_groups = {group_ids[i] for i in train_idx}
        val_groups = {group_ids[i] for i in val_idx}
        self.assertFalse(train_groups & val_groups)
        # Validation reaches the target count, overshooting by < one group.
        self.assertGreaterEqual(len(val_idx), 10)
        self.assertLess(len(val_idx), 10 + 5)
        # Deterministic for a fixed seed.
        t2, v2 = held_out_split(dataset, 0.1, seed=42, group_ids=group_ids)
        self.assertEqual(t2.indices, train_idx)
        self.assertEqual(v2.indices, val_idx)
        # A different seed gives a different split.
        _, v3 = held_out_split(dataset, 0.1, seed=7, group_ids=group_ids)
        self.assertNotEqual(v3.indices, val_idx)

    def test_group_split_none_labels_are_singletons(self):
        # 50 structures: indices 0-9 in family 1, rest singletons (None).
        group_ids = [1] * 10 + [None] * 40
        dataset = range(50)
        training, validation = held_out_split(dataset, 0.1, seed=42, group_ids=group_ids)
        train_idx, val_idx = training.indices, validation.indices
        self.assertEqual(sorted(train_idx + val_idx), list(range(50)))
        # Family 1 lives entirely on one side.
        side = 'val' if 0 in val_idx else 'train'
        for i in range(10):
            self.assertEqual((side == 'val') == (i in val_idx), True)
        # Singletons never share a side by group; each is independent, so the
        # only invariant is the partition plus the family-together rule above.

    def test_group_split_input_validation(self):
        with self.assertRaises(ValueError):
            held_out_split(range(10), 0.1, 42, group_ids=[1] * 9)
        with self.assertRaises(ValueError):
            held_out_split(range(1), 0.1, 42, group_ids=[1])


if __name__ == '__main__':
    unittest.main()
