"""Unit checks for T5 microbatch gradient accumulation."""

import math
import unittest

import torch

from train_text_t5_only_ocr import accumulation_window_size, is_optimizer_step


class GradientAccumulationTests(unittest.TestCase):
    def test_complete_and_partial_windows_have_the_right_divisor(self):
        sizes = [accumulation_window_size(index, 10, 4) for index in range(10)]
        self.assertEqual(sizes, [4] * 8 + [2] * 2)
        updates = [index for index in range(10) if is_optimizer_step(index, 10, 4)]
        self.assertEqual(updates, [3, 7, 9])
        self.assertEqual(len(updates), math.ceil(10 / 4))

    def test_accumulated_gradient_averages_the_short_final_window(self):
        parameter = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        gradients = [1.0, 2.0, 3.0, 4.0, 5.0]
        optimizer.zero_grad(set_to_none=True)
        for index, coefficient in enumerate(gradients):
            loss = parameter * coefficient
            (loss / accumulation_window_size(index, len(gradients), 3)).backward()
            if is_optimizer_step(index, len(gradients), 3):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        # Two updates: mean(1,2,3) + mean(4,5) = 2 + 4.5.
        self.assertAlmostEqual(parameter.item(), -6.5)


if __name__ == '__main__':
    unittest.main()
