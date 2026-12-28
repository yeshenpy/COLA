"""Regression checks for the corrected version. No training or network access."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from environments.ant_v5 import AntEnv
from environments.half_cheetah_v5 import HalfCheetahEnv as Half5
from environments.new_half_cheetah import HalfCheetahEnv as Half2
from utils import select_target_q


class TargetSelection(unittest.TestCase):
    def test_mixed_critics_in_one_batch(self):
        q1 = torch.tensor([[2., 3.], [8., 11.], [4., 6.]])
        q2 = torch.tensor([[4., 5.], [4., 6.], [9., 10.]])
        actual = select_target_q(q1, q2, torch.full_like(q1, 0.5))
        expected = torch.stack([q1[0], q2[1], q1[2]])
        self.assertTrue(torch.equal(actual, expected))

    def test_distinct_weights_and_tie(self):
        q1 = torch.tensor([[1., 4.]]).repeat(3, 1)
        q2 = torch.tensor([[4., 1.]]).repeat(3, 1)
        weight = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])
        expected = torch.stack([q1[0], q2[1], q2[2]])
        self.assertTrue(torch.equal(select_target_q(q1, q2, weight), expected))

    def test_matches_per_row_reference(self):
        rng = np.random.RandomState(17)
        for d in (2, 3, 4, 5):
            for size in (1, 7, 256):
                q1, q2 = torch.tensor(rng.randn(2, size, d))
                w = torch.tensor(rng.dirichlet(np.ones(d), size))
                expected = torch.stack([
                    x if x.dot(p) < y.dot(p) else y for x, y, p in zip(q1, q2, w)
                ])
                self.assertTrue(torch.equal(select_target_q(q1, q2, w), expected))


class TaskRewards(unittest.TestCase):
    def reward(self, cls, action, vx=2.0):
        # Set the kinematics explicitly so the test isolates the reward formula.
        pos = np.zeros(3)
        def advance(_action, _frames):
            pos[0] += 0.25 * vx
            pos[1] += 0.125
        env = SimpleNamespace(
            steps=0, dt=0.25, frame_skip=5, init_qpos=pos.copy(),
            sim=SimpleNamespace(data=SimpleNamespace(qpos=pos)),
            do_simulation=advance, get_body_com=lambda name: pos,
            _get_obs=lambda: pos.copy(), state_vector=lambda: pos.copy(),
        )
        _, reward, done, info = cls.step(env, action)
        self.assertFalse(done)
        np.testing.assert_array_equal(reward, info["obj"])
        return reward

    def test_halfcheetah_2d_unscaled_and_uncapped(self):
        for vx in (-2, 0, 6):
            reward = self.reward(Half2, np.ones(6) * 0.5, vx)
            np.testing.assert_allclose(reward, [vx + 1, 3.5])

    def test_halfcheetah_5d_each_actuator_charged_once(self):
        for i, effort_index in enumerate([3, 4, 4, 3, 2, 2]):
            expected = np.array([2., 3.5, 5., 5., 5.])
            expected[effort_index] -= 1.5
            np.testing.assert_allclose(self.reward(Half5, np.eye(6)[i]), expected)

    def test_ant_velocity_in_each_leg(self):
        for vx in (-2, 0, 3):
            for i, action in enumerate(np.eye(8)):
                expected = np.array([vx] + [4. + vx] * 4)
                expected[1 + i // 2] -= 2.
                np.testing.assert_allclose(self.reward(AntEnv, action, vx), expected)


if __name__ == "__main__":
    unittest.main()
