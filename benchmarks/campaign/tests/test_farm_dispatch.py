import unittest

from ml_system.campaign.farm_dispatch import joint_assignment


class JointAssignmentTests(unittest.TestCase):
    def test_conflicting_greedy_first_choices(self):
        options = [
            (20, 0, (0, 0), "WATER"),
            (19, 0, (1, 0), "HARVEST"),
            (18, 1, (0, 0), "WATER"),
            (-1, 1, (1, 0), "HARVEST"),
        ]
        self.assertEqual(joint_assignment(options), [options[1], options[2]])

    def test_skip_negative_jobs_and_use_best_command_per_tile(self):
        options = [
            (-2, 0, (0, 0), "HARVEST"),
            (1, 3, (0, 0), "HARVEST"),
            (2, 3, (0, 0), "WATER"),
        ]
        self.assertEqual(joint_assignment(options), [options[-1]])
