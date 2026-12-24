import unittest

from pifw_progress import progress_display


class ProgressDisplayTests(unittest.TestCase):
    def test_requested_picture_captions(self):
        results = [progress_display(), progress_display([4]), progress_display([3]),
                   progress_display([2]), progress_display([1]), progress_display([0]),
                   progress_display(riichi=True)]
        self.assertEqual([r['progress_short'] for r in results], [
            '予測不能', '四向聴以上', '三向聴', '二向聴', 'イーシャンテン',
            'テンパイの可能性', 'テンパイの可能性'])

    def test_all_six_pictures_have_distinct_meanings(self):
        self.assertEqual(progress_display()['progress_stage'], 1)
        for distance, stage in ((5, 2), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6)):
            result = progress_display([distance] * 16)
            self.assertEqual(result['progress_stage'], stage)
            self.assertEqual(result['progress_shanten'], distance)
            self.assertFalse(result['progress_evaluated'])
        self.assertEqual(progress_display(riichi=True)['progress_stage'], 6)

    def test_unknown_is_one_stage_and_does_not_override_public_riichi(self):
        for values in ([], [-1], [0, -1], [float('nan')]):
            self.assertEqual(progress_display(values)['progress_stage'], 1)
        self.assertEqual(progress_display([0], unavailable=True)['progress_stage'], 1)
        self.assertEqual(progress_display([-1], riichi=True, unavailable=True)['progress_stage'], 6)

    def test_boundary_does_not_round_toward_more_advanced_shape(self):
        result = progress_display([0] * 8 + [1] * 8)
        self.assertEqual(result['progress_stage'], 5)
        self.assertNotIn('turn_estimate', result)


if __name__ == '__main__':
    unittest.main()
