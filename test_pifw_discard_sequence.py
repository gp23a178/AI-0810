"""History semantics and backwards compatibility checks for the new profile."""
import copy
import unittest
from pifw_tehai_yosoku import SCHEMA, encode_observation, feature_names

class DiscardSequenceTests(unittest.TestCase):
    def setUp(self):
        self.observation = dict(schema=SCHEMA, observer=0, own_hand=list(range(1,14)),
            rivers=[[],[20,21],[],[]], meld_tiles=[[],[],[],[]], meld_counts=[0]*4,
            riichi=[0]*4, dora_indicators=[34], concealed_sizes=[13]*4)
        self.sequence = dict(self.observation, discard_history=[[],[20,-21],[],[]])

    def test_counts_are_unchanged(self):
        base, seats, remaining, sizes = encode_observation(self.observation, 'counts')
        extended, new_seats, new_remaining, new_sizes = encode_observation(self.sequence, 'discard_sequence')
        names = feature_names('discard_sequence')
        indices = [names.index(n) for n in feature_names('counts')]
        self.assertEqual(len(names),1230)
        self.assertEqual([[r[i] for i in indices] for r in extended],base)
        self.assertEqual((seats,remaining,sizes),(new_seats,new_remaining,new_sizes))
        self.assertEqual(extended[0][-35:],base[0][-35:])

    def test_order_and_tsumogiri_are_distinct(self):
        a,*_ = encode_observation(self.sequence,'discard_sequence')
        changed=copy.deepcopy(self.sequence)
        changed['discard_history'][1]=[-21,20]
        b,*_ = encode_observation(changed,'discard_sequence')
        self.assertNotEqual(a[0],b[0])
        self.assertEqual(a[1:],b[1:])
        changed['discard_history'][1]=[20,21]
        c,*_ = encode_observation(changed,'discard_sequence')
        names=feature_names('discard_sequence')
        self.assertEqual(a[0][names.index('target_discard2_tsumogiri')],1)
        self.assertEqual(c[0][names.index('target_discard2_tsumogiri')],0)

    def test_missing_or_invalid_history_rejected(self):
        with self.assertRaises(ValueError): encode_observation(self.observation,'discard_sequence')
        for history in ([[0]], [[35]], [[True]], [[1]*25]):
            invalid=dict(self.sequence,discard_history=history+[[],[],[]])
            with self.assertRaises(ValueError): encode_observation(invalid,'discard_sequence')

    def test_called_discard_is_history_not_duplicate_visible_tile(self):
        obs=copy.deepcopy(self.sequence)
        obs['discard_history'][1].append(22)
        a,_,remaining,_=encode_observation(obs,'discard_sequence')
        _,_,before,_=encode_observation(self.sequence,'discard_sequence')
        self.assertEqual(remaining,before)
        self.assertEqual(a[0][feature_names('discard_sequence').index('target_discard3_tile_22')],1)

if __name__ == '__main__': unittest.main()
