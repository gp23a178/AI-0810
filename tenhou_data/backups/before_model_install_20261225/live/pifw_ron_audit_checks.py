"""Read-only input isolation and protocol checks, using old fixture games only."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import paifu_csv_henkan as converter
import pifw_ron_arrow_audit as audit
from pifw_tehai_yosoku import encode_observation, SCHEMA

data = audit.read(audit.OUT/'datasets.json')
excluded = set(audit.read(audit.OUT/'exclusions.json')['game_ids'])
development = {g['game_id'] for g in data['development']}
final = {g['game_id'] for g in data['final']}
assert len(development) == 100 and len(final) == 200
assert not development & final and not (development|final) & excluded
hashes = [g['xml_sha256'] for s in ('development', 'final') for g in data[s]]
assert len(hashes) == len(set(hashes))
assert not set(hashes) & set(audit.read(audit.OUT/'exclusions.json')['previous_payload_hashes'])

checks = 0
for game in data['oracle_old_games']:
    root = ET.fromstring(audit.xml_bytes(game))
    row = next(r for r in converter.snapshots(root, reference=True) if r['action'] == 1)
    observer = row['actor']
    oracle = audit.Oracle()
    request = audit.request_from_row(row, oracle, observer)
    alternate = copy.deepcopy(row)
    others = [p for p in range(4) if p != observer]
    a, b = others[:2]
    first = next(t for t in range(1, 38) if alternate[f'p{a}_hand_{t}'])
    second = next(t for t in range(1, 38) if t != first and alternate[f'p{b}_hand_{t}'])
    alternate[f'p{a}_hand_{first}'] -= 1
    alternate[f'p{a}_hand_{second}'] += 1
    alternate[f'p{b}_hand_{first}'] += 1
    alternate[f'p{b}_hand_{second}'] -= 1
    assert audit.request_from_row(alternate, oracle, observer) == request
    oracle.temp = [True]*4
    oracle.permanent_pass = [True]*4
    assert audit.request_from_row(row, oracle, observer) == request
    encode_observation(request['observation'], 'counts', SCHEMA)
    try:
        encode_observation(request['observation'] | {'opponent_hands': []}, 'counts', SCHEMA)
    except ValueError:
        pass
    else:
        raise AssertionError('Private field was accepted')
    checks += 1

audit.save(audit.OUT/'input_isolation_checks.json', {
    'old_fixture_games': checks, 'opponent_tile_swaps_do_not_change_inputs': True,
    'private_furiten_flags_do_not_change_inputs': True, 'private_fields_rejected_by_encoder': True,
    'development_games': len(development), 'final_games': len(final),
    'historical_ids_excluded': len(excluded), 'game_id_overlap': 0,
    'payload_hash_overlap': 0, 'frozen_source_model_match':
    audit.read(audit.OUT/'protocol.json')['source_hashes'] == audit.source_hashes(),
})
print('Passed input isolation, game independence and payload duplicate checks')

# Additional negative/positive oracle cases; all synthetic, no final game use.
from dataclasses import replace
from mahjong.tile import TilesConverter
from mahjong.meld import Meld
from pifw_danger import RonContext

def tiles(man='', pin='', sou='', honors=''):
    return tuple(TilesConverter.string_to_136_array(man=man, pin=pin, sou=sou, honors=honors))

empty = RonContext((), frozenset(), frozenset(), False, False, False, 27, 27, False, ())
o = audit.Oracle()
seven_pairs = tiles(man='1122', pin='3344', sou='5566', honors='1')
assert 28 in o.legal([seven_pairs]*4, [empty]*4, frozenset([28]))[0]
orphans = tiles(man='19', pin='19', sou='19', honors='1234567')
orphans_waits = frozenset([1, 9, 10, 18, 19, 27, 28, 29, 30, 31, 32, 33, 34])
assert o.legal([orphans]*4, [empty]*4, orphans_waits)[0] == orphans_waits
assert not o.legal([orphans]*4, [replace(empty, discarded=frozenset([1]))]*4, orphans_waits)[0]
four_melds = replace(empty, melds=((Meld.CHI, True, (1, 2, 3)),
                                  (Meld.CHI, True, (10, 11, 12)),
                                  (Meld.CHI, True, (19, 20, 21)),
                                  (Meld.PON, True, (34, 34, 34))))
single = tiles(honors='5')
assert 32 in o.legal([single]*4, [four_melds]*4, frozenset([32]))[0]
tanyao = tiles(man='345', pin='345', sou='2267')
open_tanyao = replace(empty, melds=((Meld.CHI, True, (2, 3, 4)),))
assert o.legal([tanyao]*4, [open_tanyao]*4, frozenset([23, 26]))[0] == {23, 26}
no_yaku = tiles(man='456', pin='789', sou='78', honors='55')
open_no_yaku = replace(empty, melds=((Meld.CHI, True, (1, 2, 3)),))
assert not o.legal([no_yaku]*4, [open_no_yaku]*4, frozenset([24, 27]))[0]
assert o.legal([no_yaku]*4, [open_no_yaku]*4, frozenset([24, 27]), chankan=True)[0] == {24, 27}
assert not o.legal([no_yaku]*4, [replace(open_no_yaku, discarded=frozenset([27]), houtei=True)]*4, frozenset([24]))[0]
audit.save(audit.OUT/'extra_rule_checks.json', {
    'seven_pairs': True, 'thirteen_orphans_and_furiten': True, 'four_melds_one_tile_wait': True,
    'open_tanyao': True, 'no_yaku_normal_ron_rejected': True, 'chankan_yaku': True,
    'no_yaku_other_wait_causes_discard_furiten': True,
})
print('Passed seven-pairs, kokushi, four melds, kuitan, chankan and multi-wait furiten cases')
