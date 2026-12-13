"""Inspect a training-only winner rejected by the independent label checker."""
import sys
from collections import Counter
import xml.etree.ElementTree as ET
from common import OUT, read
import data
import pifw_ron_arrow_audit as audit
from oracle import RecordedRonOracle

game_id = sys.argv[1]
seat = int(sys.argv[2]) if len(sys.argv) > 2 else 3
winning = sys.argv[3] if len(sys.argv) > 3 else '49'
game = next(g for g in read(OUT/'datasets.json')['train'] if g['game_id'] == game_id)
root = ET.fromstring(audit.xml_bytes(game)); tags = list(root)
event = next(t for t in tags if t.tag == 'AGARI' and t.get('who') == str(seat) and t.get('machi') == winning)
index = tags.index(event)
print('LAST EVENTS', [ET.tostring(t, encoding='unicode') for t in tags[index-22:index+1]])
raw = list(map(int, event.get('hai').split(','))); raw.remove(int(event.get('machi')))
expected = audit.count34(raw)
original_legal = RecordedRonOracle.legal
def legal(self, hands, contexts, candidates, discard_rinshan=False, chankan=False):
    result = original_legal(self, hands, contexts, candidates, discard_rinshan, chankan)
    if audit.count34(hands[seat]) == expected and int(winning)//4+1 in candidates:
        print('MATCH', 'candidate', candidates, 'context', contexts[seat], 'temp', self.temp, 'perma', self.permanent_pass,
              'drew', self.drew, 'rinshan', self.rinshan, 'discard_rinshan', discard_rinshan,
              'waits', audit.fast_waits(expected, (4,)*34), 'legal', result[seat], flush=True)
    return result
RecordedRonOracle.legal = legal
data.extract(game, 128)
