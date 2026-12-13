"""Training-only recorded-ron regression investigation; never opens final data."""
import sys
import xml.etree.ElementTree as ET
from common import OUT, read
import pifw_ron_arrow_audit as audit
import data

game = next(g for g in read(OUT/'datasets.json')['train'] if g['game_id'] == '2017022223gm-00a9-0000-c496c6f0')
root = ET.fromstring(audit.xml_bytes(game))
tags = list(root)
end = next(i for i, t in enumerate(tags) if t.tag == 'AGARI' and t.get('machi') == '26' and t.get('who') == '3')
start = max(j for j in range(end) if tags[j].tag == 'INIT')
for j in range(start, end+1):
    print(j, ET.tostring(tags[j], encoding='unicode')[:500])
original = audit.Oracle.legal
def debug(self, hands, contexts, candidates, discard_rinshan=False, chankan=False):
    result = original(self, hands, contexts, candidates, discard_rinshan, chankan)
    if 7 in candidates and len(hands[3]) == 7:
        print('DEBUG', audit.count34(hands[3]), contexts[3], 'temp', self.temp, 'perma', self.permanent_pass,
              'drew', self.drew, 'waits', audit.fast_waits(audit.count34(hands[3]), (4,)*34), 'out', result, flush=True)
    return result
original_offer = audit.Oracle.offer
def offer(self, hands, contexts, actor, tile, discard_rinshan=False, chankan=False):
    before = self.temp[3]
    waits = audit.fast_waits(audit.count34(hands[3]), (4,)*34)
    original_offer(self, hands, contexts, actor, tile, discard_rinshan, chankan)
    if self.temp[3] != before:
        print('TEMP_STARTED', actor, tile, 'waits', waits, 'discarded', contexts[3].discarded,
              'discard_furiten', bool(waits & contexts[3].discarded), flush=True)
audit.Oracle.offer = offer
data.extract(game, 128)
