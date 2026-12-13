"""Training oracle correction, isolated from production and the prior audit.

Recorded regression: 2017022223gm-00a9-0000-c496c6f0. A discard-furiten
player cannot pass a ron opportunity. Adding temporary furiten for such an offer
incorrectly survives an off-turn call that changes the wait and removes river
furiten, and rejects a ron actually recorded by Tenhou.
"""
import pifw_ron_arrow_audit as audit

LABEL_VERSION = 4

class RecordedRonOracle(audit.Oracle):
    def __init__(self):
        super().__init__()
        self.normal_call = [False]*4

    def public_meld(self, row, previous):
        actor = row['actor']
        for slot in range(1, 5):
            prefix = f'p{actor}_meld{slot}'
            kind = row[f'{prefix}_type']
            if kind not in (1, 2) or row[f'{prefix}_from_rel'] != 3:
                continue
            keys = [f'{prefix}_type']+[f'{prefix}_tile{i}' for i in range(1, 5)]
            if previous is None or any(row[k] != previous[k] for k in keys):
                self.normal_call[actor] = True

    def on_discard(self, seat):
        # A chi/pon from kamicha takes one's normal next turn; its discard
        # clears temporary furiten. A pon from elsewhere does not. Regression:
        # 2016073119gm-00a9-0000-ee4da139 (kamicha chi followed by legal ron).
        if self.normal_call[seat] and self.temp[seat]:
            self.temp[seat] = False
            self.stats['normal_call_furiten_cleared'] += 1
        self.normal_call[seat] = False
        super().on_discard(seat)

    def legal(self, hands, contexts, candidates, discard_rinshan=False, chankan=False):
        # Rinshan tsumo cannot also be haitei, but a ron on the last discard
        # after a rinshan draw CAN be houtei. Recorded regression:
        # 2025082620gm-00a9-0000-17bdd4ee, yaku ID6 (houtei), no other yaku.
        return super().legal(hands, contexts, candidates, discard_rinshan=False, chankan=chankan)

    def offer(self, hands, contexts, actor, tile, discard_rinshan=False, chankan=False):
        legal = self.legal(hands, contexts, frozenset([tile]), discard_rinshan, chankan)
        self.last_offer = (actor, tile, legal)
        for seat, (hand, ctx) in enumerate(zip(hands, contexts)):
            if seat == actor:
                continue
            self.passed_public[seat].add(tile)
            if ctx.riichi:
                self.riichi_passed_public[seat].add(tile)
            waits = audit.fast_waits(audit.count34(hand), (4,)*34)
            if tile in waits and not waits & ctx.discarded:
                self.stats['shape_pass_offers'] += 1
                if tile not in legal[seat]:
                    self.stats['shape_pass_not_legal_ron'] += 1
                self.temp[seat] = True
                if ctx.riichi:
                    self.permanent_pass[seat] = True
            elif tile in waits:
                self.stats['river_furiten_offers_not_extra_pass'] += 1
