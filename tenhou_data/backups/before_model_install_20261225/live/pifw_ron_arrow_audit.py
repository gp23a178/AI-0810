"""Offline-only, game-held-out audit of the deployed hand model's ron warnings.

Never writes production models or GUI/engine files. The oracle has private hands;
forecast() accepts only a public request, never the oracle or its state.
"""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'tenhou_data/experiments/ron_arrow_audit'
SEED = 2026120801
SAMPLES = 128
POINTS = 64
THRESHOLDS = [1/128, 2/128, 4/128, .05, .075, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1.]
MODEL_NAME = 'pifw_research_suit_base500_cal100'
ID_RE = re.compile(r'\d{10}gm-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{8}')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(maxsize=64)
def archive(path):
    return zipfile.ZipFile(path)


def xml_bytes(game):
    data = archive(game['source_zip']).read(game['member'])
    return gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data


def source_hashes():
    from pifw_tehai_yosoku import model_path
    names = ['pifw_tehai_yosoku.py', 'pifw_live.py', 'pifw_danger.py',
             'paifu_csv_henkan.py', 'pifw_ron_arrow_audit.py']
    files = [ROOT/n for n in names] + sorted(p for p in model_path(MODEL_NAME).rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files}


def prepare():
    import csv
    import pifw_moderu_seisei as training
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Protocol already frozen; refusing to replace it')
    used, evidence = set(), []
    for base in [ROOT/'tenhou_data/experiments', ROOT/'tenhou_data/models']:
        for p in base.rglob('*.json'):
            if OUT in p.parents:
                continue
            matches = set(ID_RE.findall(p.read_text(encoding='utf-8', errors='replace')))
            if matches:
                used.update(matches)
                evidence.append({'file': str(p.relative_to(ROOT)), 'ids': len(matches)})
    for p in (ROOT/'tenhou_data').rglob('*.done.json'):
        used.update(ID_RE.findall(p.read_text(encoding='utf-8', errors='replace')))
        used.update(ID_RE.findall(str(p)))
    directory = ROOT/'tenhou_data/converted/after'
    with (directory/'selected_players.csv').open(encoding='utf-8-sig', newline='') as f:
        players = list(csv.DictReader(f))
    # Validate the oracle using old data only. No final outcomes are opened here.
    with (directory/'logs_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    by_name = {p['player']: p for p in players}
    old_payloads, fixtures, seen = set(), [], set()
    for row in manifest:
        if row['game_id'] not in used or row['game_id'] in seen or row['source_player'] not in by_name:
            continue
        item = {**row, 'source_zip': str(ROOT/'tenhou_data/archives'/Path(by_name[row['source_player']]['zip_filename']).name)}
        try:
            payload = xml_bytes(item)
            root = ET.fromstring(payload)
            go = next(root.iter('GO'))
            if int(go.get('type')) & (16 | 4):
                continue
        except (ValueError, ET.ParseError, StopIteration, KeyError):
            continue
        old_payloads.add(digest(payload))
        if len(fixtures) < 20:
            fixtures.append(item)
        seen.add(row['game_id'])
    candidates = training.high_dan_games(directory, players, used, 340, SEED, per_player_limit=16)
    unique, hashes = [], set(old_payloads)
    for item in candidates:
        data = xml_bytes(item)
        root = ET.fromstring(data)
        go = int(next(root.iter('GO')).get('type'))
        h = digest(data)
        if h in hashes or go & (16 | 4):
            continue
        hashes.add(h)
        unique.append({**item, 'xml_sha256': h, 'go_type': go})
    random.Random(SEED+1).shuffle(unique)
    if len(unique) < 300:
        raise RuntimeError(f'Insufficient duplicate-free standard games: {len(unique)}')
    datasets = {'oracle_old_games': fixtures, 'development': unique[:100], 'final': unique[100:300]}
    save(OUT/'datasets.json', datasets)
    save(OUT/'exclusions.json', {'game_ids': sorted(used), 'evidence': evidence,
                                'previous_payload_hashes': sorted(old_payloads)})
    save(OUT/'protocol.json', {
        'version': 1, 'seed': SEED, 'model': MODEL_NAME, 'samples': SAMPLES,
        'games': {'development': 100, 'final': 200}, 'max_positions_per_game': POINTS,
        'observer': 'hash(seed, game_id) modulo four; one observer per game',
        'positions': 'uniform sample of own DRAW or chi/pon decision points, no outcome filtering',
        'candidates': 'unique legal discard tile types; riichi draw only; exclude kuikae',
        'positive': 'at least one opponent can legally ron this discard NOW, including yaku and all furiten',
        'score_families': ['joint_frequency', 'conditional_union', 'conditional_union_min8', 'conditional_union_min32'],
        'joint_frequency': 'number of physical joint hypothetical sets with >=1 legal ron / 128',
        'conditional_union': '1-prod(1-hit/trial), riichi trials restricted to tenpai; independence approximation',
        'support_gate': 'for min8/min32, riichi opponent contributions with fewer accepted trials are zero; all positions retained',
        'thresholds': THRESHOLDS, 'comparison': 'score >= threshold',
        'selection': 'development only: precision>=.8, warnings>=100, >=20 warning games; maximize recall, then precision, then threshold',
        'conservative_selection': 'same plus clustered bootstrap 95% precision lower bound >=.8',
        'fallback': 'if no qualifying policy, best precision among policies with >=100 warnings, diagnostic only',
        'uncertainty': '20000 whole-game cluster bootstrap draws; percentile 95% intervals; fixed sample size; no candidate independence assumption',
        'count_CI': 'counts resampled over equal-size game collections; actual observed counts remain exact',
        'final_use': 'only after development selection frozen; no threshold adjustment or extra games after results',
        'timing': 'public model inference + joint sampling + ron checks + aggregation; excludes XML/oracle/model load/other GUI estimates',
        'rules': 'Tenhou standard four player kuitan; no-yaku shape offers also trigger temporary furiten; clear on next own draw-turn discard, not off-turn call; riichi pass persists; called-away discards count',
        'rule_source': 'https://tenhou.net/man/#RULE', 'source_hashes': source_hashes(),
        'exclusions': len(used), 'prior_payloads_checked': len(old_payloads),
    })
    print(json.dumps({'prepared': 300, 'excluded_ids': len(used), 'prior_payloads': len(old_payloads)}, ensure_ascii=False), flush=True)


def count34(hand):
    counts = Counter(t//4 for t in hand)
    return tuple(counts.get(i, 0) for i in range(34))


@lru_cache(maxsize=32768)
def fast_waits(hand, upper):
    """Equivalent Agari prefilter, including seven-pairs and thirteen-orphans."""
    from mahjong.agari import Agari
    if sum(hand) % 3 != 1:
        return frozenset()
    totals = [sum(hand[0:9]), sum(hand[9:18]), sum(hand[18:27]), sum(hand[27:])]
    possible_groups = []
    for g in range(4):
        mods = [(n + int(i == g)) % 3 for i, n in enumerate(totals)]
        if sorted(mods) == [0, 0, 0, 2]:
            possible_groups.append(g)
    special = set()
    if sum(hand) == 13:
        if sum(n == 2 for n in hand) == 6 and sum(n == 1 for n in hand) == 1:
            special.update(i for i, n in enumerate(hand) if n == 1)
        terminals = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
        if sum(hand[i] for i in terminals) == 13 and sum(hand[i] > 0 for i in terminals) >= 12:
            special.update(terminals)
    candidates = [i for i, n in enumerate(hand) if n < upper[i] and (min(i//9, 3) in possible_groups or i in special)]
    counts = list(hand)
    waits = set()
    for i in candidates:
        counts[i] += 1
        if Agari.is_agari(counts):
            waits.add(i+1)
        counts[i] -= 1
    return frozenset(waits)


class Oracle:
    """Private, chronological truth engine. No private state enters requests."""
    def __init__(self):
        self.temp = [False]*4
        self.permanent_pass = [False]*4
        self.drew = [False]*4
        self.passed_public = [set() for _ in range(4)]
        self.riichi_passed_public = [set() for _ in range(4)]
        self.last_draw = [None]*4
        self.rinshan = [False]*4
        self.kan_pending = [False]*4
        self.last_offer = None
        self.stats = Counter()

    def contexts(self, request):
        from pifw_danger import contexts_from_public
        return contexts_from_public(request['observation'], request['public_context'])

    def legal(self, hands, contexts, candidates, discard_rinshan=False, chankan=False):
        from mahjong.hand_calculating.hand import HandCalculator
        from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
        from mahjong.meld import Meld
        result = []
        for seat, (hand, context) in enumerate(zip(hands, contexts)):
            counts = count34(hand)
            # Tenhou formal wait/furiten can include a fifth physical copy if
            # the concealed portion itself does not already contain four.
            waits = fast_waits(counts, (4,)*34)
            if (len(hand) + 3*len(context.melds) != 13 or self.temp[seat]
                    or self.permanent_pass[seat] or waits & context.discarded):
                result.append(set())
                continue
            all_tiles, melds, used = [], [], [0]*34
            def physical(tile):
                i = tile-1
                raw = 4*i + used[i]
                used[i] += 1
                return raw
            for tile, n in enumerate(counts, 1):
                all_tiles.extend(physical(tile) for _ in range(n))
            for kind, opened, tiles in context.melds:
                raw = [physical(t) for t in tiles]
                melds.append(Meld(kind, raw, opened=opened))
                all_tiles.extend(raw)
            allowed = set()
            for tile in waits & candidates:
                if used[tile-1] >= 4:
                    continue
                win = 4*(tile-1) + used[tile-1]
                cfg = HandConfig(is_riichi=context.riichi and not context.double_riichi,
                                 is_daburu_riichi=context.double_riichi,
                                 is_ippatsu=context.ippatsu, is_chankan=chankan,
                                 is_houtei=context.houtei and not discard_rinshan and not chankan,
                                 player_wind=context.player_wind, round_wind=context.round_wind,
                                 options=OptionalRules(has_open_tanyao=True))
                value = HandCalculator.estimate_hand_value(all_tiles+[win], win, melds=melds, config=cfg)
                if value.error is None:
                    allowed.add(tile)
            result.append(allowed)
        return result

    def offer(self, hands, contexts, actor, tile, discard_rinshan=False, chankan=False):
        legal = self.legal(hands, contexts, frozenset([tile]), discard_rinshan, chankan)
        self.last_offer = (actor, tile, legal)
        for seat, (hand, ctx) in enumerate(zip(hands, contexts)):
            if seat == actor:
                continue
            self.passed_public[seat].add(tile)
            if ctx.riichi:
                self.riichi_passed_public[seat].add(tile)
            if tile in fast_waits(count34(hand), (4,)*34):
                self.stats['shape_pass_offers'] += 1
                if tile not in legal[seat]:
                    self.stats['shape_pass_not_legal_ron'] += 1
                self.temp[seat] = True
                if ctx.riichi:
                    self.permanent_pass[seat] = True

    def on_discard(self, seat):
        if self.drew[seat]:
            self.temp[seat] = False
            self.stats['draw_turn_discards'] += 1
        elif self.temp[seat]:
            self.stats['offturn_call_furiten_preserved'] += 1
        self.drew[seat] = False
        self.last_draw[seat] = None


def request_from_row(row, oracle, observer):
    from pifw_danger_calibrate import MELD_FLAGS, RED_BASE, SCHEMA, tenhou_tiles
    # Own private tiles are allowed; opponent tiles are used ONLY to obtain
    # public concealed sizes (which are also derivable from draw/meld events).
    hands = [tenhou_tiles(lambda t, p=p: row[f'p{p}_hand_{t}']) for p in range(4)]
    rivers, histories, melds, flags = [], [], [], []
    for p in range(4):
        river, history, tiles, marks = [], [], [], []
        for n in range(1, 25):
            t = RED_BASE.get(abs(row[f'p{p}_disc_{n}']), abs(row[f'p{p}_disc_{n}']))
            if t:
                history.append(t)
                if not row[f'p{p}_disc_called_{n}']:
                    river.append(t)
        for slot in range(1, 5):
            prefix = f'p{p}_meld{slot}'
            kind = row[f'{prefix}_type']
            if kind:
                tag, length = MELD_FLAGS[kind]
                for n in range(1, length+1):
                    t = row[f'{prefix}_tile{n}']
                    tiles.append(RED_BASE.get(t, t))
                    marks.append(tag if n == 1 else 0)
        rivers.append(river)
        histories.append(history)
        melds.append(tiles)
        flags.append(marks)
    riichi = [row[f'p{p}_is_reach'] for p in range(4)]
    observation = dict(schema=SCHEMA, observer=observer, own_hand=hands[observer],
                       concealed_sizes=[len(h) for h in hands], rivers=rivers, meld_tiles=melds,
                       meld_counts=[row[f'p{p}_meld_count'] for p in range(4)], riichi=riichi,
                       dora_indicators=[RED_BASE.get(t, t) for n in range(1, 6) if (t := row[f'dora_{n}'])])
    bits = sum(riichi[p] << p for p in range(4))
    bits |= sum(row[f'p{p}_ippatsu'] << (4+p) for p in range(4))
    bits |= sum(row[f'p{p}_double_riichi'] << (8+p) for p in range(4))
    public = dict(meld_flags=flags, discard_history=histories,
                  passed=[sorted(a|b) for a, b in zip(oracle.passed_public, oracle.riichi_passed_public)],
                  riichi_bits=bits, dealer=row['oya'], round_wind=row['game_wind']-1,
                  wall_left=row['remain_tsumo'])
    return {'observation': observation, 'public_context': public}


def replay(game, validate=False):
    from paifu_csv_henkan import snapshots, decode_meld
    payload = xml_bytes(game)
    if 'xml_sha256' in game and digest(payload) != game['xml_sha256']:
        raise RuntimeError('Archive payload changed')
    root = ET.fromstring(payload)
    stream = iter(snapshots(root, reference=True))
    observer = int.from_bytes(hashlib.sha256(f'{SEED}:{game["game_id"]}'.encode()).digest()[:8], 'big') % 4
    oracle, positions, total = None, [], Counter()
    active, last_row = False, None
    forbidden = [set() for _ in range(4)]
    for e in root:
        tag, a = e.tag, e.attrib
        if tag == 'INIT':
            oracle = Oracle()
            active = True
            forbidden = [set() for _ in range(4)]
        elif tag in ('AGARI', 'RYUUKYOKU'):
            if tag == 'AGARI' and int(a['who']) != int(a['fromWho']):
                seat = int(a['who'])
                if oracle.last_offer:
                    source, tile, legal = oracle.last_offer
                    if tile not in legal[seat]:
                        raise AssertionError(f'Oracle rejects recorded ron: {game["game_id"]} {a} last_offer={oracle.last_offer}')
                    total['recorded_ron_verified'] += 1
            if active:
                total.update(oracle.stats)
            active = False
            continue
        elif not active:
            continue
        elif tag not in ('N', 'REACH', 'DORA') and not re.fullmatch(r'[TUVWDEFGtuvwdefg]\d+', tag):
            continue
        row = next(stream)
        actor = row['actor']
        if row['action'] == 1:
            raw = int(tag[1:])
            oracle.last_draw[actor] = raw//4+1
            oracle.drew[actor] = True
            oracle.rinshan[actor] = oracle.kan_pending[actor]
            oracle.kan_pending[actor] = False
            oracle.passed_public[actor].clear()
            forbidden[actor].clear()
        elif row['action'] == 2:
            tile = int(tag[1:])//4+1
            if tile in forbidden[actor]:
                raise AssertionError('Recorded discard violates kuikae restriction')
            was_rinshan = oracle.rinshan[actor]
            oracle.on_discard(actor)
            req = request_from_row(row, oracle, observer)
            # Reconstruct physical identities solely within the oracle.
            hands = []
            from pifw_danger_calibrate import tenhou_tiles
            for p in range(4):
                ts = tenhou_tiles(lambda t, p=p: row[f'p{p}_hand_{t}'])
                by_kind = Counter(ts)
                hands.append(tuple((t-1)*4+j for t, n in by_kind.items() for j in range(n)))
            oracle.offer(hands, oracle.contexts(req), actor, tile, was_rinshan)
            forbidden[actor].clear()
        elif row['action'] == 3:
            kind, tiles, called, source = decode_meld(int(a['m']), actor)
            if kind == 'kakan':
                req = request_from_row(last_row, oracle, observer)
                from pifw_danger_calibrate import tenhou_tiles
                hands = []
                for p in range(4):
                    by_kind = Counter(tenhou_tiles(lambda t, p=p: last_row[f'p{p}_hand_{t}']))
                    hands.append(tuple((t-1)*4+j for t, n in by_kind.items() for j in range(n)))
                oracle.offer(hands, oracle.contexts(req), actor, called//4+1, chankan=True)
            oracle.last_draw[actor] = None
            oracle.passed_public[actor].clear()
            if kind in ('ankan', 'daiminkan', 'kakan', 'minkan'):
                oracle.kan_pending[actor] = True
            if kind in ('chi', 'pon'):
                t = called//4+1
                forbidden[actor] = {t}
                if kind == 'chi':
                    kinds = sorted(set(x//4+1 for x in tiles))
                    if t == kinds[0] and t <= 27 and (t-1)%9 <= 5:
                        forbidden[actor].add(t+3)
                    if t == kinds[-1] and t <= 27 and (t-1)%9 >= 3:
                        forbidden[actor].add(t-3)
        if actor == observer and row['action'] in (1, 3):
            req = request_from_row(row, oracle, observer)
            obs = req['observation']
            if obs['concealed_sizes'][observer] + 3*obs['meld_counts'][observer] == 14:
                candidates = set(obs['own_hand']) - forbidden[observer]
                if obs['riichi'][observer]:
                    candidates &= {oracle.last_draw[observer]}
                if candidates:
                    from pifw_danger_calibrate import tenhou_tiles
                    hands = []
                    for p in range(4):
                        by_kind = Counter(tenhou_tiles(lambda t, p=p: row[f'p{p}_hand_{t}']))
                        hands.append(tuple((t-1)*4+j for t, n in by_kind.items() for j in range(n)))
                    legal = oracle.legal(hands, oracle.contexts(req), frozenset(candidates), oracle.rinshan[observer])
                    truth = sorted(set().union(*(legal[p] for p in range(4) if p != observer)))
                    positions.append({'request': req, 'candidates': sorted(candidates), 'truth': truth,
                                      'state_index': row['state_index'], 'action': row['action'],
                                      'riichi_threat': any(obs['riichi'][p] for p in range(4) if p != observer)})
        last_row = row
    # The entire chronological history was processed before outcome-blind sampling.
    chosen = random.Random(f'{SEED}:positions:{game["game_id"]}').sample(positions, min(POINTS, len(positions)))
    total.update({'eligible_positions': len(positions), 'selected_positions': len(chosen)})
    return sorted(chosen, key=lambda p: p['state_index']), dict(total)


def forecast(predictor, request, candidates):
    """No private hands, labels, furiten flags or future events accepted here."""
    import numpy as np
    from pifw_live import sample_hands
    from pifw_danger import allowed_ron, contexts_from_public
    start = time.perf_counter()
    prediction = predictor.predict(request['observation'], strategy='none')
    obs = request['observation']
    contexts = contexts_from_public(obs, request['public_context'])
    opponents = prediction['opponents']
    expected = np.asarray([p['expected_counts'] for p in opponents])
    sizes = [p['concealed_size'] for p in opponents]
    seed = int.from_bytes(hashlib.blake2b(json.dumps(obs, sort_keys=True).encode(), digest_size=8).digest(), 'big')
    rng = np.random.default_rng(seed)
    hits, trials = np.zeros((3, 34), dtype=int), np.zeros(3, dtype=int)
    joint = np.zeros(34, dtype=int)
    for _ in range(SAMPLES):
        hands, _ = sample_hands(expected, prediction['remaining'], sizes, rng)
        union = set()
        for i, player in enumerate(opponents):
            seat = player['seat']
            if sizes[i] + 3*obs['meld_counts'][seat] != 13:
                continue
            ctx = contexts[seat]
            hand = tuple(hands[i].tolist())
            waits = fast_waits(hand, ctx.upper)
            if not obs['riichi'][seat] or waits:
                trials[i] += 1
                if waits & candidates:
                    ron = allowed_ron(hand, ctx, candidates)
                    for tile in ron:
                        hits[i, tile-1] += 1
                    union.update(ron)
        for tile in union:
            joint[tile-1] += 1
    rates = np.divide(hits, trials[:, None], out=np.zeros((3, 34)), where=trials[:, None] > 0)
    scores = {'joint_frequency': joint / SAMPLES, 'conditional_union': 1-np.prod(1-rates, axis=0)}
    for minimum in (8, 32):
        gated = rates.copy()
        for i, player in enumerate(opponents):
            if obs['riichi'][player['seat']] and trials[i] < minimum:
                gated[i] = 0
        scores[f'conditional_union_min{minimum}'] = 1-np.prod(1-gated, axis=0)
    seconds = time.perf_counter()-start
    return ({k: [float(v[t-1]) for t in sorted(candidates)] for k, v in scores.items()},
            trials.tolist(), seconds)


def load_predictor():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from pifw_tehai_yosoku import HandPredictor, model_path
    return HandPredictor(model_path(MODEL_NAME))


def rules_test():
    import numpy as np
    from pifw_danger import RonContext, shape_waits
    from mahjong.meld import Meld
    # Property check of the speed prefilter against the original exhaustive scan.
    rng = np.random.default_rng(SEED)
    for _ in range(10000):
        n = int(rng.choice([1, 4, 7, 10, 13]))
        pool = rng.choice(136, size=n, replace=False)//4
        hand = tuple(np.bincount(pool, minlength=34).tolist())
        assert fast_waits(hand, (4,)*34) == shape_waits(hand, (4,)*34)
    from mahjong.tile import TilesConverter
    def hand(man='', pin='', sou='', honors=''):
        return tuple(TilesConverter.string_to_136_array(man=man, pin=pin, sou=sou, honors=honors))
    empty = RonContext((), frozenset(), frozenset(), False, False, False, 27, 27, False, ())
    oracle = Oracle()
    good = hand(man='123456', pin='123', sou='78', honors='55')
    contexts = [empty]*4
    # Yakuhai-less but closed pinfu-ish hand: riichi makes both waits legal.
    riichi = replace(empty, riichi=True)
    assert 24 in oracle.legal([good]*4, [riichi]*4, frozenset([24, 27]))[0]
    assert not oracle.legal([good]*4, [replace(riichi, discarded=frozenset([27]))]*4, frozenset([24]))[0]
    oracle.temp[0] = True
    assert not oracle.legal([good]*4, [riichi]*4, frozenset([24]))[0]
    oracle.on_discard(0)  # off-turn call discard does not clear
    assert oracle.temp[0]
    oracle.drew[0] = True
    oracle.on_discard(0)
    assert not oracle.temp[0]
    oracle.permanent_pass[0] = True
    oracle.temp[0] = True
    oracle.drew[0] = True
    oracle.on_discard(0)
    assert not oracle.legal([good]*4, [riichi]*4, frozenset([24]))[0]
    # Open chi + no yaku; a completed shape offer still causes temporary furiten.
    no_yaku = hand(man='456', pin='789', sou='78', honors='55')
    opened = replace(empty, melds=((Meld.CHI, True, (1, 2, 3)),))
    oracle = Oracle()
    assert 24 in fast_waits(count34(no_yaku), (4,)*34)
    assert not oracle.legal([no_yaku]*4, [opened]*4, frozenset([24]))[0]
    oracle.offer([no_yaku]*4, [opened]*4, 3, 24)
    assert oracle.temp[0]
    # River furiten tests all waits; red identity has no effect on ron legality.
    oracle = Oracle()
    assert oracle.legal([no_yaku]*4, [replace(opened, houtei=True)]*4, frozenset([24]))[0]
    assert not oracle.legal([no_yaku]*4, [replace(opened, houtei=True)]*4, frozenset([24]), True)[0]
    stats = Counter()
    for game in read(OUT/'datasets.json')['oracle_old_games']:
        _, counts = replay(game, validate=True)
        stats.update(counts)
    save(OUT/'oracle_validation.json', {'prefilter_random_cases': 10000, 'rules_assertions': 'passed',
                                       'old_games': 20, 'recorded_checks': dict(stats)})
    print(json.dumps(dict(stats)), flush=True)


def run(split, limit=None):
    protocol = read(OUT/'protocol.json')
    if protocol['source_hashes'] != source_hashes():
        raise RuntimeError('Frozen source/model differs')
    if not (OUT/'oracle_validation.json').exists():
        raise RuntimeError('Oracle not validated')
    if split == 'final' and not (OUT/'selection.json').exists():
        raise RuntimeError('Development selection must be frozen before final')
    predictor = load_predictor()
    games = read(OUT/'datasets.json')[split]
    warm = read(OUT/'datasets.json')['oracle_old_games'][0]
    positions, _ = replay(warm)
    start = time.perf_counter()
    for p in positions[:3]:
        forecast(predictor, p['request'], frozenset(p['candidates']))
    print(json.dumps({'warmup_seconds': time.perf_counter()-start}), flush=True)
    for i, game in enumerate(games[:limit] if limit else games):
        dest = OUT/'results'/split/(game['game_id']+'.json')
        if dest.exists():
            continue
        positions, counts = replay(game)
        records = []
        for p in positions:
            scores, trials, seconds = forecast(predictor, p['request'], frozenset(p['candidates']))
            records.append({k: p[k] for k in ('state_index', 'action', 'candidates', 'truth', 'riichi_threat')} |
                           {'scores': scores, 'trials': trials, 'seconds': seconds})
        save(dest, {'game_id': game['game_id'], 'source_player': game['source_player'],
                    'xml_sha256': game['xml_sha256'], 'counts': counts, 'records': records})
        print(json.dumps({'split': split, 'complete': i+1, 'games': len(games), 'positions': len(records),
                          'forecast_seconds': round(sum(r['seconds'] for r in records), 3)}), flush=True)


def analysis(split):
    import numpy as np
    games = read(OUT/'datasets.json')[split]
    paths = [OUT/'results'/split/(g['game_id']+'.json') for g in games]
    if not all(p.exists() for p in paths):
        raise RuntimeError(f'{split} not complete: {sum(p.exists() for p in paths)}/{len(paths)}')
    data = [read(p) for p in paths]
    n_games = len(data)
    rng = np.random.default_rng(SEED+130)
    # Whole-game resampling retains every within-game dependency.
    weights = rng.multinomial(n_games, [1/n_games]*n_games, size=20000).astype(float)
    def ci(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return [float(x) for x in np.percentile(values, [2.5, 97.5])] if len(values) else None
    def ratio(num, den):
        return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)
    def interval(value, boot):
        return {'value': float(value) if np.isfinite(value) else None, 'ci95': ci(boot)}
    time_vectors, all_seconds, support, counts = [], [], Counter(), Counter()
    score_bins = [0, 1/128, 2/128, 4/128, .05, .1, .2, .4, .6, .8, 1.000001]
    calibration = [[0, 0] for _ in range(len(score_bins)-1)]
    for g in data:
        seconds = [r['seconds'] for r in g['records']]
        time_vectors.append([sum(seconds), len(seconds)])
        all_seconds.extend(seconds)
        counts.update(g['counts'])
        for r in g['records']:
            support['positions'] += 1
            if r['riichi_threat']:
                support['riichi_threat_positions'] += 1
                # Opponent order is cyclic, so extract corresponding indices.
                # All trial values <128 are necessarily riichi conditional trials.
                relevant = [n for n in r['trials'] if n < SAMPLES]
                support['riichi_threat_with_any_under8'] += int(any(n < 8 for n in relevant))
                support['riichi_threat_with_any_zero'] += int(any(n == 0 for n in relevant))
            truth = set(r['truth'])
            for t, value in zip(r['candidates'], r['scores']['joint_frequency']):
                b = min(len(calibration)-1, max(0, int(np.searchsorted(score_bins, value, side='right')-1)))
                calibration[b][0] += 1
                calibration[b][1] += int(t in truth)
    times = np.asarray(time_vectors, dtype=float)
    boot_time = weights @ times
    timing = {'positions': len(all_seconds),
              'mean_seconds': interval(times[:, 0].sum()/times[:, 1].sum(), ratio(boot_time[:, 0], boot_time[:, 1])),
              'median_seconds': float(np.median(all_seconds)), 'p95_seconds': float(np.percentile(all_seconds, 95)),
              'min_seconds': min(all_seconds), 'max_seconds': max(all_seconds)}
    policies = []
    for family in read(OUT/'protocol.json')['score_families']:
        for threshold in THRESHOLDS:
            vectors = []
            for g in data:
                tp = fp = fn = tn = wp = positive_positions = candidate_count = 0
                for r in g['records']:
                    truth = set(r['truth'])
                    predicted = {tile for tile, score in zip(r['candidates'], r['scores'][family]) if score+1e-12 >= threshold}
                    tp += len(truth & predicted)
                    fp += len(predicted-truth)
                    fn += len(truth-predicted)
                    tn += len(set(r['candidates'])-truth-predicted)
                    wp += bool(predicted)
                    positive_positions += bool(truth)
                    candidate_count += len(r['candidates'])
                vectors.append([tp, fp, fn, tn, wp, len(g['records']), positive_positions, candidate_count])
            v = np.asarray(vectors, dtype=float)
            sums = v.sum(axis=0)
            boot = weights @ v
            tp, fp, fn, tn, wp, npos, pp, ncand = sums
            precision = tp/(tp+fp) if tp+fp else float('nan')
            recall = tp/(tp+fn) if tp+fn else float('nan')
            row = {'family': family, 'threshold': threshold,
                   'precision': interval(precision, ratio(boot[:, 0], boot[:, 0]+boot[:, 1])),
                   'recall': interval(recall, ratio(boot[:, 0], boot[:, 0]+boot[:, 2])),
                   'warning_position_fraction': interval(wp/npos, ratio(boot[:, 4], boot[:, 5])),
                   'warning_games': int(sum(v[:, 0]+v[:, 1] > 0)),
                   'true_positive_games': int(sum(v[:, 0] > 0)),
                   'positive_games': int(sum(v[:, 0]+v[:, 2] > 0))}
            for key, val, b in [('tp', tp, boot[:, 0]), ('fp', fp, boot[:, 1]), ('fn', fn, boot[:, 2]),
                                ('tn', tn, boot[:, 3]), ('warning_positions', wp, boot[:, 4]),
                                ('warnings', tp+fp, boot[:, 0]+boot[:, 1]),
                                ('actual_ron_candidates', tp+fn, boot[:, 0]+boot[:, 2])]:
                row[key] = {'count': int(val), 'ci95': ci(b)}
            row.update({'positions': int(npos), 'candidate_pairs': int(ncand), 'positive_positions': int(pp),
                        'target_point_pass': bool(tp+fp >= 100 and np.isfinite(precision) and precision >= .8),
                        'target_ci_pass': bool(tp+fp >= 100 and ci(ratio(boot[:, 0], boot[:, 0]+boot[:, 1])) is not None
                                              and ci(ratio(boot[:, 0], boot[:, 0]+boot[:, 1]))[0] >= .8)})
            policies.append(row)
    return {'split': split, 'games': n_games, 'timing': timing, 'support': dict(support),
            'replay_counts': dict(counts), 'calibration_bins': [
                {'low': score_bins[i], 'high_exclusive': score_bins[i+1], 'count': n, 'actual_ron': yes,
                 'empirical_rate': yes/n if n else None} for i, (n, yes) in enumerate(calibration)],
            'policies': policies}


def summarize():
    dev = analysis('development')
    save(OUT/'development_summary.json', dev)
    if not (OUT/'selection.json').exists():
        policies = dev['policies']
        def best(rows):
            return max(rows, key=lambda p: (p['recall']['value'], p['precision']['value'], p['threshold'])) if rows else None
        qualified = [p for p in policies if p['target_point_pass'] and p['warning_games'] >= 20]
        conservative = [p for p in qualified if p['target_ci_pass']]
        diagnostic = [p for p in policies if p['warnings']['count'] >= 100]
        fallback = max(diagnostic, key=lambda p: (p['precision']['value'], p['recall']['value'])) if diagnostic else None
        selection = {'selected': best(qualified), 'conservative_selected': best(conservative),
                     'diagnostic_fallback': fallback if not qualified else None,
                     'development_summary_sha256': digest((OUT/'development_summary.json').read_bytes()),
                     'protocol_sha256': digest((OUT/'protocol.json').read_bytes()),
                     'reason': 'development-only frozen choice; final may not alter policy'}
        save(OUT/'selection.json', selection)
        print(json.dumps({'selection': selection}, ensure_ascii=False), flush=True)
    datasets = read(OUT/'datasets.json')['final']
    if all((OUT/'results/final'/(g['game_id']+'.json')).exists() for g in datasets):
        final = analysis('final')
        selection = read(OUT/'selection.json')
        for name in ('selected', 'conservative_selected', 'diagnostic_fallback'):
            chosen = selection[name]
            final[name] = next((p for p in final['policies'] if chosen and p['family'] == chosen['family']
                                and p['threshold'] == chosen['threshold']), None)
        save(OUT/'final_summary.json', final)
        print(json.dumps({k: final[k] for k in ('games', 'timing', 'selected', 'conservative_selected', 'diagnostic_fallback')}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'rules-test', 'development', 'final', 'summarize'])
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'rules-test':
        rules_test()
    elif args.command == 'summarize':
        summarize()
    else:
        run(args.command, args.limit)


if __name__ == '__main__':
    main()
