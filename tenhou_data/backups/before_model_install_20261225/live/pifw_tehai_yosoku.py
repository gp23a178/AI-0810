"""PIFWの公開局面を入力し、他家3人の伏せ牌を推定する。"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from moderu_jikko import allocate_hands

PRE_DISCARD_SCHEMA = 'pifw-mahjong-observation-v1'
SCHEMA = 'pifw-mahjong-observation-v2'
TILE_IDS = range(1, 35)
DISPLAY_THRESHOLD = 0.35
FEATURE_PROFILES = ('counts', 'recent', 'discard_sequence')
HISTORY_SLOTS = 24
MODELS_DIR = Path(__file__).resolve().parent / 'tenhou_data/models'
MSE_BASELINE = 'pifw_mse_baseline'
MSE_BASELINE_SOURCE = 'pifw_02'


def model_path(name):
    if not name or Path(name).name != name or name in ('.', '..') or chr(92) in name:
        raise ValueError('モデル名にはフォルダを含めないでください')
    if name == 'pifw_research_suit_base500_cal100':
        return Path(__file__).resolve().parent / 'tenhou_data/experiments/candidate_suite500/models/calibrated/suit'
    path = MODELS_DIR / name
    if path.is_dir():
        return path
    grouped_name = MSE_BASELINE if name == MSE_BASELINE_SOURCE else name
    if name == MSE_BASELINE_SOURCE and (MODELS_DIR / grouped_name).is_dir():
        return MODELS_DIR / grouped_name
    for group in sorted(MODELS_DIR.glob('[0-9]*_games')):
        grouped = group / grouped_name
        if grouped.is_dir():
            return grouped
    return MODELS_DIR / MSE_BASELINE_SOURCE if name == MSE_BASELINE else path


DEFAULT_MODEL_NAME = 'pifw_research_suit_base500_cal100'
DEFAULT_MODEL = model_path(DEFAULT_MODEL_NAME)


def feature_names(profile, schema=SCHEMA):
    if schema not in (PRE_DISCARD_SCHEMA, SCHEMA):
        raise ValueError(f'未対応の公開局面スキーマ: {schema}')
    if profile not in FEATURE_PROFILES:
        raise ValueError(f'未対応の特徴量セット: {profile}')
    names = [f'{group}_{tile}' for group in ('own', 'dora') for tile in TILE_IDS]
    for seat in range(4):
        names.extend(f'seat{seat}_{group}_{tile}' for group in ('river', 'meld') for tile in TILE_IDS)
        names.extend((f'seat{seat}_meld_count', f'seat{seat}_riichi'))
        if schema == SCHEMA:
            names.append(f'seat{seat}_concealed_size')
        if profile == 'recent':
            names.extend(f'seat{seat}_last{back}_{tile}' for back in range(1, 4) for tile in TILE_IDS)
    if profile == 'discard_sequence':
        for turn in range(1, HISTORY_SLOTS + 1):
            names.extend(f'target_discard{turn}_tile_{tile}' for tile in TILE_IDS)
            names.append(f'target_discard{turn}_tsumogiri')
    names.extend(f'target_relative_{seat}' for seat in range(1, 4))
    names.extend(f'remaining_{tile}' for tile in TILE_IDS)
    return names + ['target_concealed_size']


def tile_counts(tiles):
    if not isinstance(tiles, list):
        raise ValueError('牌列は牌IDの配列で指定してください')
    counts = [0] * 34
    for tile in tiles:
        if type(tile) is not int or tile not in TILE_IDS:
            raise ValueError(f'牌IDは1〜34です: {tile!r}')
        counts[tile - 1] += 1
    return counts


def encode_observation(observation, profile, feature_schema=None):
    """他家の手牌の牌種や山を受け取らず、入力と配分制約を作る。"""
    fields = {'schema', 'observer', 'own_hand', 'rivers', 'meld_tiles', 'meld_counts', 'riichi', 'dora_indicators'}
    schema = observation.get('schema') if isinstance(observation, dict) else None
    if schema not in (PRE_DISCARD_SCHEMA, SCHEMA):
        raise ValueError('公開局面JSONのスキーマが一致しません')
    if schema == SCHEMA:
        fields.add('concealed_sizes')
    if profile == 'discard_sequence':
        fields.add('discard_history')
    if set(observation) != fields:
        raise ValueError('公開局面JSONの項目が一致しません')
    feature_schema = feature_schema or schema
    if profile not in FEATURE_PROFILES:
        raise ValueError(f'未対応の特徴量セット: {profile}')
    observer = observation['observer']
    if type(observer) is not int or observer not in range(4):
        raise ValueError('観測席は0〜3です')
    rivers, melds = observation['rivers'], observation['meld_tiles']
    meld_counts, riichi = observation['meld_counts'], observation['riichi']
    if any(not isinstance(values, list) or len(values) != 4 for values in (rivers, melds, meld_counts, riichi)):
        raise ValueError('河・副露・立直は4席分を指定してください')
    if any(type(count) is not int or count not in range(5) for count in meld_counts):
        raise ValueError('副露数は0〜4です')
    if any(type(flag) is not int or flag not in (0, 1) for flag in riichi):
        raise ValueError('立直は0か1です')
    own = tile_counts(observation['own_hand'])
    dora = tile_counts(observation['dora_indicators'])
    pre_discard_sizes = [13 - 3 * count + int(seat == observer)
                         for seat, count in enumerate(meld_counts)]
    concealed = observation['concealed_sizes'] if schema == SCHEMA else pre_discard_sizes
    if (not isinstance(concealed, list) or len(concealed) != 4
            or any(type(size) is not int for size in concealed)
            or concealed[observer] != sum(own)):
        raise ValueError('伏せ牌の枚数が自分の手牌または座席数と一致しません')
    effective = [size + 3 * melds for size, melds in zip(concealed, meld_counts)]
    if any(size not in (13, 14) for size in effective) or effective.count(14) > 1:
        raise ValueError('副露を面子に換算した手牌は各席13枚または14枚です')
    if feature_schema == PRE_DISCARD_SCHEMA and concealed != pre_discard_sizes:
        raise ValueError('旧モデルは自分のツモ後または鳴き後の打牌前だけ予測できます')
    if not 1 <= sum(dora) <= 5:
        raise ValueError('公開ドラ表示牌は1〜5枚です')

    river_counts = [tile_counts(river) for river in rivers]
    open_counts = [tile_counts(meld) for meld in melds]
    if any(not 3 * count <= sum(tiles) <= 4 * count for tiles, count in zip(open_counts, meld_counts)):
        raise ValueError('副露数と副露の現物枚数が一致しません')
    remaining = [4 - sum(counts) for counts in zip(own, dora, *river_counts, *open_counts)]
    if min(remaining) < 0:
        raise ValueError('同種の可視牌が4枚を超えています。鳴かれた牌の二重計上を確認してください')

    histories = observation.get('discard_history')
    if profile == 'discard_sequence':
        if (not isinstance(histories, list) or len(histories) != 4
                or any(not isinstance(h, list) or len(h) > HISTORY_SLOTS for h in histories)
                or any(type(t) is not int or abs(t) not in TILE_IDS for h in histories for t in h)):
            raise ValueError('discard_history requires four chronological signed tile lists; negative means tsumogiri')

    common = own + dora
    for offset in range(4):
        seat = (observer + offset) % 4
        common += river_counts[seat] + open_counts[seat] + [meld_counts[seat], riichi[seat]]
        if feature_schema == SCHEMA:
            common.append(concealed[seat])
        if profile == 'recent':
            recent = rivers[seat][-3:][::-1]
            for index in range(3):
                tile = recent[index] if index < len(recent) else 0
                common.extend(int(tile == kind) for kind in TILE_IDS)
    seats = [(observer + offset) % 4 for offset in range(1, 4)]
    sizes = [concealed[seat] for seat in seats]
    if sum(sizes) > sum(remaining):
        raise ValueError('見えていない牌が3人分の伏せ牌を満たしません')
    rows = []
    for target, size in enumerate(sizes):
        history_features = []
        if profile == 'discard_sequence':
            history = histories[seats[target]]
            for turn in range(HISTORY_SLOTS):
                tile = history[turn] if turn < len(history) else 0
                history_features.extend(int(abs(tile) == kind) for kind in TILE_IDS)
                history_features.append(int(tile < 0))
        rows.append(common + history_features + [int(index == target) for index in range(3)] + remaining + [size])
    return rows, seats, remaining, sizes


def displayed_tile_counts(assigned, expected):
    return [int(count) if value >= DISPLAY_THRESHOLD else 0 for count, value in zip(assigned, expected)]


def assign_hands(expected, remaining, sizes, strategy, seed=None):
    """予測とは独立に、整数の仮手牌と未割当の牌を作る。"""
    import numpy as np
    import random

    if strategy in ('joint', 'proportional'):
        scores = expected
        if strategy == 'proportional':
            scores = np.asarray(sizes)[:, None] * np.asarray(remaining)[None, :] / sum(remaining)
        counts = allocate_hands(scores, remaining, sizes)
    elif strategy == 'uniform':
        pool = [tile for tile, count in enumerate(remaining) for _ in range(count)]
        random.Random(seed).shuffle(pool)
        counts = np.zeros((3, 34), dtype=np.int32)
        start = 0
        for i, size in enumerate(sizes):
            counts[i] = np.bincount(pool[start:start + size], minlength=34)
            start += size
    else:
        raise ValueError(f'未対応の配分方法: {strategy}')
    unassigned = np.asarray(remaining, dtype=np.int32) - counts.sum(axis=0)
    if (unassigned < 0).any() or not np.array_equal(counts.sum(axis=1), sizes):
        raise RuntimeError('配分結果が枚数制約を満たしません')
    return counts, unassigned


def discard_pattern_features(rows, names):
    """Per-tile signals for target discards, open melds, and discard progress."""
    import numpy as np

    target = names.index('target_relative_1')
    river_start = np.array([names.index(f'seat{i}_river_1') for i in range(1, 4)])
    meld_start = np.array([names.index(f'seat{i}_meld_1') for i in range(1, 4)])
    tile = np.arange(34)
    distance = abs(tile[:, None] - tile[None, :])
    suit = np.minimum(tile // 9, 3)
    same_suit = suit[:, None] == suit[None, :]
    neighbors = (same_suit & (tile[:, None] < 27) & (distance >= 1) & (distance <= 2)).astype(np.float32)

    by_row = np.arange(len(rows))[:, None]
    seat = rows[:, target:target + 3].argmax(axis=1)
    river = rows[by_row, river_start[seat, None] + tile].astype(np.float32)
    meld = rows[by_row, meld_start[seat, None] + tile].astype(np.float32)
    total = river.sum(axis=1, keepdims=True)
    meld_total = meld.sum(axis=1, keepdims=True)
    phase = np.minimum(total, 15) / 15
    river_bias = (river @ same_suit) / np.maximum(total, 1) - (total > 0) * .25
    meld_bias = (meld @ same_suit) / np.maximum(meld_total, 1) - (meld_total > 0) * .25
    remaining = rows[:, -35:-1] / 4
    signals = np.stack([river.clip(0, 2) / 2, (river @ neighbors).clip(0, 4) / 4,
                        river_bias, meld_bias, river_bias * phase, meld_bias * phase], axis=-1)
    return (signals * remaining[:, :, None]).astype(np.float32)


class HandPredictor:
    """SavedModelを一度読み込み、複数の対局局面で再利用する。"""

    def __init__(self, model_dir):
        import tensorflow as tf

        if not model_dir.is_dir() and model_dir.parent.resolve() == MODELS_DIR:
            model_dir = model_path(model_dir.name)
        self.manifest = json.loads((model_dir / 'model.json').read_text(encoding='utf-8'))
        self.profile = self.manifest['feature_profile']
        self.schema = self.manifest['observation_schema']
        # The suit candidate and its context calibration use only the first 390
        # public counts features. The 45 history slots are unused by this recipe.
        # Adapt this verified candidate only; history-dependent research models
        # must not be silently padded or treated as compatible.
        suit_candidate = self.manifest.get('model_name') == 'pifw_research_suit_base500_cal100'
        if suit_candidate:
            names = feature_names('counts', SCHEMA)
            history_names = [f'last_hand_discard_{t}' for t in range(1, 35)] + [
                'last_hand_turn', 'since_hand_discard', 'hand_discard_count', 'recent3_hand_count',
                'total_discard_count', 'riichi_observed_turn', 'since_riichi', 'meld_observed_turn',
                'since_meld', 'hand_after_riichi', 'hand_after_meld']
            if (self.profile != 'counts_plus_public_history_summary'
                    or self.schema != 'pifw-research-history-summary-v1'
                    or self.manifest.get('input_width') != 435
                    or self.manifest.get('stage') != 'calibrated'
                    or self.manifest.get('recipe', {}).get('history') is not False
                    or self.manifest.get('allocation_strategy') != 'max_expected_overlap'
                    or self.manifest['feature_names'] != names + history_names):
                raise ValueError('色入れ替え補正モデルの入力定義が一致しません')
            self.profile, self.schema = 'counts', SCHEMA
        elif self.manifest['feature_names'] != feature_names(self.profile, self.schema):
            raise ValueError('モデルの入力形式と特徴量定義が一致しません')
        self.model = tf.saved_model.load(str(model_dir / 'saved_model'))
        self.serving = self.model.signatures['serving_default']
        if suit_candidate:
            saved_serving = self.serving
            def serve_counts(*, features):
                features = tf.convert_to_tensor(features, dtype=tf.float32)
                tf.debugging.assert_equal(tf.shape(features)[1], 390)
                return saved_serving(features=tf.pad(features, [[0, 0], [0, 45]]))
            self.serving = serve_counts
        self.discard_pattern = self.manifest.get('discard_pattern')
        if self.discard_pattern is not None:
            import math
            weights = self.discard_pattern.get('coefficients', [])
            if (self.profile not in ('counts', 'discard_sequence') or self.discard_pattern.get('version') != 1
                    or len(weights) != 6 or not all(math.isfinite(w) for w in weights)):
                raise ValueError('Invalid discard pattern coefficients')

    def predict_features(self, rows):
        import numpy as np

        x = np.asarray(rows, dtype=np.float32)
        expected = self.serving(features=x)['expected_counts'].numpy()
        if self.discard_pattern is None:
            return expected
        signals = discard_pattern_features(x, self.manifest['feature_names'])
        adjusted = expected + signals @ self.discard_pattern['coefficients']
        return np.clip(adjusted, 0, x[:, -35:-1]).astype(np.float32)

    def allocate_features(self, rows, strategy='joint', seed=None):
        """Honor the saved model's default integer-allocation policy."""
        import numpy as np
        x = np.asarray(rows, dtype=np.float32)
        remaining = x[0, -35:-1].astype(int).tolist()
        sizes = x[:, -1].astype(int).tolist()
        if strategy == 'joint' and self.manifest.get('allocation_strategy') == 'max_expected_overlap':
            from pifw_overlap_allocation import allocate_max_expected_overlap
            probabilities = self.serving(features=x)['count_probabilities'].numpy()
            return allocate_max_expected_overlap(probabilities, remaining, sizes)
        return assign_hands(self.predict_features(x), remaining, sizes, strategy, seed)

    def predict(self, observation, strategy='joint', seed=None):
        import numpy as np

        rows, seats, remaining, sizes = encode_observation(observation, self.profile, self.schema)
        expected = self.predict_features(rows)
        if (expected.shape != (3, 34) or not np.isfinite(expected).all()
                or (expected < 0).any() or (expected > np.asarray(remaining) + 1e-6).any()):
            raise ValueError('モデル出力の形または牌数が不正です')

        result = {'observer': observation['observer'], 'tile_ids': list(TILE_IDS), 'remaining': remaining,
                  'opponents': [{'seat': seat, 'concealed_size': size, 'expected_counts': row.tolist()}
                                for seat, size, row in zip(seats, sizes, expected)]}
        if strategy != 'none':
            allocation = strategy
            if strategy == 'joint' and self.manifest.get('allocation_strategy') == 'max_expected_overlap':
                from pifw_overlap_allocation import allocate_max_expected_overlap
                probabilities = self.serving(features=np.asarray(rows, dtype=np.float32))['count_probabilities'].numpy()
                hands, unknown = allocate_max_expected_overlap(probabilities, remaining, sizes)
                for player, probability in zip(result['opponents'], probabilities):
                    player['count_probabilities'] = probability.tolist()
                allocation = 'max_expected_overlap'
            else:
                hands, unknown = assign_hands(expected, remaining, sizes, strategy, seed)
            for player, hand in zip(result['opponents'], hands):
                player['assigned_counts'] = hand.tolist()
            result.update(allocation=allocation, unassigned_counts=unknown.tolist())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--input', type=Path, help='公開局面JSON。省略時は標準入力')
    parser.add_argument('--stream', action='store_true', help='1行1局面のJSONを受け取り、順に予測')
    parser.add_argument('--allocation', choices=('joint', 'proportional', 'uniform', 'none'), default='joint')
    parser.add_argument('--seed', type=int, help='無作為配分を再現するseed')
    args = parser.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    try:
        predictor = HandPredictor(args.model_dir)
        source = nullcontext(sys.stdin) if args.input is None else args.input.open(encoding='utf-8')
        with source as stream:
            observations = (json.loads(line) for line in stream if line.strip()) if args.stream else (json.load(stream),)
            for observation in observations:
                result = predictor.predict(observation, args.allocation, args.seed)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'予測できません: {exc}\n')


if __name__ == '__main__':
    main()
