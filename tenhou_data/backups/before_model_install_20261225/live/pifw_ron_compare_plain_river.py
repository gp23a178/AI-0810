"""Offline, paired legal-ron warning evaluation. This script never trains or deploys.

Run from WSL with the existing project venv. All new artifacts are confined to
--output. Development chooses warning rules; final games remain locked until
selection.json is committed. Historical hand-prediction final games are excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "tenhou_data/experiments/plain_river1000_20261222"
INVENTORY = ROOT / "tenhou_data/audits/rank_pool_inventory_20261217.json"
ORACLE_FILE = ROOT / "tenhou_data/experiments/history_joint2000/oracle.py"
DEFAULT_OUT = ROOT / "tenhou_data/experiments/ron_compare_plain_river_20261222"
SEED = 20261222031
VERSION = 1
GAME_RE = re.compile(r"20\d{6}(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8}")
HASH_RE = re.compile(r"\b[0-9a-f]{64}\b")
FIXTURES = (
    "2017022223gm-00a9-0000-c496c6f0",
    "2016073119gm-00a9-0000-ee4da139",
    "2025082620gm-00a9-0000-17bdd4ee",
)
FAMILIES = ("joint_frequency", "conditional_union_min8")
MODELS = ("current", "river")
NAMES = {"current": "現行の手牌予測モデル",
         "river": "研究・周辺牌の河情報を加えたモデル"}
REQUEST_KEYS = {"observation", "public_context"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def log(message, **fields):
    print(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "message": message, **fields}, ensure_ascii=False), flush=True)


def normalized_game(game):
    result = dict(game)
    # Historical manifests can contain a former user's absolute archive path.
    result["source_zip"] = str(ROOT / "tenhou_data/archives" /
                               Path(game["source_zip"]).name)
    return result


def historical_usage(out):
    """Exclude all recorded usage, including old tests, selections and exclusions.

    The rank-pool inventory is a sampling frame, not usage; do not scan the whole
    audits directory, which also contains census files covering the entire pool.
    """
    ids, hashes, evidence = set(FIXTURES), set(), []
    bases = [ROOT / "tenhou_data/experiments", ROOT / "tenhou_data/models",
             ROOT / "tenhou_data/audits/2026-12-04"]
    paths = set()
    for base in bases:
        if base.exists():
            paths.update(base.rglob("*"))
    converted = ROOT / "tenhou_data/converted"
    if converted.exists():
        paths.update(converted.rglob("*.done.json"))
    for p in sorted(paths):
        if not p.is_file() or out == p or out in p.parents:
            continue
        if p.suffix.lower() not in {".json", ".jsonl", ".txt", ".md", ".csv"}:
            continue
        # Never silently skip a large usage manifest.
        found = set()
        hs = set()
        with p.open(encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                found.update(x.lower() for x in GAME_RE.findall(line))
                hs.update(HASH_RE.findall(line))
        found.update(x.lower() for x in GAME_RE.findall(str(p)))
        if found or hs:
            ids.update(found)
            hashes.update(hs)
            evidence.append({"path": str(p.relative_to(ROOT)), "sha256": sha(p),
                             "game_ids": len(found)})
    return ids, hashes, evidence


def model_locations(args):
    from pifw_tehai_yosoku import DEFAULT_MODEL_NAME, model_path
    frozen = read(STUDY / "models_frozen.json")
    selected = frozen["selected"]
    if selected["config"] != "river":
        raise RuntimeError("The hand-prediction selection is no longer river.")
    prefix = f'models/river/{selected["seed"]}/saved_model/'
    exported = {name: value for name, value in frozen["weights"].items()
                if name.startswith(prefix)}
    if not exported or any(sha(STUDY / name) != value for name, value in exported.items()):
        raise RuntimeError("Research export differs from the frozen selected model.")
    current_name = args.current_model or DEFAULT_MODEL_NAME
    return {
        "current_name": current_name,
        "current": str(model_path(current_name).resolve()),
        "river": str((STUDY / "models/river" / str(selected["seed"]) /
                      "saved_model").resolve()),
        "river_seed": selected["seed"],
    }


def source_hashes(locations):
    paths = [
        Path(__file__), ORACLE_FILE, INVENTORY,
        STUDY / "models_frozen.json", STUDY / "protocol.json",
        STUDY / "normalization.json", STUDY / "datasets.json",
    ]
    paths += [ROOT / name for name in (
        "pifw_tehai_yosoku.py", "pifw_live.py", "pifw_danger.py",
        "pifw_ron_arrow_audit.py", "paifu_csv_henkan.py",
        "pifw_danger_calibrate.py", "moderu_jikko.py")]
    for key in MODELS:
        base = Path(locations[key])
        if not base.is_dir():
            raise FileNotFoundError(f"Missing {key} model: {base}")
        paths.extend(p for p in base.rglob("*") if p.is_file())
    return {str(p.resolve().relative_to(ROOT)): sha(p)
            for p in sorted(set(paths))}


def fixture_games(inventory):
    by_id = {g["game_id"]: normalized_game(g) for g in inventory}
    manifest = ROOT / "tenhou_data/converted/after/logs_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["game_id"] in FIXTURES:
                by_id.setdefault(row["game_id"], normalized_game(row))
    missing = set(FIXTURES) - set(by_id)
    if missing:
        raise RuntimeError(f"Old oracle regression logs unavailable: {sorted(missing)}")
    return [by_id[g] for g in FIXTURES]


def prepare(args):
    import pifw_ron_arrow_audit as audit
    out = args.output
    locations = model_locations(args)
    config = dict(version=VERSION, seed=SEED, samples=args.samples,
                  points=args.points, development_games=args.development_games,
                  final_games=args.final_games, bootstrap=args.bootstrap,
                  min_warning_games=20, precision_target=.8,
                  min_warnings=100, models=locations)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        old = read(protocol_path)
        if old["config"] != config:
            raise RuntimeError("Settings differ from the frozen run; use a new --output.")
        require_frozen(out)
        return old

    inventory = read(INVENTORY)["games"]
    used, prior_hashes, evidence = historical_usage(out)
    # Identical XML under a different game/representative must also be excluded.
    prior_hashes.update(g["xml_sha256"] for g in inventory
                        if g["game_id"].lower() in used)
    known_ids = {g["game_id"].lower() for g in inventory}
    unresolved = used - known_ids
    manifest = ROOT / "tenhou_data/converted/after/logs_manifest.csv"
    resolved = set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gid = row["game_id"].lower()
            if gid in unresolved and gid not in resolved:
                # An unreadable old archive is a hard error, not permission to
                # assume its XML cannot duplicate an evaluation candidate.
                prior_hashes.add(audit.digest(audit.xml_bytes(normalized_game(row))))
                resolved.add(gid)

    unique = {}
    for g in inventory:
        if g["game_id"].lower() in used or g["xml_sha256"] in prior_hashes:
            continue
        if g["starting_rank_code"] not in (18, 19):
            continue
        # Four-player, kuitan enabled; no sanma. Match the original study pool.
        if int(g["go_type"]) & (16 | 4):
            continue
        unique.setdefault(g["xml_sha256"], normalized_game(g))
    total = args.development_games + args.final_games
    if len(unique) < total:
        raise RuntimeError(f"Only {len(unique)} provably fresh games; need {total}.")
    chosen = random.Random(SEED).sample(list(unique.values()), total)
    thresholds = sorted(set([1 / args.samples, 2 / args.samples, 4 / args.samples,
                             .01, .02, .03, .05, .075, .1, .15, .2, .3, .4,
                             .5, .6, .7, .8, .9, 1.0]))
    thresholds = [x for x in thresholds if 0 < x <= 1]
    protocol = {
        "config": config, "thresholds": thresholds,
        "families": list(FAMILIES), "source_hashes": source_hashes(locations),
        "positive": "At least one opponent can legally ron this discard NOW: yaku, discard/temporary/riichi furiten included.",
        "unit": "One unique legally discardable tile kind at an observer's own actionable decision.",
        "sampling": "One observer per game; uniformly sample up to points own decisions, independent of labels; kuikae and riichi restrictions retained.",
        "hypotheses": "Same physical without-replacement sampler for both models, using expected counts; exact concealed sizes, shared remaining supply, random seat order.",
        "score_warning": "Hypothetical ron fraction is a score, NOT an empirically calibrated real ron probability.",
        "joint_frequency": "Number of joint hypothetical sets allowing >=1 legal ron / samples, unconditional.",
        "conditional_union_min8": "Secondary approximation 1-product(1-hit/trials); riichi hypotheses must be tenpai; contributions with <8 accepted riichi trials set to zero. Not a literal joint frequency.",
        "selection": "For each model, development only: precision>=.8, warnings>=100 and >=20 games with warnings; maximize recall, precision, threshold, prefer primary family. Also freeze conservative policy whose cluster-CI precision lower bound>=.8. If unavailable freeze diagnostic fallback, never claim it is qualified.",
        "final": "Only after development selection is frozen; no final threshold or model selection. The full final grid is descriptive only.",
        "confidence": "Paired whole-game cluster percentile bootstrap; resample complete games, retaining all decisions and tile candidates. Pointwise 95%, not simultaneous. Conditional on frozen trained models and random seed.",
        "zero_variation": "Unidentified ratios or degenerate all-zero/all-one empirical rates get conservative [0,1] intervals; no confident precision claim from zero errors.",
        "count_intervals": "Observed counts are exact. CI is variability in equal-sized resampled collections of games, not uncertainty about the observed count.",
        "timing": "Per model, public encoding/inference + sampling + legal-ron checking + aggregation; exclude loading, XML, truth oracle, report bootstrap. Warm-up excluded; caches cleared and model order randomized per state.",
        "limitations": [
            "予測入力は公開情報のみ。相手の実手牌と実際のフリテン状態は答え合わせ専用。",
            "仮手牌側の一時・立直後フリテンは、公開された見逃し履歴と現在の仮手牌の待ちから推定する。過去の隠れた待ちの変化までは再現できない。正解側は実手牌を時系列で追跡する。",
            "両モデルとも牌ごとの期待枚数から同じ方法で仮手牌を作る。0〜4枚分布全体からの厳密な抽出ではなく、立直後の仮手牌も必ずテンパイになるとは限らない。",
            "合法的にロンできるかの検証であり、実際にロンを選ぶか、放銃・失点が減るか、GUI全体が何秒かかるかは評価していない。",
            "未使用かどうかはローカルに残る実験・モデルの使用記録で確認する。記録されていない外部での使用は保証できない。",
            "対局単位の区間でも、同じ人が別の対局にも登場する影響や学習し直した際の変動までは含めない。",
            "現行の手牌モデルも研究モデルと同じ検証用の警告処理に接続する。仮手牌数・フリテン推定・スコア定義が異なるため、GUIの既存通知そのものを完全再現した比較ではない。",
        ],
        "old_fixtures": fixture_games(inventory),
        "new_final_labels_opened": False,
    }
    datasets = {"development": chosen[:args.development_games],
                "final": chosen[args.development_games:]}
    protocol["datasets_fingerprint"] = fingerprint(datasets)
    protocol["run_id"] = fingerprint(protocol)
    if (len({g["game_id"] for g in chosen}) != total or
            len({g["xml_sha256"] for g in chosen}) != total):
        raise RuntimeError("Duplicate selection.")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "exclusions.json", {"game_ids": sorted(used),
         "payload_hashes": sorted(prior_hashes), "evidence": evidence,
         "old_ids_outside_current_inventory": len(unresolved),
         "resolved_old_payloads": len(resolved), "fresh_pool_games": len(unique)})
    save(out / "datasets.json", datasets)
    # protocol is the commit marker; a partial preparation can be restarted.
    save(protocol_path, protocol)
    log("評価計画と新しい対局分割を固定", development=len(datasets["development"]),
        final=len(datasets["final"]), hypotheses=args.samples)
    return protocol


def require_frozen(out):
    p = read(out / "protocol.json")
    if source_hashes(p["config"]["models"]) != p["source_hashes"]:
        raise RuntimeError("Source/model/inventory changed since protocol freeze.")
    original = p["run_id"]
    if fingerprint({k: v for k, v in p.items() if k != "run_id"}) != original:
        raise RuntimeError("Protocol hash mismatch.")
    datasets = read(out / "datasets.json")
    if fingerprint(datasets) != p["datasets_fingerprint"]:
        raise RuntimeError("The frozen game split was modified.")
    games = datasets["development"] + datasets["final"]
    if (len({g["game_id"] for g in games}) != len(games) or
            len({g["xml_sha256"] for g in games}) != len(games)):
        raise RuntimeError("Overlapping development/final data.")
    return p


def load_oracle():
    spec = importlib.util.spec_from_file_location("_ron_comparison_oracle_v4", ORACLE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.LABEL_VERSION != 4:
        raise RuntimeError("Review changed oracle before using a new label version.")
    return module.RecordedRonOracle


def extract_public_cases(game, points):
    """Private state remains inside audit replay; predictors only see public fields."""
    import numpy as np
    import paifu_csv_henkan as converter
    import pifw_ron_arrow_audit as audit
    from pifw_tehai_yosoku import encode_observation, SCHEMA
    original_snapshots = converter.snapshots
    original_request, original_oracle = audit.request_from_row, audit.Oracle
    old_seed, old_points = audit.SEED, audit.POINTS
    captured, active_oracle, previous = {}, None, None

    def snapshots(xml, reference=False):
        nonlocal previous, active_oracle
        for row in original_snapshots(xml, reference=reference):
            if row["action"] == 0:
                active_oracle = None
            if row["action"] == 3 and active_oracle is not None:
                active_oracle.public_meld(row, previous)
            previous = row
            yield row

    def request_from_row(row, oracle, observer):
        nonlocal active_oracle
        active_oracle = oracle
        request = original_request(row, oracle, observer)
        obs = request["observation"]
        if (row["actor"] == observer and row["action"] in (1, 3)
                and len(obs["own_hand"]) + 3 * obs["meld_counts"][observer] == 14):
            # Opponents' sizes derive from public calls, never from hidden tiles.
            sizes = [len(obs["own_hand"]) if p == observer else
                     13 - 3 * obs["meld_counts"][p] for p in range(4)]
            if sizes != obs["concealed_sizes"]:
                raise RuntimeError("Public concealed-size reconstruction mismatch.")
            obs = {**obs, "concealed_sizes": sizes}
            public_request = {"observation": obs,
                              "public_context": request["public_context"]}
            rows, seats, remaining, opponent_sizes = encode_observation(obs, "counts", SCHEMA)
            public = public_request["public_context"]
            order = [(observer + i) % 4 for i in range(4)]
            extra = opponent_sizes + [
                public["wall_left"], public["round_wind"],
                (public["dealer"] - observer) % 4, row["honba"], row["kyotaku"]]
            extra += [row[f"p{p}_score"] / 1000 for p in order]
            extra += [row[f"p{p}_ippatsu"] for p in order]
            extra += [row[f"p{p}_double_riichi"] for p in order]
            g = np.asarray(rows[0] + extra, np.float32)
            if g.shape != (410,) or len(extra) != 20:
                raise RuntimeError("Unexpected research public input layout.")
            captured[row["state_index"]] = {"request": public_request,
                                            "features": g.tolist()}
        return request

    converter.snapshots = snapshots
    audit.request_from_row, audit.Oracle = request_from_row, load_oracle()
    audit.SEED, audit.POINTS = SEED, points
    try:
        positions, counts = audit.replay(normalized_game(game))
    finally:
        converter.snapshots = original_snapshots
        audit.request_from_row, audit.Oracle = original_request, original_oracle
        audit.SEED, audit.POINTS = old_seed, old_points
    cases = []
    for position in positions:
        public = captured[position["state_index"]]
        cases.append({**public, "state_index": position["state_index"],
                      "candidates": position["candidates"],
                      "truth": position["truth"],
                      "riichi_threat": position["riichi_threat"]})
    if not cases:
        raise RuntimeError(f"No actionable decisions in {game['game_id']}; no silent exclusion.")
    return cases, counts


class Predictors:
    def __init__(self, locations):
        import tensorflow as tf
        from pifw_tehai_yosoku import HandPredictor
        self.tf = tf
        self.current = HandPredictor(Path(locations["current"]))
        self.river = tf.saved_model.load(locations["river"]).signatures["serving_default"]

    def expected(self, model, request, features):
        import numpy as np
        from pifw_tehai_yosoku import encode_observation, SCHEMA
        if set(request) != REQUEST_KEYS:
            raise ValueError("Predictor must receive only a public request.")
        obs = request["observation"]
        rows, seats, remaining, sizes = encode_observation(obs, "counts", SCHEMA)
        if model == "current":
            result = self.current.predict(obs, strategy="none")
            if [p["seat"] for p in result["opponents"]] != seats:
                raise RuntimeError("Opponent seat order mismatch.")
            expected = np.asarray([p["expected_counts"] for p in result["opponents"]])
        else:
            g = np.asarray(features, np.float32)
            if g.shape != (410,) or not np.array_equal(g[:390], rows[0]):
                raise ValueError("Research features are not the same public observation.")
            p = self.river(public_features=self.tf.constant(g[None]))["count_probabilities"].numpy()[0]
            if (p.shape != (3, 34, 5) or not np.isfinite(p).all() or
                    (p < 0).any() or not np.allclose(p.sum(-1), 1, atol=1e-5)):
                raise ValueError("Invalid research count distribution.")
            expected = (p * np.arange(5)).sum(-1)
        if (expected.shape != (3, 34) or not np.isfinite(expected).all()
                or (expected < 0).any() or (expected > np.asarray(remaining) + 1e-5).any()):
            raise ValueError("Invalid expected counts.")
        return expected, remaining, sizes, seats


def hypothesis_ron(hand, context, candidates):
    """Yaku/discard furiten exact for a sampled hand; public-pass history approximate.

    Formal furiten waits may include a physically unavailable fifth copy, matching
    the corrected label oracle. No private oracle flags are read here.
    """
    import pifw_ron_arrow_audit as audit
    from mahjong.hand_calculating.hand import HandCalculator
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from mahjong.meld import Meld
    if sum(hand) + 3 * len(context.melds) != 13:
        return set()
    waits = audit.fast_waits(tuple(hand), (4,) * 34)
    if not waits or waits & context.discarded or not waits & candidates:
        return set()
    # A missed shape, even without yaku, creates furiten under the label rules.
    # Treating the current hypothetical waits as its earlier waits is explicitly
    # an approximation shared by both models, not knowledge of true furiten.
    if waits & context.passed:
        return set()
    used = [0] * 34

    def physical(tile):
        i = tile - 1
        value = i * 4 + used[i]
        used[i] += 1
        if used[i] > 4:
            raise ValueError("Hypothesis exceeds four physical copies.")
        return value

    fixed = [physical(t) for t, n in enumerate(hand, 1) for _ in range(n)]
    melds = []
    for kind, opened, tiles in context.melds:
        meld = Meld(kind, [physical(t) for t in tiles], opened=opened)
        melds.append(meld)
        fixed.extend(meld.tiles)
    cfg = HandConfig(
        is_riichi=context.riichi and not context.double_riichi,
        is_daburu_riichi=context.double_riichi, is_ippatsu=context.ippatsu,
        is_houtei=context.houtei, player_wind=context.player_wind,
        round_wind=context.round_wind, options=OptionalRules(has_open_tanyao=True))
    result = set()
    for tile in waits & candidates:
        if used[tile - 1] >= 4:
            continue
        win = (tile - 1) * 4 + used[tile - 1]
        value = HandCalculator.estimate_hand_value(fixed + [win], win, melds=melds, config=cfg)
        if value.error is None:
            result.add(tile)
    return result


def forecast(predictors, model, request, features, candidates, samples):
    """Crucially: neither truth, actual opponent hands nor private furiten accepted."""
    import numpy as np
    import pifw_ron_arrow_audit as audit
    from pifw_live import sample_hands
    from pifw_danger import contexts_from_public, shape_waits
    # Avoid a systematic cache advantage for the second model at each state.
    audit.fast_waits.cache_clear()
    shape_waits.cache_clear()
    started = time.perf_counter()
    expected, remaining, sizes, seats = predictors.expected(model, request, features)
    contexts = contexts_from_public(request["observation"], request["public_context"])
    rng = np.random.default_rng(int(fingerprint(request)[:16], 16))
    candidates = frozenset(candidates)
    hits = np.zeros((3, 34), np.int32)
    joint = np.zeros(34, np.int32)
    trials = np.zeros(3, np.int32)
    for _ in range(samples):
        hands, unknown = sample_hands(expected, remaining, sizes, rng)
        if (not np.array_equal(hands.sum(1), sizes) or (hands < 0).any()
                or (hands.sum(0) > remaining).any() or (hands > 4).any()
                or not np.array_equal(hands.sum(0) + unknown, remaining)):
            raise RuntimeError("Physical hypothesis constraints violated.")
        union = set()
        for i, seat in enumerate(seats):
            hand = tuple(int(x) for x in hands[i])
            waits = audit.fast_waits(hand, (4,) * 34)
            if contexts[seat].riichi and not waits:
                continue
            trials[i] += 1
            ron = hypothesis_ron(hand, contexts[seat], candidates)
            for tile in ron:
                hits[i, tile - 1] += 1
            union.update(ron)
        for tile in union:
            joint[tile - 1] += 1
    rates = np.divide(hits, trials[:, None],
                      out=np.zeros((3, 34)), where=trials[:, None] > 0)
    for i, seat in enumerate(seats):
        if contexts[seat].riichi and trials[i] < 8:
            rates[i] = 0
    scores = {"joint_frequency": joint / samples,
              "conditional_union_min8": 1 - np.prod(1 - rates, axis=0)}
    result = {k: [float(v[t - 1]) for t in sorted(candidates)] for k, v in scores.items()}
    return {"scores": result, "accepted_hypotheses": trials.tolist(),
            "seconds": time.perf_counter() - started}


def assert_no_external_reuse(out):
    used, _, _ = historical_usage(out)
    selected = {g["game_id"].lower()
                for role in read(out / "datasets.json").values() for g in role}
    overlap = selected & used
    if overlap:
        raise RuntimeError(f"Selected games were recorded by another experiment after this run was frozen: {sorted(overlap)[:5]}")


def evaluate_role(out, role, predictors):
    p = require_frozen(out)
    if role == "final":
        selection = read(out / "selection.json")
        if selection["run_id"] != p["run_id"]:
            raise RuntimeError("Final locked: selection belongs to a different run.")
    selection_hash = sha(out / "selection.json") if role == "final" else None
    games = read(out / "datasets.json")[role]
    for number, game in enumerate(games, 1):
        path = out / "games" / role / (game["game_id"] + ".json")
        if path.exists():
            saved = read(path)
            if (saved["run_id"] != p["run_id"] or
                    saved.get("selection_sha256") != selection_hash or
                    saved["xml_sha256"] != game["xml_sha256"] or
                    saved["payload_sha256"] != fingerprint(saved["positions"])):
                raise RuntimeError(f"Corrupt or foreign checkpoint: {path}")
            continue
        cases, checks = extract_public_cases(game, p["config"]["points"])
        records = []
        for case in cases:
            order = list(MODELS)
            random.Random(f'{SEED}:{game["game_id"]}:{case["state_index"]}').shuffle(order)
            output = {}
            for model in order:
                output[model] = forecast(predictors, model, case["request"],
                                        case["features"], case["candidates"],
                                        p["config"]["samples"])
            # Labels are attached only AFTER both public-only predictions.
            records.append({"state_index": case["state_index"],
                            "candidates": case["candidates"], "truth": case["truth"],
                            "riichi_threat": case["riichi_threat"], "models": output})
        saved = {"run_id": p["run_id"], "selection_sha256": selection_hash,
                 "game_id": game["game_id"],
                 "xml_sha256": game["xml_sha256"], "oracle_checks": checks,
                 "positions": records, "payload_sha256": fingerprint(records)}
        save(path, saved)
        log("対局の比較を保存", role=role, done=number, total=len(games),
            positions=len(records))
    files = [{"game_id": g["game_id"], "sha256":
              sha(out / "games" / role / (g["game_id"] + ".json"))} for g in games]
    save(out / f"{role}_complete.json", {"run_id": p["run_id"],
         "selection_sha256": selection_hash, "files": files})


def load_rows(out, role):
    p = require_frozen(out)
    complete = read(out / f"{role}_complete.json")
    expected_selection = sha(out / "selection.json") if role == "final" else None
    if (complete["run_id"] != p["run_id"] or
            complete.get("selection_sha256") != expected_selection):
        raise RuntimeError("Completion marker or frozen selection mismatch.")
    rows = []
    for item in complete["files"]:
        path = out / "games" / role / (item["game_id"] + ".json")
        if sha(path) != item["sha256"]:
            raise RuntimeError(f"Modified game results: {path}")
        rows.append(read(path))
    return rows


def policies(p):
    return [dict(model=m, family=f, threshold=t) for m in MODELS
            for f in FAMILIES for t in p["thresholds"]]


def totals_by_game(rows, policies_):
    import numpy as np
    # tp fp fn tn warned_positions positions seconds candidate_tiles
    values = np.zeros((len(rows), len(policies_), 8), np.float64)
    for gi, game in enumerate(rows):
        for position in game["positions"]:
            truth = np.asarray([t in position["truth"] for t in position["candidates"]], bool)
            for pi, policy in enumerate(policies_):
                model = position["models"][policy["model"]]
                warning = np.asarray(model["scores"][policy["family"]]) >= policy["threshold"]
                values[gi, pi] += [
                    np.sum(warning & truth), np.sum(warning & ~truth),
                    np.sum(~warning & truth), np.sum(~warning & ~truth),
                    int(warning.any()), 1, model["seconds"], len(truth)]
    return values


def metric_values(v):
    import numpy as np
    def div(a, b):
        return np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan),
                         where=b > 0)
    return {
        "precision": div(v[..., 0], v[..., 0] + v[..., 1]),
        "recall": div(v[..., 0], v[..., 0] + v[..., 2]),
        "warning_position_rate": div(v[..., 4], v[..., 5]),
        "seconds_per_position": div(v[..., 6], v[..., 5]),
        "tp": v[..., 0], "fp": v[..., 1], "fn": v[..., 2], "tn": v[..., 3],
        "warnings": v[..., 0] + v[..., 1],
        "warning_positions": v[..., 4], "positions": v[..., 5],
        "candidate_tiles": v[..., 7],
    }


def bootstrap_metrics(values, draws, seed):
    import numpy as np
    n, count, _ = values.shape
    if n < 2:
        raise RuntimeError("Need at least two independent game clusters.")
    samples = {}
    rng = np.random.default_rng(seed)
    flat = values.reshape(n, -1)
    for begin in range(0, draws, 256):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(256, draws - begin))
        metrics = metric_values((weights @ flat).reshape(-1, count, 8))
        for key, val in metrics.items():
            samples.setdefault(key, []).append(val)
    return {key: np.concatenate(parts) for key, parts in samples.items()}


def interval(sample, estimate, rate=False):
    import numpy as np
    valid = sample[np.isfinite(sample)]
    if not math.isfinite(float(estimate)):
        return {"value": None, "ci95": [0., 1.] if rate else None,
                "note": "denominator_zero"}
    if rate and (len(valid) < .975 * len(sample) or
                 np.all(valid == 0) or np.all(valid == 1)):
        return {"value": float(estimate), "ci95": [0., 1.],
                "note": "insufficient_cluster_variation_conservative_interval"}
    if not len(valid):
        return {"value": float(estimate), "ci95": None, "note": "no_finite_resamples"}
    lo, hi = np.quantile(valid, [.025, .975])
    return {"value": float(estimate), "ci95": [float(lo), float(hi)],
            "note": "paired_game_cluster_percentile"}


def summarize_grid(out, role):
    import numpy as np
    p = require_frozen(out)
    rows = load_rows(out, role)
    policy_list = policies(p)
    values = totals_by_game(rows, policy_list)
    point = metric_values(values.sum(0))
    boot = bootstrap_metrics(values, p["config"]["bootstrap"],
                             SEED + (1 if role == "development" else 2))
    table = []
    for i, policy in enumerate(policy_list):
        metrics = {key: interval(boot[key][:, i], val[i], key in
                   ("precision", "recall", "warning_position_rate")) for key, val in point.items()}
        # A count CI describes the empirical cluster resampling distribution.
        # With zero occurrences, report that its upper tail is not identifiable.
        for key in ("tp", "fp", "fn", "tn", "warnings", "warning_positions"):
            if metrics[key]["value"] == 0:
                limit = len(rows) * p["config"]["points"] * (1 if key == "warning_positions" else 34)
                metrics[key]["ci95"] = [0., float(limit)]
                metrics[key]["note"] = "zero_observed_events_conservative_range"
        table.append({**policy, "games": len(rows),
                      "warning_games": int((values[:, i, 4] > 0).sum()),
                      "metrics": metrics})
    save(out / f"{role}_grid.json", {"run_id": p["run_id"], "rows": table})
    return table, values, boot, rows


def qualifies(row, conservative=False):
    m = row["metrics"]
    precision = m["precision"]["value"]
    enough = (precision is not None and precision >= .8 and
              m["warnings"]["value"] >= 100 and row["warning_games"] >= 20)
    return bool(enough and (not conservative or m["precision"]["ci95"][0] >= .8))


def choose(table, model, conservative=False):
    eligible = [r for r in table if r["model"] == model and qualifies(r, conservative)]
    def rank(r):
        m = r["metrics"]
        return (m["recall"]["value"] or 0., m["precision"]["value"] or 0.,
                r["threshold"], r["family"] == "joint_frequency")
    if eligible:
        row = max(eligible, key=rank)
        return {"status": "qualified", "policy": {k: row[k] for k in ("model", "family", "threshold")}}
    fallback = [r for r in table if r["model"] == model and
                r["metrics"]["warnings"]["value"] >= 100 and r["warning_games"] >= 20]
    if fallback:
        row = max(fallback, key=lambda r: (
            r["metrics"]["precision"]["value"] or 0, r["metrics"]["recall"]["value"] or 0))
        return {"status": "diagnostic_only", "policy": {k: row[k] for k in ("model", "family", "threshold")}}
    return {"status": "no_policy_with_sufficient_support", "policy": None}


def freeze_selection(out):
    p = require_frozen(out)
    path = out / "selection.json"
    if path.exists():
        if read(path)["run_id"] != p["run_id"]:
            raise RuntimeError("Selection belongs to a different run.")
        return
    if (out / "games/final").exists():
        raise RuntimeError("Final results already exist without a frozen selection.")
    grid, _, _, _ = summarize_grid(out, "development")
    save(path, {
        "run_id": p["run_id"], "development_results_sha256": sha(out / "development_complete.json"),
        "development_grid_sha256": sha(out / "development_grid.json"),
        "primary": {m: choose(grid, m) for m in MODELS},
        "conservative": {m: choose(grid, m, True) for m in MODELS},
        "final_results_opened": False,
    })
    log("開発用対局だけで警告条件を固定", policies=read(path)["primary"])


def display_metric(m, percent=False):
    v, ci = m["value"], m["ci95"]
    if v is None:
        return "算出不可（分母0）"
    scale = 100 if percent else 1
    precision = 1 if percent else 4
    s = f"{v * scale:.{precision}f}" + ("%" if percent else "")
    if ci is not None:
        s += f" [{ci[0] * scale:.{precision}f}, {ci[1] * scale:.{precision}f}]"
    return s


def report(out):
    import numpy as np
    p = require_frozen(out)
    selection = read(out / "selection.json")
    if sha(out / "development_complete.json") != selection["development_results_sha256"]:
        raise RuntimeError("Development results changed after threshold selection.")
    if sha(out / "development_grid.json") != selection["development_grid_sha256"]:
        raise RuntimeError("Development grid changed after threshold selection.")
    grid, values, boot, games = summarize_grid(out, "final")
    selected, paired = {}, {}
    for kind in ("primary", "conservative"):
        selected[kind] = {}
        for model in MODELS:
            decision = selection[kind][model]
            matches = [r for r in grid if decision["policy"] is not None and
                       all(r[k] == v for k, v in decision["policy"].items())]
            row = matches[0] if matches else None
            selected[kind][model] = {
                "development_decision": decision, "final": row,
                "point_target_met": bool(row and decision["status"] == "qualified" and qualifies(row)),
                "conservative_target_met": bool(row and decision["status"] == "qualified" and qualifies(row, True))}
        indices = []
        for model in MODELS:
            policy = selection[kind][model]["policy"]
            indices.append(next((i for i, r in enumerate(grid)
                                 if policy and all(r[k] == v for k, v in policy.items())), None))
        if all(i is not None for i in indices):
            current, river = indices
            paired[kind] = {}
            for metric in ("precision", "recall", "warning_position_rate", "seconds_per_position"):
                left = grid[current]["metrics"][metric]["value"]
                right = grid[river]["metrics"][metric]["value"]
                if left is None or right is None:
                    paired[kind][metric] = {"value": None, "ci95": None}
                else:
                    delta = boot[metric][:, river] - boot[metric][:, current]
                    paired[kind][metric] = interval(delta, right - left)
    # Empirical reliability of sample-score bins, with whole-game intervals.
    calibration = []
    edges = [0, .01, .03, .1, .3, .6, 1.000001]
    for model in MODELS:
        for family in FAMILIES:
            for low, high in zip(edges[:-1], edges[1:]):
                v = np.zeros((len(games), 1, 8))
                for gi, game in enumerate(games):
                    for position in game["positions"]:
                        scores = position["models"][model]["scores"][family]
                        for tile, score in zip(position["candidates"], scores):
                            if low <= score < high:
                                correct = tile in position["truth"]
                                v[gi, 0, int(not correct)] += 1
                m = metric_values(v.sum(0))["precision"][0]
                b = bootstrap_metrics(v, p["config"]["bootstrap"], SEED + 3)["precision"][:, 0]
                calibration.append({"model": model, "family": family, "score_bin": [low, min(high, 1)],
                                    "candidate_tiles": int(v[..., :2].sum()),
                                    "actual_ron_rate": interval(b, m, True)})
    result = {"run_id": p["run_id"], "final_games": len(games),
              "selected_policies": selected, "paired_river_minus_current": paired,
              "reliability_bins": calibration,
              "limitations": p["limitations"],
              "no_gui_or_engine_change": True, "no_training": True}
    save(out / "results.json", result)
    # Every threshold has counts and intervals. These rows do not select a
    # deployment threshold from final outcomes.
    with (out / "final_thresholds.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["model", "family", "threshold", "games", "warning_games"]
        for key in grid[0]["metrics"]:
            fields.extend([key, key + "_ci_low", key + "_ci_high"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in grid:
            flat = {k: row[k] for k in fields[:5]}
            for key, item in row["metrics"].items():
                flat[key] = item["value"]
                flat[key + "_ci_low"], flat[key + "_ci_high"] = item["ci95"] or (None, None)
            writer.writerow(flat)
        f.flush()
        os.fsync(f.fileno())
    lines = [
        "# 危険牌通知の比較検証", "",
        "最終評価は新しく確保した未使用対局。両モデルで同じ対局・局面・打牌候補を使用。",
        f'現行モデル名：{p["config"]["models"]["current_name"]}。',
        "従来の手牌予測比較に使った最終評価対局は、今回の最終評価から除外。",
        "現行の手牌モデルも同じ検証用警告処理につなぐ比較。GUIの通知処理自体を完全再現した評価ではない。",
        "仮手牌内でロンできた割合は警告のスコアであり、実際の的中率そのものではない。", "",
        f"開発 {p['config']['development_games']} 対局、最終 {len(games)} 対局、"
        f"1局面につき仮手牌 {p['config']['samples']} 組。",
        "区間は対局全体をまとめて再抽出した95%信頼区間。件数の区間は同数の対局を再抽出したときの変動幅。",
        "区間は各項目ごとの近似区間であり、全閾値の同時保証ではない。", "",
        "|モデル|開発で固定した条件|警告的中率 [95%区間]|危険牌の捕捉率 [95%区間]|"
        "全警告数 [区間]|的中件数 [区間]|誤警告 [区間]|見逃し [区間]|警告局面率 [区間]|秒/局面 [区間]|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        item = selected["primary"][model]
        row = item["final"]
        if row is None:
            lines.append(f"|{NAMES[model]}|開発時に十分な警告件数なし|—|—|—|—|—|—|—|—|")
        else:
            m = row["metrics"]
            condition = f'{row["family"]} ≥ {row["threshold"]:.5f}'
            if item["development_decision"]["status"] != "qualified":
                condition += "（診断用・開発目標未達）"
            lines.append("|" + "|".join([
                NAMES[model], condition, display_metric(m["precision"], True),
                display_metric(m["recall"], True), display_metric(m["warnings"]), display_metric(m["tp"]),
                display_metric(m["fp"]), display_metric(m["fn"]),
                display_metric(m["warning_position_rate"], True),
                display_metric(m["seconds_per_position"])]) + "|")
    lines += ["", "## 表示条件について", ""]
    for model in MODELS:
        primary = selected["primary"][model]
        conservative = selected["conservative"][model]
        if conservative["conservative_target_met"]:
            policy = conservative["final"]
            conclusion = (f'開発で固定した {policy["family"]} ≥ {policy["threshold"]:.5f} は、'
                          "最終評価でも的中率の95%区間下限80%以上・警告100件以上・警告20対局以上を満たした。"
                          "検証した条件内での限定表示候補。")
        elif primary["point_target_met"]:
            conclusion = ("点推定80%以上・警告100件以上・警告20対局以上は満たした。"
                          "より保守的な条件の確認はできていないため、安定して80%以上とは主張できない。")
        else:
            conclusion = ("開発で固定した警告条件では、最終評価で目標を確認できなかった。"
                          "最終評価を見て閾値を選び直したり、警告が100件になるまで対局を追加したりしない。")
        lines.append(f"- {NAMES[model]}：{conclusion}")
    lines += ["", "## 指標の意味", "",
        "- 的中率＝的中警告 ÷ 全警告。捕捉率＝的中警告 ÷ 実際に合法ロン可能な候補牌。",
        "- 誤警告＝警告したが誰も合法ロンできない候補牌。見逃し＝合法ロン可能なのに警告しなかった候補牌。",
        "- 警告局面率＝1牌以上に警告が出た局面 ÷ 自分が打牌できる評価局面。",
        "- 計算時間はこの検証の推論・仮手牌生成・合法ロン判定。GUI全体の待ち時間ではない。",
        "- 合法ロン可能かを評価しており、実際の放銃率・勝率・点棒損失の改善は評価していない。", "",
        "## 注意点", ""]
    lines += ["- " + item for item in p["limitations"]]
    lines += ["", "全閾値の記述的比較：final_thresholds.csv。",
              "開発で固定した条件：selection.json。対局分割：datasets.json。",
              "詳細数値・対局単位の比較差・スコア帯別の実際の的中率：results.json。"]
    (out / "検証結果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(out / "completion.json", {"run_id": p["run_id"], "results_sha256": sha(out / "results.json"),
                                  "selection_sha256": sha(out / "selection.json"),
                                  "training_executed": False, "deployment_changed": False})
    log("検証結果を保存", report=str(out / "検証結果.md"))


@contextmanager
def run_lock(out):
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This output already has an active process.") from exc
        owner = out / "evaluation_owner.json"
        identity = {"script": "pifw_ron_compare_plain_river.py", "version": VERSION}
        if owner.exists():
            if read(owner) != identity:
                raise RuntimeError("Output directory belongs to another evaluation.")
        else:
            unexpected = [p.name for p in out.iterdir() if p.name != "run.lock"]
            if unexpected:
                raise RuntimeError(f"Refusing to overwrite a nonempty output directory: {unexpected[:5]}")
            save(owner, identity)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--current-model", help="Default: production DEFAULT_MODEL_NAME.")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--points", type=int, default=32)
    parser.add_argument("--development-games", type=int, default=100)
    parser.add_argument("--final-games", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    args.output = args.output.resolve()
    experiment_root = ROOT / "tenhou_data/experiments"
    if experiment_root not in args.output.parents or args.output == STUDY or STUDY in args.output.parents:
        parser.error("--output must be a separate directory under tenhou_data/experiments.")
    if args.samples < 128 or args.points < 1 or args.development_games < 20 or args.final_games < 20 or args.bootstrap < 2000:
        parser.error("Require samples>=128, points>=1, >=20 games in each role, bootstrap>=2000.")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    with run_lock(args.output):
        p = prepare(args)
        assert_no_external_reuse(args.output)
        if (args.output / "completion.json").exists():
            done = read(args.output / "completion.json")
            if (done["run_id"] != p["run_id"] or
                    done["results_sha256"] != sha(args.output / "results.json") or
                    done["selection_sha256"] != sha(args.output / "selection.json")):
                raise RuntimeError("Completion marker no longer matches results.")
            log("既存の完了結果を保持", report=str(args.output / "検証結果.md"))
            return
        checks = args.output / "oracle_checks.json"
        if not checks.exists():
            totals = Counter()
            fixtures = []
            for g in p["old_fixtures"]:
                _, counts = extract_public_cases(g, 1)
                totals.update(counts)
                fixtures.append({"game_id": g["game_id"], "checks": counts})
            if not totals["recorded_ron_verified"]:
                raise RuntimeError("No recorded ron validated in old oracle fixtures.")
            save(checks, {"run_id": p["run_id"], "label_version": 4, "fixtures": fixtures})
        elif read(checks)["run_id"] != p["run_id"]:
            raise RuntimeError("Foreign oracle checks.")
        predictors = Predictors(p["config"]["models"])
        warm, _ = extract_public_cases(read(args.output / "datasets.json")["development"][0], 1)
        for model in MODELS:
            predictors.expected(model, warm[0]["request"], warm[0]["features"])
        evaluate_role(args.output, "development", predictors)
        freeze_selection(args.output)
        assert_no_external_reuse(args.output)
        evaluate_role(args.output, "final", predictors)
        report(args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("中断：途中までの対局結果を保持。同じコマンドで再開可能", error=repr(exc))
        raise
