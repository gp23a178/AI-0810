"""Held-out comparison. No true hand is supplied to an inference signature."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from common import ROOT, OUT, SEED, VARIANTS, NAMES, read, save, sha, fsync, code_hashes, require_baseline
import numpy as np

MODELS = ('current', *VARIANTS)
THRESHOLDS = [.01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]


def freeze():
    require_baseline()
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json')['sources'] == code_hashes()
        return
    for role in ('train', 'development', 'calibration', 'threshold'):
        marker = read(OUT/'data'/role/'complete.json')
        assert marker['label_version'] == 4
        expected = {g['game_id'] for g in read(OUT/'datasets.json')[role]}
        assert {g['game_id'] for g in marker['games']} == expected
    assert (OUT/'tests_complete.json').exists()
    assert read(OUT/'smoke_inference_complete.json')['calibration_optimizer']
    assert not read(OUT/'normalization.json').get('benchmark_fixture_only')
    save(OUT/'protocol.json', dict(version=1, seed=SEED, sources=code_hashes(), datasets_sha256=sha(OUT/'datasets.json'),
        models=list(MODELS), model_names=NAMES, training=dict(width=64, blocks=2, batch_size=64,
            learning_rate=.0003, max_epochs=30, minimum_epochs=8, patience=6,
            model_selection='minimum development marginal count NLL; same criterion for every variant'),
        points=dict(train=128, development=64, calibration=64, threshold=64, final=64),
        population='one hash-fixed observer per game; own draw or chi/pon discard decisions; legal candidate kinds only',
        sequence='all public past events up to 256; other players draw tiles and red status are UNKNOWN',
        labels='actual concealed hands, shanten and legally available ron; training oracle revision 4',
        hand_metrics='all cases: common maximum-expected-overlap allocation from marginal probabilities; true labels used only for scoring',
        structured_sample=dict(positions_per_game=8, samples=128, max_proposals=4096,
            selection='seeded uniformly among sampled positions; shared by all models; no outcome filtering',
            conditional='reject joint sets inconsistent with any publicly riichi opponent being tenpai; need 128 accepted independent proposals',
            fallback='if insufficient accepted sets, report support failure; use raw 128 for structural hand diagnostics, suppress conditional warning'),
        calibration='100 disjoint calibration games: scalar count temperature for new models; union-logit Platt for all models; physical/public-safe masks retained',
        warning_thresholds=THRESHOLDS,
        warning_selection='threshold100 only: precision>=.8 and warnings>=100 and >=20 warning games, maximize recall; otherwise diagnostic best precision with >=100 warnings',
        final_lock='all weights, probability calibration and thresholds frozen before opening final300',
        uncertainty='20000 whole-game bootstrap resamples; paired differences on identical games; one training seed per variant',
        production_changes=False))


def model_fingerprint(name):
    if name == 'current':
        return hashlib.sha256(json.dumps(read(OUT/'datasets.json')['baseline_hashes'], sort_keys=True).encode()).hexdigest()
    return read(OUT/'models'/name/'complete.json')['weights_sha256']


def load_model(name):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if name == 'current':
        from pifw_tehai_yosoku import HandPredictor, model_path
        return HandPredictor(model_path('pifw_research_suit_base500_cal100'))
    return tf.saved_model.load(str(OUT/'models'/name/'saved_model'))


def public_forward(model, name, x, extra, events):
    length = max(1, int((events[:, :, 1] != 0).sum(1).max()))
    events = events[:, :length]
    if name == 'current':
        rows = np.repeat(x, 3, axis=0).copy()
        rows[:, -38:-35] = np.tile(np.eye(3, dtype=np.float32), (len(x), 1))
        rows[:, -1] = extra[:, :3].reshape(-1)
        p = model.serving(features=rows)['count_probabilities'].numpy().reshape(-1, 3, 34, 5)
        return dict(p=p, shanten=np.zeros((len(x), 3, 7)), ron=np.zeros((len(x), 3, 34)), union=np.zeros((len(x), 34)))
    result = model.signatures['serving_default'](features=x, public_state=extra, events=events)
    return dict(p=result['count_probabilities'].numpy(), shanten=result['shanten_probabilities'].numpy(),
                ron=result['ron_probabilities'].numpy(), union=result['union_ron_probability'].numpy())


def score_sets(hands, request, candidates):
    from pifw_danger import contexts_from_public, allowed_ron
    import pifw_ron_arrow_audit as audit
    contexts = contexts_from_public(request['observation'], request['public_context'])
    observer = request['observation']['observer']
    seats = [(observer+i)%4 for i in (1, 2, 3)]
    hits = np.zeros((len(hands), 3, 34), np.uint8)
    ready = np.zeros((len(hands), 3), bool)
    riichi = np.asarray([bool(contexts[s].riichi) for s in seats])
    for n, hand_set in enumerate(hands):
        for j, seat in enumerate(seats):
            counts = tuple(hand_set[j].tolist())
            waits = audit.fast_waits(counts, contexts[seat].upper)
            ready[n, j] = bool(waits)
            if waits & candidates:
                for tile in allowed_ron(counts, contexts[seat], candidates): hits[n, j, tile-1] = 1
    valid = np.all(ready | ~riichi[None], axis=1)
    trials = np.where(riichi, ready.sum(0), len(hands))
    rates = np.divide(hits.sum(0), trials[:, None], out=np.zeros((3, 34)), where=trials[:, None] > 0)
    return dict(hits=hits, ready=ready, valid=valid, trials=trials, rates=rates,
                union=1-np.prod(1-rates, axis=0))


def generator(model, name, x, extra, events, p, seed):
    import tensorflow as tf
    events = events[:max(1, int((events[:, 1] != 0).sum()))]
    if name.startswith('history_joint'):
        return model.signatures['sample128'](features=x[None], public_state=extra[None], events=events[None],
            seed=tf.constant(seed, tf.int32))['hands'].numpy()[0].astype(np.uint8)
    from pifw_live import sample_hands
    rng = np.random.default_rng(seed)
    expected = (p*np.arange(5)).sum(-1)
    return np.asarray([sample_hands(expected, x[-35:-1].astype(int), extra[:3].astype(int), rng)[0]
                       for _ in range(128)], np.uint8)


def predict(role, name):
    require_baseline()
    protocol = read(OUT/'protocol.json')
    assert protocol['sources'] == code_hashes()
    if role == 'final': assert (OUT/'model_selection.json').exists()
    index = read(OUT/'data'/role/'complete.json')
    directory = OUT/'predictions'/role/name; directory.mkdir(parents=True, exist_ok=True)
    model = load_model(name)
    from pifw_overlap_allocation import allocate_max_expected_overlap
    for i, game in enumerate(index['games']):
        path = directory/(game['game_id']+'.npz'); meta = path.with_suffix('.json')
        fingerprint = dict(model=model_fingerprint(name), data=game['npz_sha256'], protocol=sha(OUT/'protocol.json'))
        if path.exists() and meta.exists() and read(meta)['fingerprint'] == fingerprint:
            assert read(meta)['sha256'] == sha(path)
            continue
        with np.load(OUT/'data'/role/path.name) as d:
            x, extra, events = d['x'].astype(np.float32), d['extra'], d['events']
            state_indices = d['state_index']
        info = read(OUT/'data'/role/(game['game_id']+'.json'))
        n = len(x)
        start = time.perf_counter()
        result = public_forward(model, name, x, extra, events)
        batch_seconds = (time.perf_counter()-start)/n
        start = time.perf_counter()
        public_forward(model, name, x[:1], extra[:1], events[:1])
        inference_seconds = time.perf_counter()-start
        result = {k: np.asarray(v, np.float32) for k, v in result.items()}
        result['seconds'] = np.full(n, inference_seconds, np.float32)
        result['batch_seconds'] = np.full(n, batch_seconds, np.float32)
        result['sampled'] = np.zeros(n, np.uint8)
        result['generated_point'] = np.zeros((n, 3, 34), np.uint8)
        result['ready_rate'] = np.zeros((n, 3), np.float32)
        result['accepted'] = np.zeros(n, np.uint16)
        result['proposals'] = np.zeros(n, np.uint16)
        result['conditional_union'] = np.zeros((n, 34), np.float32)
        result['sample_seconds'] = np.zeros(n, np.float32)
        result['unique_sets'] = np.zeros(n, np.uint16)
        sample_indices = set(np.random.default_rng(int.from_bytes(hashlib.sha256(f'{SEED}:sample:{game["game_id"]}'.encode()).digest()[:8], 'big')).choice(n, min(8, n), replace=False).tolist())
        for j, record in enumerate(info['records']):
            request = record['request']; candidates = frozenset(record['candidates'])
            seed = int.from_bytes(hashlib.sha256(f'{SEED}:{game["game_id"]}:{int(state_indices[j])}'.encode()).digest()[:4], 'big') % (2**31-1)
            if name in ('current', 'history_joint') or j in sample_indices:
                started = time.perf_counter()
                hands = generator(model, name, x[j], extra[j], events[j], result['p'][j], seed)
                scored = score_sets(hands, request, candidates)
                if name in ('current', 'history_joint'):
                    result['ron'][j] = scored['rates']; result['union'][j] = scored['union']
                    result['seconds'][j] += time.perf_counter()-started
                if j in sample_indices:
                    accepted = [hands[scored['valid']]]
                    accepted_hits = [scored['hits'][scored['valid']]]
                    total_accepted = int(scored['valid'].sum()); proposals = 128
                    while total_accepted < 128 and proposals < protocol['structured_sample']['max_proposals']:
                        extra_hands = generator(model, name, x[j], extra[j], events[j], result['p'][j], (seed+proposals)%(2**31-1))
                        extra_scored = score_sets(extra_hands, request, candidates)
                        accepted.append(extra_hands[extra_scored['valid']]); accepted_hits.append(extra_scored['hits'][extra_scored['valid']])
                        total_accepted += int(extra_scored['valid'].sum()); proposals += 128
                    if total_accepted >= 128:
                        chosen = np.concatenate(accepted)[:128]
                        hit_sets = np.concatenate(accepted_hits)[:128]
                        result['conditional_union'][j] = hit_sets.max(1).mean(0)
                    else:
                        chosen = hands
                    probabilities = np.eye(5)[chosen].mean(0)
                    tails = np.flip(np.cumsum(np.flip(probabilities[:, :, 1:], -1), axis=-1), -1)
                    scores = ((chosen[:, :, :, None] >= np.arange(1, 5)[None, None, None, :])*tails[None]).sum((1, 2, 3))
                    result['generated_point'][j] = chosen[int(np.argmax(scores))]
                    result['ready_rate'][j] = scored['ready'].mean(0)
                    result['accepted'][j] = min(total_accepted, 128)
                    result['proposals'][j] = proposals
                    result['sampled'][j] = 1
                    result['unique_sets'][j] = len(np.unique(chosen.reshape(128, -1), axis=0))
                    result['sample_seconds'][j] = time.perf_counter()-started
        tmp = path.with_suffix('.partial.npz')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **result); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        save(meta, dict(fingerprint=fingerprint, sha256=sha(path), positions=n))
        if (i+1)%10 == 0 or i+1 == len(index['games']):
            print('predict', role, name, i+1, '/', len(index['games']), flush=True)
    save(directory/'complete.json', dict(model=model_fingerprint(name), protocol=sha(OUT/'protocol.json'), games=len(index['games'])))


def logit(p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return np.log(p)-np.log1p(-p)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -40, 40)))


def bounded_scalar(function, low=.4, high=3.):
    ratio = (math.sqrt(5)-1)/2
    left = high-ratio*(high-low); right = low+ratio*(high-low)
    fl, fr = function(left), function(right)
    for _ in range(40):
        if fl < fr:
            high, right, fr = right, left, fl
            left = high-ratio*(high-low); fl = function(left)
        else:
            low, left, fl = left, right, fr
            right = low+ratio*(high-low); fr = function(right)
    return float((low+high)/2)


def fit_platt(scores, target):
    """Two-parameter convex logistic fit with projected Newton/backtracking."""
    coefficients = np.asarray([.5, -1.], float)
    def value(ab):
        z = ab[0]*scores+ab[1]
        return float((np.logaddexp(0, z)-target*z).mean())
    old = value(coefficients)
    for _ in range(100):
        p = sigmoid(coefficients[0]*scores+coefficients[1])
        residual = p-target; w = p*(1-p)
        gradient = np.asarray([(residual*scores).mean(), residual.mean()])
        hessian = np.asarray([[(w*scores*scores).mean(), (w*scores).mean()],
                              [(w*scores).mean(), w.mean()]])+np.eye(2)*1e-8
        direction = np.linalg.solve(hessian, gradient)
        candidate = coefficients.copy()
        new = old
        for power in range(25):
            proposed = np.clip(coefficients-direction*(.5**power), [0., -20.], [5., 20.])
            loss = value(proposed)
            if loss < old-1e-12:
                candidate, new = proposed, loss; break
        if np.max(np.abs(candidate-coefficients)) < 1e-7: break
        coefficients, old = candidate, new
    assert np.isfinite(coefficients).all() and np.isfinite(old)
    return coefficients


def temperature(p, value):
    if abs(value-1.) < 1e-12:
        return np.asarray(p)
    logs = np.where(p > 0, np.log(np.maximum(p, 1e-30))/value, -1e9)
    logs -= logs.max(-1, keepdims=True)
    q = np.exp(logs); return q/q.sum(-1, keepdims=True)


def calibrate():
    calibration = {}
    games = read(OUT/'data/calibration/complete.json')['games']
    for name in MODELS:
        ps, ys, scores, labels = [], [], [], []
        for g in games:
            with np.load(OUT/'data/calibration'/(g['game_id']+'.npz')) as d, np.load(OUT/'predictions/calibration'/name/(g['game_id']+'.npz')) as p:
                ps.append(p['p']); ys.append(d['y'])
                mask = d['candidates'].astype(bool); scores.append(logit(p['union'][mask])); labels.append(d['union'][mask])
        p = np.concatenate(ps); y = np.concatenate(ys)
        def nll(t):
            q = temperature(p, t)
            return float(-np.log(np.maximum(np.take_along_axis(q, y[..., None], axis=-1)[..., 0], 1e-10)).mean())
        t = 1. if name == 'current' else bounded_scalar(nll)
        s, target = np.concatenate(scores).astype(float), np.concatenate(labels).astype(float)
        fitted = fit_platt(s, target)
        calibration[name] = dict(count_temperature=t, union_platt=fitted.tolist(), calibration_candidates=len(s),
                                  calibration_positives=int(target.sum()), weights=model_fingerprint(name))
    save(OUT/'probability_calibration.json', calibration)


def warning_rows(role, name):
    cal = read(OUT/'probability_calibration.json')[name]
    rows = []
    for g in read(OUT/'data'/role/'complete.json')['games']:
        with np.load(OUT/'data'/role/(g['game_id']+'.npz')) as d, np.load(OUT/'predictions'/role/name/(g['game_id']+'.npz')) as p:
            target, mask = d['union'].astype(bool), d['candidates'].astype(bool)
            score = sigmoid(cal['union_platt'][0]*logit(p['union'])+cal['union_platt'][1])
            all_safe = np.all((d['extra'][:, 20:122]+d['extra'][:, 122:224]).reshape(-1, 3, 34)>0, axis=1)
            score = np.where(all_safe, 0., score)
            vectors = []
            for threshold in THRESHOLDS:
                predicted = (score >= threshold) & mask
                vectors.append([int((predicted & target).sum()), int((predicted & ~target).sum()),
                    int((~predicted & target & mask).sum()), int(predicted.any(1).sum()), len(mask), int(mask.sum())])
            rows.append(vectors)
    return np.asarray(rows, float)


def select():
    policies = {}
    for name in MODELS:
        v = warning_rows('threshold', name)
        total = v.sum(0)
        candidates, diagnostic = [], []
        for i, t in enumerate(THRESHOLDS):
            tp, fp, fn = total[i, :3]
            n = tp+fp; precision = tp/n if n else 0.; recall = tp/(tp+fn) if tp+fn else 0.
            row = dict(threshold=t, warnings=int(n), precision=precision, recall=recall,
                       warning_games=int(np.sum(v[:, i, 0]+v[:, i, 1] > 0)))
            if n >= 100: diagnostic.append(row)
            if n >= 100 and precision >= .8 and row['warning_games'] >= 20: candidates.append(row)
        selected = max(candidates, key=lambda r: (r['recall'], r['precision'])) if candidates else None
        fallback = max(diagnostic, key=lambda r: (r['precision'], r['recall'])) if diagnostic else None
        policies[name] = dict(selected=selected, diagnostic_fallback=fallback if not selected else None)
    save(OUT/'model_selection.json', dict(protocol=sha(OUT/'protocol.json'), datasets=sha(OUT/'datasets.json'),
        weights={name: model_fingerprint(name) for name in MODELS}, calibration=sha(OUT/'probability_calibration.json'),
        warning_policies=policies, final_opened=False))


def analysis():
    from pifw_overlap_allocation import allocate_max_expected_overlap
    require_baseline()
    selection = read(OUT/'model_selection.json')
    assert selection['protocol'] == sha(OUT/'protocol.json') and selection['calibration'] == sha(OUT/'probability_calibration.json')
    assert selection['weights'] == {name: model_fingerprint(name) for name in MODELS}
    games = read(OUT/'data/final/complete.json')['games']; ng = len(games)
    weights = np.random.default_rng(SEED+390).multinomial(ng, [1/ng]*ng, size=20000).astype(float)
    def ci(values):
        values = np.asarray(values); values = values[np.isfinite(values)]
        return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None
    def divide(a, b): return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)
    def metric(numerator, denominator):
        a, b = np.asarray(numerator), np.asarray(denominator)
        return dict(value=float(a.sum()/b.sum()) if b.sum() else None, ci95=ci(divide(weights@a, weights@b)))
    report = dict(games=ng, models={}, probability_calibration=read(OUT/'probability_calibration.json'),
                  warning_policies=selection['warning_policies'], sources_unchanged=True)
    matched_by_model = {}
    for name in MODELS:
        cal = report['probability_calibration'][name]
        sums = []
        generated = []
        strata = {k: [] for k in ('early1_5', 'middle6_10', 'late11plus', 'actual_tenpai', 'actual_not_tenpai', 'public_riichi')}
        for g in games:
            with np.load(OUT/'data/final'/(g['game_id']+'.npz')) as d, np.load(OUT/'predictions/final'/name/(g['game_id']+'.npz')) as raw:
                p = temperature(raw['p'], cal['count_temperature']); truth = d['y']; n = len(p)
                points = np.asarray([allocate_max_expected_overlap(p[i], d['x'][i, -35:-1].astype(int),
                    d['extra'][i, :3].astype(int))[0] for i in range(n)])
                matches = np.minimum(points, truth).sum()
                exact = np.all(points == truth, axis=-1).sum()
                nll = -np.log(np.maximum(np.take_along_axis(p, truth[..., None], -1)[..., 0], 1e-10)).sum()
                expected = (p*np.arange(5)).sum(-1)
                mae = np.abs(expected-truth).sum()
                mask = d['candidates'].astype(bool)
                score = sigmoid(cal['union_platt'][0]*logit(raw['union'])+cal['union_platt'][1])
                all_safe = np.all((d['extra'][:, 20:122]+d['extra'][:, 122:224]).reshape(-1, 3, 34)>0, axis=1)
                score = np.where(all_safe, 0., score)
                actual = d['union'][mask]
                binary = score[mask]
                brier = ((binary-actual)**2).sum()
                binary_nll = (-(actual*np.log(np.maximum(binary, 1e-7))+(1-actual)*np.log(np.maximum(1-binary, 1e-7)))).sum()
                sums.append([matches, n*3, truth.sum(), exact, nll, truth.size, mae,
                             brier, mask.sum(), binary_nll, raw['seconds'].sum(), n])
                chosen = raw['sampled'].astype(bool)
                genmatch = np.minimum(raw['generated_point'][chosen], truth[chosen]).sum()
                supported = raw['accepted'][chosen] >= 128
                gen_secs = raw['sample_seconds'][chosen].sum()
                # Read public requests only for the public riichi indicator.
                meta = read(OUT/'data/final'/(g['game_id']+'.json'))
                riichi = np.asarray([[r['request']['observation']['riichi'][(r['request']['observation']['observer']+j)%4]
                                      for j in (1, 2, 3)] for r in meta['records']], bool)
                turn = np.asarray([len(r['request']['public_context']['discard_history'][r['request']['observation']['observer']])+1 for r in meta['records']])
                masks = dict(early1_5=np.broadcast_to((turn<=5)[:,None], (n,3)),
                             middle6_10=np.broadcast_to(((turn>=6)&(turn<=10))[:,None], (n,3)),
                             late11plus=np.broadcast_to((turn>=11)[:,None], (n,3)),
                             actual_tenpai=d['shanten']==0, actual_not_tenpai=d['shanten']!=0, public_riichi=riichi)
                overlaps = np.minimum(points, truth).sum(-1)
                for key, group in masks.items():
                    strata[key].append([int(overlaps[group].sum()), int(group.sum()), int(truth.sum(-1)[group].sum())])
                rmask = riichi[chosen]
                generated.append([genmatch, int(chosen.sum())*3, int(supported.sum()), int(chosen.sum()),
                    float(raw['ready_rate'][chosen][rmask].sum()), int(rmask.sum()), gen_secs])
        v, gs = np.asarray(sums, float), np.asarray(generated, float)
        matched_by_model[name] = (v[:, 0].copy(), v[:, 1].copy())
        summary = dict(name='現行：色入れ替え＋局面別確率補正' if name == 'current' else NAMES[name],
            hand_matches=metric(v[:, 0], v[:, 1]), hand_match_fraction=metric(v[:, 0], v[:, 2]),
            complete_hand_accuracy=metric(v[:, 3], v[:, 1]), count_nll=metric(v[:, 4], v[:, 5]),
            count_mae=metric(v[:, 6], v[:, 5]), legal_ron_brier=metric(v[:, 7], v[:, 8]),
            legal_ron_nll=metric(v[:, 9], v[:, 8]), mean_prediction_seconds=metric(v[:, 10], v[:, 11]),
            positions=int(v[:, 11].sum()), opponent_hands=int(v[:, 1].sum()), candidates=int(v[:, 8].sum()),
            structured_matches=metric(gs[:, 0], gs[:, 1]), structured_supported_fraction=metric(gs[:, 2], gs[:, 3]),
            raw_riichi_tenpai_fraction=metric(gs[:, 4], gs[:, 5]), structured_seconds=metric(gs[:, 6], gs[:, 3]),
            structured_positions=int(gs[:, 3].sum()), warning_thresholds=[])
        summary['hand_strata'] = {}
        for key, values in strata.items():
            st = np.asarray(values, float)
            summary['hand_strata'][key] = dict(hands=int(st[:,1].sum()), matches=metric(st[:,0],st[:,1]),
                                               match_fraction=metric(st[:,0],st[:,2]))
        w = warning_rows('final', name)
        for i, t in enumerate(THRESHOLDS):
            a = w[:, i]; total = a.sum(0)
            row = dict(threshold=t, precision=metric(a[:, 0], a[:, 0]+a[:, 1]),
                       recall=metric(a[:, 0], a[:, 0]+a[:, 2]), warning_fraction=metric(a[:, 3], a[:, 4]),
                       warning_games=int(((a[:, 0]+a[:, 1]) > 0).sum()))
            for field, column in [('tp', a[:, 0]), ('fp', a[:, 1]), ('fn', a[:, 2]), ('warnings', a[:, 0]+a[:, 1]), ('warning_positions', a[:, 3])]:
                row[field] = dict(count=int(column.sum()), ci95=ci(weights@column))
            row['target_pass'] = bool(row['warnings']['count'] >= 100 and row['precision']['value'] is not None and row['precision']['value'] >= .8)
            summary['warning_thresholds'].append(row)
        policy = selection['warning_policies'][name]
        selected = policy['selected'] or policy['diagnostic_fallback']
        summary['frozen_warning_policy'] = next((r for r in summary['warning_thresholds'] if selected and r['threshold'] == selected['threshold']), None)
        summary['warning_policy_qualified_on_development'] = bool(policy['selected'])
        report['models'][name] = summary
        print('analyzed', name, 'match', summary['hand_matches'], flush=True)
    report['paired_hand_differences'] = {}
    for name in VARIANTS:
        # All games have nearly the same sample size; use ratio of pooled counts
        # for primary means; paired game-average differences are supplementary.
        a, an = matched_by_model[name]
        b, bn = matched_by_model['current']
        delta = divide(a, an)-divide(b, bn)
        pooled = divide(weights@a, weights@an)-divide(weights@b, weights@bn)
        report['paired_hand_differences'][name] = dict(pooled_difference=float(a.sum()/an.sum()-b.sum()/bn.sum()),
            pooled_ci95=ci(pooled), game_mean_difference=float(np.nanmean(delta)),
            ci95=ci((weights@np.nan_to_num(delta))/ng))
    save(OUT/'final_summary.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['freeze', 'predict', 'calibrate', 'select', 'analysis'])
    p.add_argument('--role', choices=['calibration', 'threshold', 'final']); p.add_argument('--model', choices=MODELS)
    args = p.parse_args()
    if args.command == 'freeze': freeze()
    elif args.command == 'predict': predict(args.role, args.model)
    elif args.command == 'calibrate': calibrate()
    elif args.command == 'select': select()
    else: analysis()
