"""Supplemental label sensitivity only; never changes forecasts or selection.

The primary frozen rule clears temporary furiten on draw-turn discard, not an
off-turn call. This deliberately broader alternative clears on every own
discard, to bound the effect of call/reset edge cases. It is not used to tune.
"""
from collections import Counter
import pifw_ron_arrow_audit as audit

original = audit.Oracle.on_discard
def broader_clear(self, seat):
    original(self, seat)
    self.temp[seat] = False
audit.Oracle.on_discard = broader_clear

selection = audit.read(audit.OUT/'selection.json')
chosen = selection['selected'] or selection['diagnostic_fallback']
stats, affected = Counter(), []
for game in audit.read(audit.OUT/'datasets.json')['final']:
    path = audit.OUT/'results/final'/(game['game_id']+'.json')
    if not path.exists():
        raise RuntimeError('Finish final forecasts before running this supplemental audit')
    saved = audit.read(path)
    # If the primary replay never preserved furiten at a no-draw discard,
    # these two state machines cannot diverge. Avoid replaying such games.
    if saved['counts'].get('offturn_call_furiten_preserved', 0):
        alternatives, _ = audit.replay(game)
        by_index = {p['state_index']: p for p in alternatives}
        stats['games_requiring_alternative_replay'] += 1
    else:
        by_index = {r['state_index']: r for r in saved['records']}
    changed = 0
    for r in saved['records']:
        alt = by_index[r['state_index']]
        assert alt['candidates'] == r['candidates']
        actual, alternate = set(r['truth']), set(alt['truth'])
        changed += len(actual ^ alternate)
        stats['changed_positive_to_negative'] += len(actual-alternate)
        stats['changed_negative_to_positive'] += len(alternate-actual)
        prediction = {t for t, s in zip(r['candidates'], r['scores'][chosen['family']])
                      if s+1e-12 >= chosen['threshold']}
        stats['alternative_tp'] += len(prediction & alternate)
        stats['alternative_fp'] += len(prediction-alternate)
        stats['alternative_fn'] += len(alternate-prediction)
    if changed:
        affected.append({'game_id': game['game_id'], 'changed_candidates': changed})
    stats['games'] += 1
    if stats['games'] % 25 == 0:
        print(dict(stats), flush=True)
audit.save(audit.OUT/'furiten_reset_sensitivity.json', {
    'primary_rule': 'frozen draw-turn discard reset; preserve off-turn call furiten',
    'alternative': 'broader reset on every own discard, including off-turn call',
    'not_used_for_selection': True, 'counts': dict(stats), 'affected_games': affected,
})
