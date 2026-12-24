"""Prepare a reviewable update of the active Windows Unity panel."""
from pathlib import Path
import difflib
import hashlib
import json

OUT = Path(__file__).resolve().parent
SOURCE = Path('D:/home/gp23a178/pifw_gui/Assets/mahjong/MahjongPredictionPanel.cs')
original_bytes = SOURCE.read_bytes()
original = original_bytes.decode('utf-8-sig')
text = original


def replace(old, new):
    global text
    assert text.count(old) == 1, repr(old)
    text = text.replace(old, new)


replace('        public int danger_index;', '''        public int danger_index;
        public int progress_stage;
        public string progress_label;
        public string progress_short;
        public string progress_detail;''')
replace('MusicPriority = { 7, 6, 5, 1, 2, 4, 3 }', 'MusicPriority = { 7, 6, 5, 4, 3, 2, 1 }')
replace('displayedSize > concealedSize', 'displayedSize != concealedSize')
replace('            tiles[i] = $"{TileName(r.tile - 1)} {r.probability:P1}";',
        '            tiles[i] = $"{TileName(r.tile - 1)}（候補内 {r.hypothesis_hits}/{entry.risk_trials}組）";')
replace('return "ロン仮説・打牌別  "', 'return "ロンされる牌の候補〈試験表示〉  "')
start = text.index('    private static int DangerStage(int points)')
end = text.index('    private void LoadDangerMedia()', start)
text = text[:start] + '''    // Stage 1 is the sole unknown picture. Progress is hand shape, not turns.
    private static int ProgressStage(Opponent entry)
    {
        return entry != null && entry.progress_stage >= 1 && entry.progress_stage <= 7
            ? entry.progress_stage : 1;
    }

    private bool HasCurrentPrediction => prediction != null && desired != null
        && displayed != null && displayed.round == desired.round && displayed.json == desired.json
        && string.IsNullOrEmpty(error);

''' + text[end:]
replace('DangerStage(opponent.danger_index)', 'ProgressStage(opponent)')
replace('|| roundEnded || prediction == null)', '|| roundEnded || !HasCurrentPrediction)')
replace('        AudioClip next = dangerTracks[stage - 1];', '''        if (stage < 1 || stage > dangerTracks.Length)
        {
            StopDangerMusic();
            return;
        }
        AudioClip next = dangerTracks[stage - 1];''')
replace('            dangerTracks[stage - 1].LoadAudioData();',
        '            if (dangerTracks[stage - 1] != null)\n                dangerTracks[stage - 1].LoadAudioData();')
replace('badgeValueStyle = new GUIStyle(tileStyle) { fontSize = 24, fontStyle = FontStyle.Bold };',
        'badgeValueStyle = new GUIStyle(tileStyle) { fontSize = 16, fontStyle = FontStyle.Bold, wordWrap = true };')
replace('            int points = prediction.opponents[offset - 1].danger_index;',
        '            Opponent entry = prediction.opponents[offset - 1];\n            int stage = HasCurrentPrediction ? ProgressStage(entry) : 1;')
replace('badges[DangerStage(points) - 1]', 'badges[stage - 1]')
replace('            string value = $"{points:+0;-0;0}点";',
        '            string value = !HasCurrentPrediction ? "更新中" : entry.progress_short ?? "予測不能";')
replace('const float cellHeight = 91f;', 'const float cellHeight = 71f;')
replace('            GUI.Label(new Rect(cell.x, cell.y + 71f, cellWidth, 20f), $"{entry.tile_support[tile]:P0}", tileStyle);\n', '')
replace('        if (prediction != null)\n        {\n            int next = GUILayout.Toolbar',
        '        if (prediction != null && (roundEnded || HasCurrentPrediction))\n        {\n            int next = GUILayout.Toolbar')
replace('            GUILayout.Label($"保有の推定割合（1枚以上）／ 仮手牌{prediction.search_samples}組", labelStyle);',
        '            GUILayout.Label($"候補手牌（{entry.concealed_size}枚・推定）", labelStyle);')
start = text.index('            string pace = entry.turn_estimate')
end = text.index('            if (entry.routes', start)
text = text[:start] + '''            GUILayout.Label(entry.progress_label ?? "まだ判断できません", labelStyle);
            GUILayout.Label(entry.progress_detail ?? "予測を更新してください。", labelStyle);
            GUILayout.Label("進行度は試験表示です。危険牌の的中精度は確認目標に達していません。", labelStyle);
''' + text[end:]
replace('        if (prediction == null && error == null)',
        '        if ((prediction == null || (!roundEnded && !HasCurrentPrediction)) && error == null)')
assert 'DangerStage(' not in text
assert ':P0}' not in text and ':P1}' not in text
assert 'string pace' not in text and 'points:+0' not in text
assert text.count('{') == text.count('}')
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'MahjongPredictionPanel.before.cs').write_bytes(original_bytes)
(OUT/'MahjongPredictionPanel.cs').write_text(text, encoding='utf-8-sig', newline='')
(OUT/'Unity表示変更.diff').write_text(''.join(difflib.unified_diff(
    original.splitlines(True), text.splitlines(True), fromfile=str(SOURCE),
    tofile='MahjongPredictionPanel.cs (progress display)')), encoding='utf-8')
metadata = dict(target=str(SOURCE), original_sha256=hashlib.sha256(original_bytes).hexdigest(),
                prepared_sha256=hashlib.sha256((OUT/'MahjongPredictionPanel.cs').read_bytes()).hexdigest(),
                installed=False, unity_runtime_tested=False)
(OUT/'gui_change.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print('Prepared GUI update and diff.')
