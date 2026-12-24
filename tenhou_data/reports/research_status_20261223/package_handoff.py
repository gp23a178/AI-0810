"""Package planning documents; read production sources only to record hashes."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import zipfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
GUI = Path('D:/home/gp23a178/pifw_gui')
DELIVERY = Path('C:/Users/p-user/.codex/visualizations/2026/12/23/01a2a1b9-93c4-7b72-ab81-183c509a00ea/danger-display-handoff')
DELIVERY.mkdir(parents=True, exist_ok=True)
files = [ROOT/'pifw_progress.py', ROOT/'pifw_live.py', ROOT/'pifw_tehai_yosoku.py',
         GUI/'Assets/mahjong/MahjongPredictionPanel.cs', GUI/'Assets/kyoutuu/Koma_data.cs']
def hashes():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
before = hashes()
installed = json.loads((OUT/'gui_change.json').read_text(encoding='utf-8'))
panel = files[3]
assert before[str(panel)] == installed['installed_sha256']
document = OUT/'危険牌表示_変更手順と引き継ぎ.md'
prompt = OUT/'次チャット貼付用_危険牌表示.txt'
stages = ['予測不能', '四向聴以上', '三向聴', '二向聴', 'イーシャンテン', 'テンパイの可能性', '立直確認']
for p in (document, prompt):
    content = p.read_text(encoding='utf-8')
    assert all(s in content for s in stages)
    assert '未実装' in content
    assert '実装' in content and '指示' in content
assert 'HasCurrentPrediction' in document.read_text(encoding='utf-8')
after = hashes()
assert before == after
record = dict(created_utc=datetime.now(timezone.utc).isoformat(), mode='planning_only',
    production_sources_sha256=after, production_source_writes_performed=False,
    unchanged_during_packaging=before == after, current_panel_matches_previous_install=True,
    own_hand_arrows_implemented=False, exact_requested_labels_implemented=False,
    previous_seven_stage_display_already_installed=True,
    model_training_executed=False, model_inference_executed=False,
    evaluation_executed=False, unity_launched=False,
    stage_labels_requested=stages, next_chat_requires_user_implementation_instruction=True,
    warning_threshold_status='proposed_for_visual_prototype_not_validated',
    default_model='pifw_research_suit_base500_cal100')
manifest = OUT/'危険牌表示_計画作成時点.json'
manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
for source in (document, prompt, manifest):
    shutil.copy2(source, DELIVERY/source.name)
with zipfile.ZipFile(DELIVERY/'危険牌表示_引き継ぎ資料.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in (document, prompt, manifest):
        z.write(p, p.name)
print('Packaged planning documents. Production source files were read only.')
print(str(DELIVERY))
