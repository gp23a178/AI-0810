"""Compile the prepared panel with Unity's existing project response file.

All compiler outputs stay in this report directory; no Unity cache is changed.
"""
from pathlib import Path
import json
import re
import subprocess

OUT = Path(__file__).resolve().parent
PROJECT = Path('D:/home/gp23a178/pifw_gui')
RSP = PROJECT/'Library/Bee/artifacts/1900b0aE.dag/Assembly-CSharp.rsp'
OUTPUT = OUT/'compile'
OUTPUT.mkdir(exist_ok=True)
lines = []
for line in RSP.read_text(encoding='utf-8-sig').splitlines():
    if line.startswith('-out:'):
        line = f'-out:"{OUTPUT / "Assembly-CSharp.dll"}"'
    elif line.startswith('-refout:'):
        line = f'-refout:"{OUTPUT / "Assembly-CSharp.ref.dll"}"'
    else:
        def path(match):
            value = match[1]
            if value == 'Assets/mahjong/MahjongPredictionPanel.cs':
                return f'"{OUT / "MahjongPredictionPanel.cs"}"'
            if value.startswith(('Assets/', 'Library/')):
                return f'"{PROJECT / value}"'
            return match[0]
        line = re.sub(r'"([^"]+)"', path, line)
    lines.append(line)
rsp = OUTPUT/'verify.rsp'
rsp.write_text('\n'.join(lines), encoding='utf-8')
compiler = Path('C:/Program Files/dotnet/sdk/9.0.321/Roslyn/bincore/csc.dll')
run = subprocess.run(['dotnet', str(compiler), '@'+str(rsp)], capture_output=True)
log = run.stdout.decode('utf-8', errors='replace') + run.stderr.decode('utf-8', errors='replace')
(OUT/'Unityコンパイル結果.txt').write_text(log, encoding='utf-8')
record_path = OUT/'実装確認.json'
record = json.loads(record_path.read_text(encoding='utf-8'))
record.update(unity_compilation_tested=True, unity_compilation_passed=run.returncode == 0,
              compiler_exit_code=run.returncode, unity_visual_tested=False)
record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
print(log[-4000:])
print('Compiler exit:', run.returncode)
raise SystemExit(run.returncode)
