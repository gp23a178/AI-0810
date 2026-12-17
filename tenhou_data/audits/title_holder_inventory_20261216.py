"""Read-only archive census; no training, conversion, or model changes."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tenhou_data/audits/title_holder_inventory_20261216'
ID_RE = re.compile(r'(?P<id>(?P<date>20\d{6})(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8})')
TW_RE = re.compile(r'[&?]tw=([0-3])')
UN_RE = re.compile(rb'<UN\b[^>]*>')
GO_RE = re.compile(rb'<GO\b[^>]*>')


def dump_csv(path, records, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)


def write_report(summary, per_source, eligible):
    strict = [r for r in eligible if r['date_relation'] in ('on', 'after')]
    disputed = [r for r in eligible if r['date_relation'] not in ('on', 'after')]
    t, unique = summary['totals'], summary['unique_games']
    lines = [
        '# 天鳳位到達後の牌譜量調査（2026-12-16）', '',
        '追加学習・変換・分割の実行、GUI／engineの変更は行っていない。ZIPは展開せず読み取りのみ。', '',
        '## 結論', '',
        f'代表者が対局開始時に天鳳位だった完了済み四人打ちは **{summary["eligible_unique"]}独立対局・{summary["eligible_unique_rounds"]}局（INIT数、本場を含む）**。各代表者1対局ずつ。',
        f'公式達成日と日付も整合するものは **{len(strict)}対局・{sum(int(r["rounds"]) for r in strict)}局**。日付不整合の1対局を保留にする場合はこちらを使用する。',
        'COEDO緑・makit123・田園。のZIPには、代表者が天鳳位で開始した対局がない。昇段を決めた対局が十段で開始した場合、その対局は天鳳位期に含めない。', '',
        '## 判定方法', '',
        '- 全33 ZIPの全mjlogを読み、gzipを解凍したXMLの冒頭UNのdanを確認。代表者の段位コード20が対象。',
        '- 代表者はZIP内の視点席（ファイル名のtw）と名前で照合。同卓者の段位は一切選別条件にしない。',
        '- 藤井聡ふとのZIPでは代表席名は藤井聡太。ZIPの代表席として集計し、名前の違いはCSVに残した。',
        '- 対象30対局はXML全体の構文、INITの存在、終局結果のowariを確認した。',
        '- 同じ対局IDまたは非空XMLのSHA-256が一致するものを同じ独立対局として扱った。空データの一致で別対局を結合しない。',
        '- 公式達成日はdownload_manifest.csvと公式ランキングを照合。日付だけでは昇段前と昇段後を区別できない。', '',
        '## 全体量', '',
        '| 項目 | 件数 |', '|---|---:|',
        f'| ZIP内のmjlogファイル（重複・空を含む） | {t["mjlog_members"]:,} |',
        f'| 解凍後が空のファイル | {t["empty_members"]:,} |',
        f'| 非空で段位等のメタデータを確認した四人打ちファイル | {t["mjlog_members"] - t["empty_members"]:,} |',
        f'| 上記の重複除去後の対局 | {unique["four_player"]:,} |',
        f'| 代表者が天鳳位・完了済み（重複除去後） | {summary["eligible_unique"]:,} |',
        f'| 同上かつ公式達成日以降の日付 | {len(strict):,} |',
        f'| 参考：代表者が九段または十段の対局候補（重複除去後） | {unique["owner_rank18_19"]:,} |',
        f'| 参考：代表者が十段の対局候補（重複除去後） | {unique["owner_rank19"]:,} |', '',
        '九段・十段の件数はメタデータで数えた候補量であり、全件の学習用局面変換・完全性審査は今回行っていない。',
        '空の6,711ファイルはn10に含まれる元データで、ZIP自体の破損とは異なる。元ファイルの削除や修復はしていない。', '',
        '## archive別', '',
        '| n | 代表者 | ZIP内ファイル数 | 空 | 天鳳位開始 | 日付も整合 |', '|---:|---|---:|---:|---:|---:|',
    ]
    for r in per_source:
        n = int(re.search(r'_n(\d+)', r['zip_filename']).group(1))
        matching = r['owner_rank20_date_on'] + r['owner_rank20_date_after']
        lines.append(f'| {n} | {r["player"]} | {r["mjlog_members"]:,} | {r["empty_members"]:,} | {r["eligible"]} | {matching} |')
    lines += ['', '## 日付の不整合', '']
    for r in disputed:
        lines.append(f'- {r["player"]}：公式達成日 {r["achievement_date"]}、牌譜ID上の日付 {r["game_date"]}、開始時段位20。ID `{r["game_id"]}`。記録の差の原因は未確定で、厳格に日付を揃える用途では保留にする。')
    lines += [
        '', '## 配分の提案（未実行）', '',
        '天鳳位期29対局を80%・10%・10%にすると学習23・開発3・最終評価3対局しかなく、信頼できる学習比較には少なすぎる。同じ対局から大量の局面を切り出しても独立対局数は増えない。',
        '推奨は九段・十段期を主データにし、学習候補80%・開発10%・最終評価10%を対局単位で固定すること。天鳳位期は主学習に混ぜず、別条件の参考評価として扱う。ただし過去使用済み対局を新しい最終評価とは呼ばない。',
        f'九段・十段の候補{unique["owner_rank18_19"]:,}対局を単純計算すれば約41,100・5,140・5,140対局。ただし過去の学習／選択／評価履歴との照合と利用可能性の審査後に実数を決める。過去使用分を無作為に新しい評価側へ振り直さない。',
        'この80%は学習用の候補プールを指し、1回で全てを学習する提案ではない。1実験は従来どおり100学習対局・最大32局面／対局などで、準備から結果まで60分以内を守る。評価プールからも必要な固定部分集合を切り出して使用する。',
        'モデルや特徴の選択には開発側を繰り返し使い、最終評価の正解は選択後の確認まで開かない。条件を変えた追加研究では、以前の最終評価を開発扱いに移したうえで別の未使用対局を確保する。',
        '同じ対局の異なる席・複数局・複数局面は必ず同じ分割にまとめ、信頼区間も対局単位の再標本化等で対局内の依存を考慮する。代表者・段位期・年代・ルール条件の偏りを確認する。',
        '天鳳位になった後だけを主学習に使う方針を厳守するなら、現在のZIPだけでは足りず、別の達成後牌譜の追加収集が先になる。今回追加ダウンロードは行っていない。', '',
        '## 過去使用について', '',
        f'天鳳位30対局のうち{summary["eligible_unique_previously_referenced"]}対局のIDは既存の研究記録に登場する。これは除外一覧等も含む検索であり、それだけで学習・評価済みとは断定しない。逆に、検索に現れないことだけでも未使用を保証しない。今回は過去使用履歴を確定した新しい分割表は作っていない。',
        '局面データの生成や予測正解の比較はしておらず、対象量と分割方針を確認した調査である。', '',
        '## 根拠ファイル', '',
        '- per_archive.csv：全33 archiveの内訳。',
        '- eligible_games.csv：天鳳位開始30対局のID、席、段位、日付、XMLハッシュ。',
        '- summary.json：集計・重複除去・異常の記録。',
        '- [天鳳公式ランキング](https://tenhou.net/ranking.html)',
        '- [mjlog段位コード表](https://kyphd.github.io/renow-docs/renow/mjlog/#dan)', '',
    ]
    (OUT / '調査結果.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    started = time.monotonic()
    sources = list(csv.DictReader((ROOT / 'tenhou_data/download_manifest.csv').open(encoding='utf-8-sig')))
    OUT.mkdir(parents=True, exist_ok=True)
    # A game ID may appear with several viewing seats. XML-identical copies also
    # belong to the same independent game even when the filename differs.
    parents = []
    by_id, by_xml = {}, {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[b] = a

    def identity(gid, digest):
        i = len(parents)
        parents.append(i)
        if gid:
            if gid in by_id:
                union(i, by_id[gid])
            else:
                by_id[gid] = i
        # Empty mjlog placeholders are not duplicate games merely because their
        # (empty) contents match. Their IDs must remain distinct.
        if digest:
            if digest in by_xml:
                union(i, by_xml[digest])
            else:
                by_xml[digest] = i
        return i

    per_source, eligible, errors, unknowns, aliases = [], [], [], [], []
    groups = {k: [] for k in ('all', 'four_player', 'date_after', 'date_on', 'owner_rank20', 'eligible', 'owner_rank18_19', 'owner_rank19', 'any_rank20')}
    for source in sorted(sources, key=lambda r: int(re.search(r'_n(\d+)', r['zip_filename']).group(1))):
        counters = Counter()
        dates, ranks = [], Counter()
        achieved = source['achievement_date'].replace('-', '')
        with ZipFile(ROOT / source['local_path']) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith('.mjlog'):
                    continue
                counters['mjlog_members'] += 1
                gid_match = ID_RE.search(info.filename)
                gid = gid_match.group('id').lower() if gid_match else ''
                date = gid_match.group('date') if gid_match else ''
                relation = ('before' if date < achieved else 'on' if date == achieved else 'after') if date else 'unknown'
                counters['date_' + relation] += 1
                if date:
                    dates.append(date)
                else:
                    unknowns.append({'source': source['zip_filename'], 'member': info.filename})
                try:
                    payload = z.read(info)
                    xml = gzip.decompress(payload) if payload.startswith(b'\x1f\x8b') else payload
                    digest = hashlib.sha256(xml).hexdigest() if xml.strip() else ''
                    i = identity(gid, digest)
                    groups['all'].append(i)
                    if not xml.strip():
                        counters['empty_members'] += 1
                        continue
                    un = next((ET.fromstring(m.group()) for m in UN_RE.finditer(xml) if b'dan=' in m.group()), None)
                    gm = GO_RE.search(xml)
                    go = ET.fromstring(gm.group()) if gm else None
                    if un is None or go is None:
                        raise ValueError('Missing opening UN/dan or GO')
                    names = [unquote(un.get('n' + str(j), '')) for j in range(4)]
                    dans = [int(v) for v in un.get('dan', '').split(',')]
                    four_player = len(dans) == 4 and not (int(go.get('type', '0')) & 16)
                    tm = TW_RE.search(info.filename)
                    exact = [j for j, name in enumerate(names) if name == source['player']]
                    seat = int(tm.group(1)) if tm else exact[0] if len(exact) == 1 else None
                    if seat is None:
                        raise ValueError('Cannot identify archive representative seat')
                    if tm and exact and seat not in exact:
                        raise ValueError('tw seat conflicts with representative name')
                    if names[seat] != source['player']:
                        aliases.append({'source': source['zip_filename'], 'member': info.filename, 'name': names[seat], 'date': date, 'rank': dans[seat]})
                    rank = dans[seat]
                    ranks[str(rank)] += 1
                    if not four_player:
                        counters['not_four_player'] += 1
                        continue
                    groups['four_player'].append(i)
                    if relation in ('after', 'on'):
                        groups['date_' + relation].append(i)
                    if rank in (18, 19):
                        groups['owner_rank18_19'].append(i)
                        counters['owner_rank18_19'] += 1
                    if rank == 19:
                        groups['owner_rank19'].append(i)
                    if 20 in dans:
                        groups['any_rank20'].append(i)
                        counters['any_rank20'] += 1
                    if rank == 20:
                        groups['owner_rank20'].append(i)
                        counters['owner_rank20'] += 1
                        counters['owner_rank20_date_' + relation] += 1
                        root = ET.fromstring(xml)
                        inits = sum(e.tag == 'INIT' for e in root)
                        completed = any('owari' in e.attrib for e in root if e.tag in ('AGARI', 'RYUUKYOKU'))
                        if relation not in ('on', 'after'):
                            counters['rank20_outside_date_rule'] += 1
                        if not inits or not completed:
                            counters['rank20_incomplete'] += 1
                        else:
                            groups['eligible'].append(i)
                            counters['eligible'] += 1
                            eligible.append(dict(source_zip=source['zip_filename'], player=source['player'], achievement_date=source['achievement_date'], member=info.filename, game_id=gid, game_date=date, date_relation=relation, owner_seat=seat, owner_name=names[seat], owner_rank=rank, other_ranks=','.join(str(v) for j, v in enumerate(dans) if j != seat), go_type=go.get('type'), rounds=inits, xml_sha256=digest, group_index=i))
                except Exception as exc:
                    counters['errors'] += 1
                    errors.append({'source': source['zip_filename'], 'member': info.filename, 'error': repr(exc)})
        row = dict(zip_filename=source['zip_filename'], player=source['player'], achievement_date=source['achievement_date'], earliest=min(dates) if dates else '', latest=max(dates) if dates else '', rank_counts=json.dumps(ranks, sort_keys=True), **{k: counters[k] for k in ('mjlog_members', 'empty_members', 'date_before', 'date_on', 'date_after', 'date_unknown', 'owner_rank20', 'owner_rank20_date_on', 'owner_rank20_date_after', 'eligible', 'owner_rank18_19', 'any_rank20', 'errors', 'not_four_player', 'rank20_outside_date_rule', 'rank20_incomplete')})
        per_source.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    group_counts = {k: len({find(i) for i in values}) for k, values in groups.items()}
    selected = {}
    for row in eligible:
        group = find(row.pop('group_index'))
        row['independent_group'] = group
        selected.setdefault(group, row)
    # Membership only: past result labels and predictions are not opened here.
    historical_ids = set()
    historical_files = []
    for base in (ROOT / 'tenhou_data/experiments', ROOT / 'tenhou_data/audits'):
        for path in base.rglob('*'):
            if not path.is_file() or OUT == path.parent or path.suffix.lower() not in ('.json', '.csv', '.jsonl', '.txt', '.md') or path.stat().st_size > 50 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding='utf-8-sig')
            except (UnicodeError, OSError):
                continue
            ids = {m.group('id').lower() for m in ID_RE.finditer(text)}
            if ids:
                historical_ids.update(ids)
                historical_files.append(str(path.relative_to(ROOT)))
    for row in eligible:
        row['referenced_in_previous_records'] = row['game_id'] in historical_ids
    summary = dict(created_at=datetime.now().astimezone().isoformat(), definition='Representative starts a completed four-player game at dan=20; no rank restriction on other seats. Achievement game starting at dan=19 is excluded. Rank=20 is authoritative even if the filename date precedes the official listed achievement date; date disagreements are reported separately.', source_manifest_sha256=hashlib.sha256((ROOT / 'tenhou_data/download_manifest.csv').read_bytes()).hexdigest(), sources=len(sources), totals={k: sum(r[k] for r in per_source) for k in per_source[0] if isinstance(per_source[0][k], int)}, unique_games=group_counts, eligible_unique=len(selected), eligible_unique_rounds=sum(r['rounds'] for r in selected.values()), eligible_unique_previously_referenced=sum(r['game_id'] in historical_ids for r in selected.values()), eligible_unique_not_found_in_previous_text_records=sum(r['game_id'] not in historical_ids for r in selected.values()), history_scan_scope='IDs in JSON/CSV/JSONL/TXT/MD files <=50 MiB under experiments and audits; missing records or unrecorded uses cannot be ruled out. Not a formal untouched-test certificate.', historical_id_count=len(historical_ids), historical_files=historical_files, unknown_date_members=unknowns, representative_alias_count=len(aliases), representative_aliases=aliases[:100], errors=errors, elapsed_seconds=time.monotonic() - started)
    dump_csv(OUT / 'per_archive.csv', per_source, list(per_source[0]))
    if eligible:
        dump_csv(OUT / 'eligible_games.csv', eligible, list(eligible[0]))
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, per_source, eligible)
    print('SUMMARY', json.dumps({k: v for k, v in summary.items() if k not in ('historical_files', 'representative_aliases', 'errors')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
