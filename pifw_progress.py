"""Presentation of current hand shape; these stages do not predict future turns."""
from math import ceil
from statistics import median


def progress_display(distances=(), *, riichi=False, unavailable=False):
    """Use six pictures after removing the original lowest media stage.

    Non-public stages are exploratory estimates, not validated warnings. Use the
    farther stage when the middle two hypothetical hands straddle a boundary.
    """
    base = dict(progress_evaluated=False, progress_shanten=-1)
    if riichi:
        return dict(base, progress_stage=6, progress_label='立直を確認',
                    progress_short='テンパイの可能性', progress_source='public_riichi',
                    progress_detail='公開された立直を確認しました。どの牌でもロンされるという意味ではありません。')
    values = list(distances)
    if (unavailable or not values
            or any(type(value) is not int or value < 0 for value in values)):
        return dict(base, progress_stage=1, progress_label='まだ判断できません',
                    progress_short='予測不能', progress_source='unavailable',
                    progress_detail='情報が少ない、または今の手の形を推定できません。安全という意味ではありません。')
    distance = ceil(median(values))
    labels = {
        0: (6, 'テンパイの可能性（推定）', 'テンパイの可能性', '候補の手牌は、あと1枚で和了形になる形です。役やフリテンの確認が別に必要です。'),
        1: (5, 'イーシャンテン相当（推定）', 'イーシャンテン', '候補の手牌は、テンパイまで手の形をあと1段階進める必要があります。'),
        2: (4, '完成に近づいています（推定）', '二向聴', '候補の手牌は二向聴相当です。テンパイまで手の形をあと2段階進める必要があります。'),
        3: (3, '手の形が整い始めています（推定）', '三向聴', '候補の手牌は三向聴相当です。まだ組み合わせを整える段階です。'),
    }
    stage, label, short, detail = labels.get(distance, (
        2, '完成まで段階が残っています（推定）', '四向聴以上',
        '候補の手牌は四向聴以上です。手の形を整える必要があります。'))
    return dict(base, progress_stage=stage, progress_label=label, progress_short=short,
                progress_shanten=distance, progress_source='hypothetical_hand_shape',
                progress_detail=detail + ' 実際に必要なターン数の予測ではありません。')
