#include "RULES_and_MAKE_MOVE.h"
#include <algorithm>
#include <vector>
#include <random>

#define EXT_PHASE 0         // 現在のフェーズ (0: 手札交換, 1: 賭け)
#define EXT_POT 1          // 場に出ているチップの総額（ポット）
#define EXT_CURRENT_BET 2  // 現在のターンでコールに必要な額
#define EXT_READY_PLAYER 4
#define EXT_READY_NUM 5
#define EXT_READY 6
#define EXT_CURRENT_TURN 15
#define EXT_MAX 16

// 表示する際のカードの見た目（54枚分を直書き）
string koma_display_object_poker[] = {
 " . ", // 0: 空地
 "As","2s","3s","4s","5s","6s","7s","8s","9s","Ts","Js","Qs","Ks",
 "Ah","2h","3h","4h","5h","6h","7h","8h","9h","Th","Jh","Qh","Kh",
 "Ad","2d","3d","4d","5d","6d","7d","8d","9d","Td","Jd","Qd","Kd",
 "Ac","2c","3c","4c","5c","6c","7c","8c","9c","Tc","Jc","Qc","Kc", " Jk", " J2"
};

// コマンドを使う際の名称
string koma_command_name_poker[] = {
 "", // 0: 空地
 "as","2s","3s","4s","5s","6s","7s","8s","9s","ts","js","qs","ks",
 "ah","2h","3h","4h","5h","6h","7h","8h","9h","th","jh","qh","kh",
 "ad","2d","3d","4d","5d","6d","7d","8d","9d","td","jd","qd","kd",
 "ac","2c","3c","4c","5c","6c","7c","8c","9c","tc","jc","qc","kc", "jo", "j2"
};

// アクセス権限の設定
int player_access_privileges_poker[] = { _TSV, _TSV, _TSV, _TSV, _AA, _AA, _AA, _AA, _ANA, _ANA, _AA, _AA, _AP_TOTAL };

// ① カゴを空っぽにする関数
void ready_allclear_poker(RULES_and_MAKE_MOVE& rrm) {
    for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {
        rrm.change_koma_data_ext(EXT_READY + i, 0);
    }
    rrm.change_koma_data_ext(EXT_READY_NUM, 0);
    rrm.change_koma_data_ext(EXT_READY_PLAYER, 0);
}

// ② 選ばれたカードがすでにかごに入っているか確認する関数 (入っていれば1)
int check_ready_action_poker(RULES_and_MAKE_MOVE& rrm, int koma_type) {
    for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {
        if (koma_type == rrm.get_koma_data_ext(EXT_READY + i)) {
            return 1;
        }
    }
    return 0;
}

// ③ かごに新しくカードを追加する関数
void add_ready_poker(RULES_and_MAKE_MOVE& rrm, int player_name, int koma_type) {
    rrm.change_koma_data_ext(EXT_READY + rrm.get_koma_data_ext(EXT_READY_NUM), koma_type);
    rrm.change_koma_data_ext(EXT_READY_NUM, rrm.get_koma_data_ext(EXT_READY_NUM) + 1);
    rrm.change_koma_data_ext(EXT_READY_PLAYER, player_name + 1);
}

// 手札をソートするヘルパー関数
void sort_hand_poker(RULES_and_MAKE_MOVE& rrm, int player) {
    std::vector<int> hand;
    int size = rrm.get_koma_data_size(player);
    for (int i = 0; i < size; i++) {
        hand.push_back(rrm.get_koma_type(player, i));
    }
    std::sort(hand.begin(), hand.end(), [](int a, int b) {
        int rank_a = (a - 1) % 13 + 1;
        int rank_b = (b - 1) % 13 + 1;
        if (rank_a == 1) rank_a = 14;
        if (rank_b == 1) rank_b = 14;
        if (rank_a != rank_b) return rank_a < rank_b;
        return a < b;
        });
    for (int i = 0; i < size; i++) {
        rrm.del_koma_data(hand[i], player);
    }
    for (int i = 0; i < size; i++) {
        rrm.add_koma_data(hand[i], player);
    }
}

void RULES_and_MAKE_MOVE::init_koma_array_poker()
{
    koma_display_object = koma_display_object_poker;
    koma_command_name = koma_command_name_poker;
    player_access_privileges = player_access_privileges_poker;
    koma_type_quantity = 55;
    koma_board_object_number.clear();
    for (int i = 0; i < 55; i++) {
        koma_board_object_number.push_back(i);
    }
    board_usage_flag = false;
    tm_put_te_all_permission_flag = true;
    move_te_permission_flag = true;
    play_comand_additional_information = { ' ', 'f', 'c', 'r' };
    play_comand_additional_information_quantity = (int)play_comand_additional_information.size();
    set_initial_tscore(100);
    set_max_phase(2);
    set_max_round(2);
}

void RULES_and_MAKE_MOVE::state_board_poker(int sb_debug)
{
    clear_koma_data_ext();
    for (int i = 0; i < EXT_MAX; i++) {
        set_koma_data_ext(0);
    }
    if (sb_debug == SD_SETBD) return;

    change_koma_data_ext(EXT_PHASE, 0);
    set_phase(0);
    change_koma_data_ext(EXT_POT, 0);
    change_koma_data_ext(EXT_CURRENT_BET, 1);
    change_koma_data_ext(EXT_CURRENT_TURN, _1P);

    for (int p = 0; p < 4; p++) {
        player_access_privileges[p] = _TSV;
    }

    // 前のラウンドのカードが残っている場合があるので、一旦全員の手札を空にする
    for (int p = 0; p <= get_player_num(); p++) {
        int size = get_koma_data_size(p);
        for (int i = 0; i < size; i++) {
            // 手札の一番上を消し続けることで空にする
            int card = get_koma_type(p, 0);
            del_koma_data(card, p);
        }
    }

    std::vector<int> deck;
    for (int i = 1; i <= 52; ++i) deck.push_back(i);

    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(deck.begin(), deck.end(), g);

    int idx = 0;
    for (int p = 0; p <= get_player_num(); p++) {
        // 山札(p=4)の場合は残りを全部入れる
        if (p == 4) {
            while (idx < 52) add_koma_data(deck[idx++], p);
            break;
        }

        // 1P〜4Pには5枚ずつ配る
        for (int i = 0; i < 5; ++i) {
            add_koma_data(deck[idx++], p);
        }
        sort_hand_poker(*this, p);
    }
}

bool RULES_and_MAKE_MOVE::legal_poker(TE mov, bool uw_flag)
{
    int current_phase = get_koma_data_ext(EXT_PHASE);
    if (mov.get_koma_type() == 54) return true;
    if (current_phase == 1) {
        if (mov.is_pass()) return false;
        int player = mov.get_player_name();
        int played_card = mov.get_koma_type();
        int card_index = -1;
        for (int i = 0; i < get_koma_data_size(player); ++i) {
            if (get_koma_type(player, i) == played_card) {
                card_index = i;
                break;
            }
        }
        if (card_index >= 3) return false;
        if (card_index == 2) {
            if (get_koma_data_ext(EXT_READY_NUM) >= 2) {
                return false;
            }
        }
    }
    else {
        if (mov.is_pass()) return true;
    }
    return true;
}

void RULES_and_MAKE_MOVE::Value_poker(int level)
{
    check_game_end();
    if (ed.is_end())
    {
        ed.set_win_value();
        return;
    }
    if (level != 0) {
        for (int pn = 0; pn < get_player_num(); ++pn) {
            ed.set_value(pn, 0);
        }
    }
    return;
}

bool RULES_and_MAKE_MOVE::put_TE_before_process_poker(TE mov)
{
    if (mov.is_pass()) {
        int current_turn = get_koma_data_ext(EXT_CURRENT_TURN);
        int current_phase = get_koma_data_ext(EXT_PHASE);
        if (mov.get_player_name() == current_turn) {
            ready_allclear_poker(*this);
            int next_turn = current_turn + 1;
            if (next_turn >= get_player_num()) {
                if (current_phase == 0) {
                    next_turn = 0;
                    change_koma_data_ext(EXT_PHASE, 1);
                    set_phase(1);
                    int initial_bet = 1;
                    int total_collected = 0;
                    for (int p = 0; p < get_player_num(); p++) {
                        total_collected += initial_bet;
                    }
                    change_koma_data_ext(EXT_POT, total_collected);
                    change_koma_data_ext(EXT_CURRENT_BET, 0);
                    for (int p = 0; p < 4; p++) change_koma_data_ext(EXT_READY + p, 0);
                    change_koma_data_ext(EXT_READY_PLAYER, 0);
                    change_koma_data_ext(EXT_READY_NUM, 0);
                }
            }
            change_koma_data_ext(EXT_CURRENT_TURN, next_turn);
        }
    }
    return true;
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_poker(TE mov)
{
    int player = mov.get_player_name();
    int current_turn = get_koma_data_ext(EXT_CURRENT_TURN);
    int current_phase = get_koma_data_ext(EXT_PHASE);
    int DECK_P = 4;
    if (player != current_turn) return true;
    if (mov.is_pass()) return true;

    if (mov.get_koma_type() == 54) {
        if (current_phase == 0) {
            change_koma_data_ext(EXT_READY_NUM, 0);
            change_koma_data_ext(EXT_READY_PLAYER, 0);
            for (int i = 0; i < 5; i++) {
                change_koma_data_ext(EXT_READY + i, 0);
            }
        }
        return true;
    }

    if (current_phase == 0) {
        int played_card = mov.get_koma_type();
        bool has_card = false;
        for (int i = 0; i < get_koma_data_size(player); ++i) {
            if (get_koma_type(player, i) == played_card) {
                has_card = true;
                break;
            }
        }
        if (!has_card) return true;
        if (check_ready_action_poker(*this, played_card) == 1) {
            int exchange_num = get_koma_data_ext(EXT_READY_NUM);
            for (int i = 0; i < exchange_num; i++) {
                int ready_card = get_koma_data_ext(EXT_READY + i);
                del_koma_data(ready_card, player);
                add_koma_data(ready_card, DECK_P);
                int current_p3_size = get_koma_data_size(DECK_P);
                for (int j = 0; j < current_p3_size - 1; j++) {
                    int top_card = get_koma_type(DECK_P, 0);
                    del_koma_data(top_card, DECK_P);
                    add_koma_data(top_card, DECK_P);
                }
            }
            for (int i = 0; i < exchange_num; i++) {
                int p3_size = get_koma_data_size(DECK_P);
                if (p3_size > 0) {
                    int draw_card = get_koma_type(DECK_P, p3_size - 1);
                    del_koma_data(draw_card, DECK_P);
                    add_koma_data(draw_card, player);
                }
            }
            ready_allclear_poker(*this);
            sort_hand_poker(*this, player);
            int next_turn = current_turn + 1;
            if (next_turn >= get_player_num()) {
                change_koma_data_ext(EXT_PHASE, 1);
                set_phase(1);
                change_koma_data_ext(EXT_CURRENT_TURN, 0);
                int initial_bet = 1;
                int total_collected = 0;
                for (int p = 0; p < get_player_num(); p++) {
                    total_collected += initial_bet;
                }
                change_koma_data_ext(EXT_POT, total_collected);
                change_koma_data_ext(EXT_CURRENT_BET, 0);
                for (int p = 0; p < 4; p++) change_koma_data_ext(EXT_READY + p, 0);
                change_koma_data_ext(EXT_READY_PLAYER, 0);
                change_koma_data_ext(EXT_READY_NUM, 0);
            }
            else {
                change_koma_data_ext(EXT_CURRENT_TURN, next_turn);
            }
        }
        else {
            add_ready_poker(*this, player, played_card);
        }
    }
    else if (current_phase == 1) {
        int played_card = mov.get_koma_type();
        int card_index = -1;
        for (int i = 0; i < get_koma_data_size(player); ++i) {
            if (get_koma_type(player, i) == played_card) {
                card_index = i;
                break;
            }
        }
        if (card_index == -1) return true;
        int current_pot = get_koma_data_ext(EXT_POT);
        int current_bet = get_koma_data_ext(EXT_CURRENT_BET);
        int my_paid = get_koma_data_ext(EXT_READY + player);

        if (card_index == 0) { // Fold
            int hand_num = get_koma_data_size(player);
            for (int i = 0; i < hand_num; i++) {
                int trash_card = get_koma_type(player, 0);
                del_koma_data(trash_card, player);
            }
        }
        else if (card_index == 1) { // Call
            int call_amount = current_bet - my_paid;
            current_pot += call_amount;
            change_koma_data_ext(EXT_READY + player, current_bet);
        }
        else if (card_index == 2) { // Raise
            int raise_amount = (current_bet - my_paid) + 1;
            current_pot += raise_amount;
            current_bet += 1;
            change_koma_data_ext(EXT_CURRENT_BET, current_bet);
            change_koma_data_ext(EXT_READY + player, current_bet);
            change_koma_data_ext(EXT_READY_PLAYER, player);
            int raise_count = get_koma_data_ext(EXT_READY_NUM);
            change_koma_data_ext(EXT_READY_NUM, raise_count + 1);
        }
        else { // セーフティ
            int call_amount = current_bet - my_paid;
            current_pot += call_amount;
            change_koma_data_ext(EXT_READY + player, current_bet);
        }

        change_koma_data_ext(EXT_POT, current_pot);

        int next_t = current_turn;
        while (true) {
            next_t = (next_t + 1) % 4;
            if (next_t == get_koma_data_ext(EXT_READY_PLAYER)) {
                change_koma_data_ext(EXT_CURRENT_TURN, 4);
                break;
            }
            if (get_koma_data_size(next_t) >= 5) {
                change_koma_data_ext(EXT_CURRENT_TURN, next_t);
                break;
            }
        }
    }
    return true;
}

int get_suit(int card) { return (card - 1) / 13; }
int get_rank(int card) { return (card - 1) % 13; }

int RULES_and_MAKE_MOVE::get_next_player_poker(int player_name)
{
    int current_phase = get_koma_data_ext(EXT_PHASE);
    if (current_phase == 1) {
        return get_koma_data_ext(EXT_CURRENT_TURN);
    }
    else {
        if (get_koma_data_ext(EXT_READY_PLAYER) != 0) {
            return get_koma_data_ext(EXT_READY_PLAYER) - 1;
        }
        return get_koma_data_ext(EXT_CURRENT_TURN);
    }
}

void RULES_and_MAKE_MOVE::check_game_end_poker()
{
    ed.init(get_player_num());
    if (get_koma_data_ext(EXT_CURRENT_TURN) != get_player_num()) {
        return;
    }

    std::vector<long long> final_scores(get_player_num(), 0);

    for (int pn = 0; pn < 4; ++pn) {
        int hand_size = get_koma_data_size(pn);
        if (hand_size < 5) continue;

        std::vector<int> cards;
        int suit_count[4] = { 0 };
        int card_count[15] = { 0 };

        for (int i = 0; i < hand_size; i++) {
            int card_id = get_koma_type(pn, i);
            int r = get_rank(card_id); // 0-12
            int s = get_suit(card_id);
            suit_count[s]++;

            int real_rank = r + 1; // 1 to 13
            if (real_rank == 1) real_rank = 14; // Aは最強(14)として扱う

            cards.push_back(real_rank);
            card_count[real_rank]++;
        }

        // A-2-3-4-5 の特殊ストレート判定用
        bool is_low_straight = false;
        if (card_count[14] > 0 && card_count[2] > 0 && card_count[3] > 0 && card_count[4] > 0 && card_count[5] > 0) {
            is_low_straight = true;
        }

        // カードを強い順（降順）にソート
        std::sort(cards.rbegin(), cards.rend());

        int pair_count = 0, three_count = 0, four_count = 0;
        int pair1 = 0, pair2 = 0, three1 = 0, four1 = 0;

        for (int r = 14; r >= 2; r--) {
            if (card_count[r] == 4) { four_count++; four1 = r; }
            else if (card_count[r] == 3) { three_count++; three1 = r; }
            else if (card_count[r] == 2) {
                pair_count++;
                if (pair1 == 0) pair1 = r; // 1つ目のペア（強い方）
                else if (pair2 == 0) pair2 = r; // 2つ目のペア（弱い方）
            }
        }

        bool is_flush = false;
        for (int s = 0; s < 4; s++) if (suit_count[s] >= 5) is_flush = true;

        bool is_straight = false;
        int straight_high = 0;
        int consecutive = 0;
        for (int r = 14; r >= 2; r--) {
            if (card_count[r] > 0) {
                if (consecutive == 0) straight_high = r;
                consecutive++;
                if (consecutive >= 5) {
                    is_straight = true;
                    break;
                }
            }
            else {
                consecutive = 0;
            }
        }
        if (is_low_straight && !is_straight) {
            is_straight = true;
            straight_high = 5; // A-2-3-4-5 の一番強いカードは5
        }

        // 役に使われていないキッカー（余ったカード）を抽出
        std::vector<int> kickers;
        for (int c : cards) {
            if (four_count > 0 && c == four1) continue;
            if (three_count > 0 && c == three1) continue;
            if (pair_count > 0 && (c == pair1 || c == pair2)) continue;
            kickers.push_back(c);
        }

        int rank = 1;
        std::vector<int> tie_breakers;

        // 役の判定と、比較に使うカードを順番にセット
        if (is_straight && is_flush) {
            rank = 9;
            tie_breakers.push_back(straight_high);
        }
        else if (four_count > 0) {
            rank = 8;
            tie_breakers.push_back(four1);
            tie_breakers.push_back(kickers[0]); // キッカー1枚
        }
        else if (three_count > 0 && pair_count > 0) {
            rank = 7;
            tie_breakers.push_back(three1);
            tie_breakers.push_back(pair1);
        }
        else if (is_flush) {
            rank = 6;
            for (int i = 0; i < 5; i++) tie_breakers.push_back(cards[i]); // 5枚全て比較
        }
        else if (is_straight) {
            rank = 5;
            tie_breakers.push_back(straight_high);
        }
        else if (three_count > 0) {
            rank = 4;
            tie_breakers.push_back(three1);
            for (int i = 0; i < 2; i++) tie_breakers.push_back(kickers[i]); // キッカー2枚
        }
        else if (pair_count >= 2) {
            rank = 3;
            tie_breakers.push_back(pair1);
            tie_breakers.push_back(pair2);
            tie_breakers.push_back(kickers[0]); // キッカー1枚
        }
        else if (pair_count == 1) {
            rank = 2;
            tie_breakers.push_back(pair1);
            for (int i = 0; i < 3; i++) tie_breakers.push_back(kickers[i]); // キッカー3枚
        }
        else {
            rank = 1;
            for (int i = 0; i < 5; i++) tie_breakers.push_back(cards[i]); // キッカー（ハイカード）5枚
        }

        // ▼ ビットシフトを使って、役と全てのキッカーを1つの大きな数値に圧縮 ▼
        long long score = (long long)rank << 20; // 役の強さを一番上の桁に
        int shift = 16;
        for (int t : tie_breakers) {
            score |= ((long long)t << shift); // 比較用カードを順番に下の桁へ格納
            shift -= 4;
        }

        final_scores[pn] = score;
    }

    // 最も高いスコアを出したプレイヤーを探す
    std::vector<int> winners;
    long long max_score = -1;

    for (int i = 0; i < 4; i++) {
        if (get_koma_data_size(i) < 5) continue;
        if (final_scores[i] > max_score) {
            max_score = final_scores[i];
            winners.clear();
            winners.push_back(i);
        }
        else if (final_scores[i] == max_score) {
            winners.push_back(i); // 完全にスコアが一致した場合は引き分け候補に追加
        }
    }

    int winner_id = 0;
    if (!winners.empty()) {
        winner_id = winners[0]; // 引き分け時は若い番号のプレイヤーが勝ち（ポーカーの暫定仕様）

        // Unity側に送るための「役の番号(1〜9)」をスコアから復元して0番目の箱に格納
        int hand_rank = (max_score >> 20) & 0xF;
        change_koma_data_ext(0, hand_rank);
    }
    else {
        change_koma_data_ext(0, 0); // 誰もいない場合
    }

    ed.set_win_player(winner_id);
}

void RULES_and_MAKE_MOVE::change_tscore_poker() {
    int winner = ed.get_win_player();
    int current_pot = get_koma_data_ext(EXT_POT);
    for (int i = 0; i < 4; i++) {
        int current_score = get_tscore(i);
        int paid = 1 + get_koma_data_ext(EXT_READY + i);
        current_score -= paid;
        if (i == winner) {
            current_score += current_pot;
        }
        // ※ここで 79 の上限制限を削除しています！
        if (current_score < 0) {
            current_score = 0;
        }
        set_tscore(i, current_score);
    }
}