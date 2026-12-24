#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	SpadesA = 1,Spades2,Spades3,  Spades4,  Spades5,  Spades6,  Spades7,  Spades8,  Spades9,  SpadesT,  SpadesJ,  SpadesQ,  SpadesK,
	HeartsA,  Hearts2,  Hearts3,  Hearts4,  Hearts5,  Hearts6,  Hearts7,  Hearts8,  Hearts9,  HeartsT,  HeartsJ,  HeartsQ,  HeartsK,
	DiamondsA,Diamonds2,Diamonds3,Diamonds4,Diamonds5,Diamonds6,Diamonds7,Diamonds8,Diamonds9,DiamondsT,DiamondsJ,DiamondsQ,DiamondsK,
	ClubsA,   Clubs2,   Clubs3,   Clubs4,   Clubs5,   Clubs6,   Clubs7,   Clubs8,   Clubs9,   ClubsT,   ClubsJ,   ClubsQ,   ClubsK,
	Joker,Joker2,
	TOTAL
} KTS;

vector<int> koma_board_object_number_millionaire = { 
	SpadesA,  Spades2,  Spades3,  Spades4,  Spades5,  Spades6,  Spades7,  Spades8,  Spades9,  SpadesT,  SpadesJ,  SpadesQ,  SpadesK,
	HeartsA,  Hearts2,  Hearts3,  Hearts4,  Hearts5,  Hearts6,  Hearts7,  Hearts8,  Hearts9,  HeartsT,  HeartsJ,  HeartsQ,  HeartsK,
	DiamondsA,Diamonds2,Diamonds3,Diamonds4,Diamonds5,Diamonds6,Diamonds7,Diamonds8,Diamonds9,DiamondsT,DiamondsJ,DiamondsQ,DiamondsK,
	ClubsA, Clubs2, Clubs3, Clubs4, Clubs5, Clubs6, Clubs7, Clubs8, Clubs9, ClubsT, ClubsJ, ClubsQ, ClubsK, Joker, Joker2};//処理における駒の名前
string koma_display_object_millionaire[] = {
	"As","2s","3s","4s","5s","6s","7s","8s","9s","Ts","Js","Qs","Ks",
	"Ah","2h","3h","4h","5h","6h","7h","8h","9h","Th","Jh","Qh","Kh",
	"Ad","2d","3d","4d","5d","6d","7d","8d","9d","Td","Jd","Qd","Kd",
	"Ac","2c","3c","4c","5c","6c","7c","8c","9c","Tc","Jc","Qc","Kc", "jo", "j2"};	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_millionaire[] = {
	"as","2s","3s","4s","5s","6s","7s","8s","9s","ts","js","qs","ks",
	"ah","2h","3h","4h","5h","6h","7h","8h","9h","th","jh","qh","kh",
	"ad","2d","3d","4d","5d","6d","7d","8d","9d","td","jd","qd","kd",
	"ac","2c","3c","4c","5c","6c","7c","8c","9c","tc","jc","qc","kc", "jo", "j2"};	//コマンドを使う際の駒の名称 ※半角全角何2文字(boardを使用しないゲームの場合)
int player_access_privileges_millionaire[] = { _TSV, _TSV, _TSV, _TSV, _AA, _AA, _AA, _AA, _ANA, _ANA, _AA, _AA, _AP_TOTAL };


void RULES_and_MAKE_MOVE::init_koma_array_millionaire() {

	koma_board_object_number = koma_board_object_number_millionaire;
	koma_display_object = koma_display_object_millionaire;
	koma_command_name = koma_command_name_millionaire;
	player_access_privileges = player_access_privileges_millionaire;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = false; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

#define KOMA_TYPE_QUANTITY 15

#define EXT_TURN_END 0		// 0以外:ターンの終了(先に出す権利のあるplayer+1) 0:それ以外の通常時
#define EXT_TRICK_PLAYER 1		// 0以外:場で最も強いカードを出している player + 1 0:場にカードが出ていない場合
#define EXT_REVOLUTION 2		//盤面の革命状態（0 or 1）
#define EXT_CARDS_COMBINATION 3		//カードの組み合わせの種類	(0 or 1 or 2) 0＝指定無し（盤面無し）　1＝同強さ複数　2＝階段
#define EXT_READY_PLAYER 4		// 0以外:提出中のプレイヤ 0:通常時
#define EXT_READY_NUM 5		//同時出しするカード数
#define EXT_READY 6		//提出するカード(待機状態)のコマデータ（データ数変動）

int ext_num = 15;
int max_card_num = 12;

void ready_allclear(RULES_and_MAKE_MOVE& rmm) {
	for (int i = 0; i < rmm.get_koma_data_ext(EXT_READY_NUM); i++) {
		rmm.change_koma_data_ext(EXT_READY + i, 0);													//現在の待機カードを待機状態を解除
	}
	rmm.change_koma_data_ext(EXT_READY_NUM, 0);														//待機カード枚数を0に変更
}

void ready_card_sort(RULES_and_MAKE_MOVE& rmm) {				//待機カードのソート　（主に階段用）
	int kari_oki = 0;

	if (rmm.get_koma_data_ext(EXT_READY_NUM) > 1) {									//待機カードが2枚以上の場合、
		for (int i = 0; i < (rmm.get_koma_data_ext(EXT_READY_NUM) - 1); i++) {							// i 0〜待機カード数-1
			for (int k = i + 1; k < rmm.get_koma_data_ext(EXT_READY_NUM); k++) {						// k i〜待機カード数
				if (rmm.get_koma_data_ext(EXT_READY + i) > rmm.get_koma_data_ext(EXT_READY + k)) {			//ソート
					kari_oki = rmm.get_koma_data_ext(EXT_READY + i);
					rmm.change_koma_data_ext(EXT_READY + i, rmm.get_koma_data_ext(EXT_READY + k));
					rmm.change_koma_data_ext(EXT_READY + k, kari_oki);
				}
			}
		}
	}
}

bool is_same_mark(int koma_type, int koma_type2) {						//カードの記号が一致するかのチェック　(一致:1 , 不一致;-1)
	if (((koma_type - 1) / 13) == ((koma_type2 - 1) / 13))  
		return true;
	return false;
}

int check_ready_action(RULES_and_MAKE_MOVE& rmm, int koma_type) {							//行動カードが待機状態かどうかチェックする関数
	for (int i = 0; i < rmm.get_koma_data_ext(EXT_READY_NUM); i++) {
		if (koma_type == rmm.get_koma_data_ext(EXT_READY + i)) {
			return 1;
		}
	}
	return 0;
}

bool is_joker(int koma_type) {
	if (koma_type == Joker || koma_type == Joker2)
		return true;
	else
		return false;
}
int check_card_strength(int koma_type) {
	// カードがジョーカーの場合、他のどのカードよりも強い値（例: 99）を返す
	if (is_joker(koma_type)) {
		return 99;
	}

	int i = 0;
	i = ((koma_type + 10) % 13);
	return i;
}

std::vector<int>millionaire_card_comlist;
#if IIG_MODE
std::vector<vector<vector<int>>> trash_card_list;
std::vector<vector<vector<int>>> millionaire_card_list;
#endif

//int card_01list_1P_view_flag = RM_IIG_1P_VIEW_FLAG;		//1のときは1Pの手札もログ出力

#if IIG_MODE
void trash_card(RULES_and_MAKE_MOVE& rmm, int player,bool is_pass = false) {
	// player変数をそのままインデックスとして使用

	// --- 履歴リストの更新 ---
	int current_size = trash_card_list[player].size();
	trash_card_list[player].resize(current_size + 1);
	trash_card_list[player][current_size].resize(TOTAL);

	// 前のターンの状態をコピー
	trash_card_list[player][current_size] = trash_card_list[player][current_size - 1];

	// --- 手札リストの更新 ---
	int m_size = millionaire_card_list[player].size();
	millionaire_card_list[player].resize(m_size + 1);
	millionaire_card_list[player][m_size].resize(TOTAL);

	// 前のターンの状態をコピー
	millionaire_card_list[player][m_size] = millionaire_card_list[player][m_size - 1];

	if (!is_pass) {
	// --- 今回出したカードを更新 ---
		for (int i = 0; i < rmm.get_koma_data_size(TRICK); i++) {
			int card_idx = rmm.get_koma_type(TRICK, i) - 1;

			// 範囲外なら無視するガード処理を追加 
			if (card_idx < 0 || card_idx >= (TOTAL)) {
				// ジョーカーや不正な値の場合は書き込まない
				continue;
			}


			// 捨て札に追加
			trash_card_list[player][current_size][card_idx] = 1;
			// 手札から削除
			millionaire_card_list[player][current_size][card_idx] = 0;
		}
	}
}

#else
// IIG_MODE が 0 のときは「何もしない関数」として定義しておく
void trash_card(RULES_and_MAKE_MOVE& rmm, int player, bool is_pass = false) {
	// 何もしない
}
#endif

#if IIG_MODE
void trash_card_print() {
	int start_t = 1;
	//int start_t = RM_IIG_NN_INPUT_HALF;
	int n = RM_IIG_NN_INPUT_HALF;		//1試行回数あたりのループ数
	int player_num = (int)trash_card_list.size();

	FILE* fp;

	int dump_first_time = 0;  // 初回フラグ
	// ファイルが存在するかを確認
#ifdef __GNUC__
	if ((fp = fopen("dump.csv", "r")) == NULL) {
#else
	if (fopen_s(&fp, "dump.csv", "r") != 0) {
#endif
		dump_first_time = 1;  // ファイルが存在しなければ初回としてフラグを立てる
	}
	else {
		fclose(fp);  // ファイルが存在するなら閉じる
	}

#ifdef __GNUC__
	if ((fp = fopen("dump.csv", "a")) == NULL) {
#else
	if (fopen_s(&fp, "dump.csv", "a") != 0) {
#endif
		std::fprintf(stderr, "dump.csv can not open\n");
		return;
	}
	if (dump_first_time == 1) {
		std::fprintf(fp, "0\n");
	}
	if (trash_card_list.empty() || trash_card_list[0].empty()) {
		// データがないなら何もせずファイルを閉じて帰る
		fclose(fp);
		return;
	}
	std::fprintf(fp, "%d\n", ((int)trash_card_list[0].size() - start_t));

	for (int w = start_t; w < (int)trash_card_list[0].size(); w++) {

		//  全プレイヤーの履歴を出力 
		for (int p = 0; p < player_num; ++p) {
			// 履歴 (5ターン分)
			for (int i = w - n; i < w - n + 5; i++) {
				if (i >= 0 && i < trash_card_list[p].size()) {
					// データがある場合：中身を出力
					for (int k = 0; k < (int)trash_card_list[p][i].size(); k++) {
						if (p == 0 && i == w - n && k == 0) // 行の先頭
							std::fprintf(fp, "%d", trash_card_list[p][i][k]);
						else
							std::fprintf(fp, ",%d", trash_card_list[p][i][k]);
					}
				}
				else {
					// データがない場合（パスなどで履歴が短い時）：0で埋める
					for (int k = 0; k < (TOTAL - 1); k++) {
						if (p == 0 && i == w - n && k == 0)
							std::fprintf(fp, "0");
						else
							std::fprintf(fp, ",0");
					}
				}
			}
		}

		// ▼▼▼ 全プレイヤーの手札情報等を出力 ▼▼▼
		for (int p = 0; p < player_num; ++p) {
			// VIEW_FLAGや正解ラベルの扱いによって調整してください
			// 今回はシンプルに全員分出す例
			if (p == 0 && RM_IIG_1P_VIEW_FLAG == 0) continue; // 1Pを見せない設定ならスキップ

			if ((w - 1) >= 0 && (w - 1) < millionaire_card_list[p].size()) {
				for (int i = 0; i < (int)millionaire_card_list[p][w - 1].size(); i++) {
					std::fprintf(fp, ",%d", millionaire_card_list[p][w - 1][i]);
				}
			}
			else {
				// データがない場合は0埋め
				for (int i = 0; i < (TOTAL - 1); i++) {
					std::fprintf(fp, ",0");
				}
			}
		}
		std::fprintf(fp, ",0,0\n");
	}
	fclose(fp);
}
#else
// IIG_MODE が 0 のときは「何もしない関数」として定義しておく
void trash_card_print() {
	// 何もしない
}
#endif


void mv_trick_to_discard(RULES_and_MAKE_MOVE & rrm) {
	for (int i = 0; i < rrm.get_koma_data_size(TRICK); i++) {
		rrm.add_koma_data(rrm.get_koma_type(TRICK, i), DISCARD);	//盤面カードを捨て札に移動
	}
	rrm.Clear_player(TRICK);
	rrm.change_koma_data_ext(EXT_TRICK_PLAYER, 0);
}

void mv_ready_to_trick(RULES_and_MAKE_MOVE & rrm, TE & mov) {
	for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {	//盤面カードに待機カードのコマデータを移す
		rrm.add_koma_data(rrm.get_koma_data_ext(EXT_READY + i), TRICK);//盤面に待機状態のカードを追加
		rrm.del_koma_data(rrm.get_koma_data_ext(EXT_READY + i), mov.get_player_name());	//プレイヤーの手札から待機状態カードを削除
		rrm.change_koma_data_ext(EXT_READY + i, 0);						//待機カード情報は初期化
	}
	rrm.change_koma_data_ext(EXT_READY_NUM, 0);
	rrm.change_koma_data_ext(EXT_READY_PLAYER, 0);
	rrm.change_koma_data_ext(EXT_TRICK_PLAYER, mov.get_player_name() + 1);
	rrm.change_koma_data_ext(EXT_TURN_END, 0);
}

int count_ready_joker(RULES_and_MAKE_MOVE & rrm) //待機状態にあるジョーカーの枚数をカウント
{
	int result = 0;
	for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {	//盤面カードに待機カードのコマデータを移す
		if (is_joker(rrm.get_koma_data_ext(EXT_READY + i)))
			++result;
	}
	return result;
}

int count_ready_wo_joker(RULES_and_MAKE_MOVE & rrm) //待機状態にあるジョーカー以外の枚数をカウント
{
	int result = 0;
	for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {	//盤面カードに待機カードのコマデータを移す
		if (is_joker(rrm.get_koma_data_ext(EXT_READY + i)))
			++result;
	}
	result = rrm.get_koma_data_ext(EXT_READY_NUM) - result;
	return result;
}

int count_trick_joker(RULES_and_MAKE_MOVE & rrm) //場にあるジョーカーの枚数をカウント
{
	return rrm.count_koma_type(Joker, TRICK) + rrm.count_koma_type(Joker2, TRICK);
}

int count_trick_wo_joker(RULES_and_MAKE_MOVE & rrm) //場にあるジョーカー以外の枚数をカウント
{
	return rrm.get_koma_data_size(TRICK) - count_trick_joker(rrm);
}

// 場に出されたカードに「8」が含まれているかチェックする
// check_card_strength()の計算に基づき、強さ「5」が「8」に相当する
bool is_ya_giri(RULES_and_MAKE_MOVE& rrm) {
	for (int i = 0; i < rrm.get_koma_data_size(TRICK); ++i) {
		int card_type = rrm.get_koma_type(TRICK, i);
		// ジョーカーは8の代わりにはならない（一般的なルール）
		if (!is_joker(card_type) && check_card_strength(card_type) == 5) {
			return true; // 8が見つかった
		}
	}
	return false; // 8は含まれていない
}

// joker から出すパターンは現在未対応
bool is_sequence(RULES_and_MAKE_MOVE & rmm, int koma_type) {	//行動カードが準備カードと階段かどうか判別する関数
	if (is_joker(koma_type))
		return true;
	else if (rmm.get_koma_data_ext(EXT_READY_NUM) == 0)
		return true;
	else if (!is_same_mark(rmm.get_koma_data_ext(EXT_READY), koma_type))
		return false;

	int jn = count_ready_joker(rmm);

	int prev_st = check_card_strength(rmm.get_koma_data_ext(EXT_READY));

	// 現在の READY で利用可能なジョーカーの枚数をチェック
	for (int i = 1; i < rmm.get_koma_data_ext(EXT_READY_NUM); i++) {

		if (is_joker(rmm.get_koma_data_ext(EXT_READY + i)))
			continue;

		int cur_st = check_card_strength(rmm.get_koma_data_ext(EXT_READY + i));

		if (abs(prev_st - cur_st) == 3 && jn >= 2)
			jn -= 2;
		else if (abs(prev_st - cur_st) == 2 && jn >= 1)
			jn -= 1;
		else if (abs(prev_st - cur_st) != 1)
			return false;
		prev_st = check_card_strength(rmm.get_koma_data_ext(EXT_READY + i));
	}
	int cur_st = check_card_strength(koma_type);

	if (abs(prev_st - cur_st) == 1)
		return true;
	else if (abs(prev_st - cur_st) == 2 && jn >= 1)
		return true;
	else if (abs(prev_st - cur_st) == 3 && jn >= 2)
		return true;
	else
		return false;
}

bool is_multiple(RULES_and_MAKE_MOVE& rmm, int koma_type) {	//行動カードが複数枚のトリックになるか判別する関数

	if (rmm.get_koma_data_ext(EXT_READY_NUM) == 0)
		return false;
	else if (is_joker(koma_type))
		return true;

	for (int i = 0; i < rmm.get_koma_data_ext(EXT_READY_NUM); i++) {

		if (is_joker(rmm.get_koma_data_ext(EXT_READY + i)))
			continue;

		if (check_card_strength(koma_type) != check_card_strength(rmm.get_koma_data_ext(EXT_READY + i)))
			return false;
	}
	return true;
}

bool is_ready(RULES_and_MAKE_MOVE& rrm, int koma_type)
{
	for (int idx = 0; idx < rrm.get_koma_data_ext(EXT_READY_NUM); ++idx) {
		if (rrm.get_koma_data_ext(EXT_READY + idx) == koma_type)
			return true;
	}
	return false;
}

int latest_ready_koma_type(RULES_and_MAKE_MOVE& rrm)
{
	return rrm.get_koma_data_ext(EXT_READY + rrm.get_koma_data_ext(EXT_READY_NUM) - 1);
}

void add_ready(RULES_and_MAKE_MOVE& rrm, int player_name, int koma_type) {
	rrm.change_koma_data_ext(EXT_READY + rrm.get_koma_data_ext(EXT_READY_NUM), koma_type); //待機カードに行動カードのコマデータを格納
	rrm.change_koma_data_ext(EXT_READY_NUM, rrm.get_koma_data_ext(EXT_READY_NUM) + 1);	//待機カード数を+1
	rrm.change_koma_data_ext(EXT_READY_PLAYER, player_name + 1);				//連続行動するプレイヤーに行動プレイヤー+1の値を格納（＋１は仕様）
	ready_card_sort(rrm);
}

bool sequence_interpolation(RULES_and_MAKE_MOVE& rrm, TE& mov)
{
	// 階段だしの補間
	// 想定ケース 3c + 5c のときに joker / 4c を持っていれば ready に追加
	//fprintf(stderr, "seq_inter(%d-%d=%d)(%d) ", rrm.get_koma_data_ext(EXT_READY_NUM), count_ready_joker(rrm), count_ready_wo_joker(rrm), is_same_mark(mov.get_koma_type(), rrm.get_koma_data_ext(EXT_READY)));

	if (count_ready_wo_joker(rrm) < 1)
		return false;
	else if (!is_same_mark(mov.get_koma_type(), rrm.get_koma_data_ext(EXT_READY)))
		return false;

	//準備カードに含まれない手持ちのジョーカー
	int free_joker_num = rrm.count_koma_type(Joker, mov.get_player_name()) + rrm.count_koma_type(Joker2, mov.get_player_name()) - count_ready_joker(rrm);

	// 現時点で補間するのは1枚だけ
	if ( (check_card_strength(mov.get_koma_type()) - check_card_strength( latest_ready_koma_type(rrm) )) == 2)
	{
		for (int idx = 0; idx < rrm.get_koma_data_size(mov.get_player_name()); ++idx)
		{
			if( is_ready(rrm, rrm.get_koma_data(mov.get_player_name(), idx)) ) //準備カードじゃない
				continue;
			if (rrm.get_koma_data(mov.get_player_name(), idx) == mov.get_koma_type() ) //選択中のカードでもない
				continue;
			if (((check_card_strength(rrm.get_koma_data(mov.get_player_name(), idx)) - check_card_strength(latest_ready_koma_type(rrm))) == 1) &&
				is_same_mark(rrm.get_koma_data(mov.get_player_name(), idx), latest_ready_koma_type(rrm)))
			{
				add_ready(rrm, mov.get_player_name(), rrm.get_koma_data(mov.get_player_name(), idx));
				//fprintf(stderr, "add");
			}
			else if ( is_joker( rrm.get_koma_data(mov.get_player_name(), idx)) && free_joker_num >= 1) {
				add_ready(rrm, mov.get_player_name(), rrm.get_koma_data(mov.get_player_name(), idx));
				//fprintf(stderr, "add");
			}
		}
	}


	return false;
}

// READYカード+movが場に適合していれば true 
bool is_following_suit(RULES_and_MAKE_MOVE & rrm, TE & mov)
{
	// 複数枚出しの場合 joker は最後
	// 階段の場合 joker は空いている数字にソートされていることが前提

	if (rrm.get_koma_data_ext(EXT_READY_NUM) == 0) // 1枚目はなんでもOK
		return true;

	if (rrm.get_koma_data_ext(EXT_CARDS_COMBINATION) == 1) { //場が複数枚同カードの場合
		if (is_joker(mov.get_koma_type())) // 3+J  33+J 
			return true;
		else if (check_card_strength(mov.get_koma_type()) == check_card_strength(rrm.get_koma_data_ext(EXT_READY)))
			return true;
		else if (count_ready_wo_joker(rrm) == 0) // jokerしか出していない JJ+3
			return true;
		return false;
	}
	else if (rrm.get_koma_data_ext(EXT_CARDS_COMBINATION) == 2) { //場が階段の場合
		if (is_joker(mov.get_koma_type())) // 3+J  34+J 
			return true;
		else if (!is_same_mark(mov.get_koma_type(), rrm.get_koma_data_ext(EXT_READY)))
			return false;
		else if (!is_sequence(rrm, mov.get_koma_type()))
			return false;
		else if ( rrm.get_koma_data_size(mov.get_player_name()) == 2) //2枚しかない階段狙いを防ぐ
			return false;
		return true;
	}
	else if (rrm.get_koma_data_ext(EXT_CARDS_COMBINATION) == 3) { //場がシングルの場合
		return false;
	}
	else {
		if (is_joker(mov.get_koma_type()))
			return true;
		else if (count_ready_wo_joker(rrm) >= 1) {
			//if (check_card_strength(mov.get_koma_type()) == check_card_strength(rrm.get_koma_data_ext(EXT_READY)))
			if ( is_multiple(rrm, mov.get_koma_type()))
				return true;
			else if (rrm.get_koma_data_size(mov.get_player_name()) == 2) //2枚しかない階段狙いを防ぐ
				return false;
			else if (is_same_mark(rrm.get_koma_data_ext(EXT_READY), mov.get_koma_type()) && is_sequence(rrm, mov.get_koma_type()))
				return true;
		}
	}
	return false;
}

//==========================================処理==========================================

void RULES_and_MAKE_MOVE::print_koma_data_ext_daifugo(FILE* fp) {
	if (get_koma_data_ext(EXT_TRICK_PLAYER) != 0) {
		fprintf(fp, "trick player = P%d", get_koma_data_ext(EXT_TRICK_PLAYER));
		if (get_koma_data_ext(EXT_CARDS_COMBINATION) == 1) {
			fprintf(fp, " 複数枚出し\n");
		}
		else if (get_koma_data_ext(EXT_CARDS_COMBINATION) == 2) {
			fprintf(fp, " 階段出し\n");
		}
		else if (get_koma_data_ext(EXT_CARDS_COMBINATION) == 3) {
			fprintf(fp, " シングル\n");
		}
		else
			fprintf(fp, " 状態不明エラー\n");
	}

	if (get_koma_data_ext(EXT_READY_PLAYER) != 0) {
		fprintf(fp, "%dP カード選択中 ", get_koma_data_ext(EXT_READY_PLAYER));
	}
	for (int i = 0; i < get_koma_data_ext(EXT_READY_NUM); ++i) 
	{
		fprintf(fp, " %s", koma_command_name[get_object_idx(get_koma_data_ext(EXT_READY+i))].c_str());
	}
	fprintf(fp, "\n");
}

void RULES_and_MAKE_MOVE::state_board_millionaire(int sb_debug)
{
	int index = 0;

	clear_koma_data_ext();															//koma_data_extを初期化
	millionaire_card_comlist.clear();
#if IIG_MODE
	int player_num = get_player_num(); // プレイヤー人数を取得

	// 親配列を人数分にリサイズ
	trash_card_list.clear();
	trash_card_list.resize(player_num);
	millionaire_card_list.clear();
	millionaire_card_list.resize(player_num);

	// 各プレイヤーの初期化ループ
	for (int p = 0; p < player_num; ++p) {
		trash_card_list[p].resize(1);
		trash_card_list[p][0].resize(TOTAL - 1, 0);

		millionaire_card_list[p].resize(1);
		millionaire_card_list[p][0].resize(TOTAL - 1, 0);
	}
#endif

	for (int i = 0; i < ext_num; i++) {
		set_koma_data_ext(0);														//今後はchange_koma_data_extを扱うため一旦、koma_data_ext[0~ext_num]全てに0を入れている
	}

	std::vector<int> deck{
		SpadesA,Spades2,Spades3,Spades4,Spades5,Spades6,Spades7,Spades8,Spades9,SpadesT,SpadesJ,SpadesQ,SpadesK,
		HeartsA,Hearts2,Hearts3,Hearts4,Hearts5,Hearts6,Hearts7,Hearts8,Hearts9,HeartsT,HeartsJ,HeartsQ,HeartsK,
		DiamondsA,Diamonds2,Diamonds3,Diamonds4,Diamonds5,Diamonds6,Diamonds7,Diamonds8,Diamonds9,DiamondsT,DiamondsJ,DiamondsQ,DiamondsK,
		ClubsA ,Clubs2 ,Clubs3 ,Clubs4 ,Clubs5 ,Clubs6 ,Clubs7 ,Clubs8 ,Clubs9 ,ClubsT ,ClubsJ ,ClubsQ ,ClubsK,Joker,Joker2
	};

	if (sb_debug == 1) {					//階段
		deck.clear(); // 名前変更
		deck.assign({ Clubs3,Clubs4,Clubs5,SpadesJ,SpadesQ,SpadesK });
		for (int i = 0; i < (int)deck.size(); i++) {
			add_koma_data(deck[i], _1P);
		}
		deck.clear();
		deck.assign({ Clubs6,Clubs7,Clubs8,Spades3 });
		for (int i = 0; i < (int)deck.size(); i++) {
			add_koma_data(deck[i], _2P);
		}
	}
	else if (sb_debug != SD_SETBD) { // setboard 時はそのまま
		random_device get_rand_dev;
		mt19937_64 get_rand_mt(get_rand_dev());

		// deck をシャッフル
		shuffle(deck.begin(), deck.end(), get_rand_mt);

		for (int pn = _1P; pn < get_player_num(); ++pn) {
			for (int i = 1; i <= max_card_num; i++) {
				// deck から配る
				millionaire_card_comlist.push_back(deck[index++]);
			}
			std::sort(millionaire_card_comlist.begin(), millionaire_card_comlist.end(), [](int a, int b) {
				return check_card_strength(a) < check_card_strength(b);
				});

			for (auto kt : millionaire_card_comlist)
			{
				add_koma_data(kt, pn);
			}

#if IIG_MODE
			for (int i = 0; i < (int)millionaire_card_comlist.size(); i++) {
				// deck と名前が被らなくなったので、正しくグローバル変数として認識されます
				millionaire_card_list[pn][0][(millionaire_card_comlist[i] - 1)] = 1;
			}
#endif
			millionaire_card_comlist.clear();
		}
		for (; index < (int)deck.size(); ++index) {
			add_koma_data(deck[index], YAMA);
		}
	}
}


bool RULES_and_MAKE_MOVE::legal_millionaire(TE mov, bool uw_flag)
{
#if PRINT_ILlegal
	illegal_id = 0;
#endif

	if (mov.is_pass())
	{
		if (get_koma_data_size(TRICK) == 0) {
#if PRINT_ILlegal
			illegal_id = 2; //場のカード枚数が0枚の場合，pass不可
#endif
			return false;
		}
		else {
			return true; //場にカードがあるならpassは常に合法手
		}
	}

	if (get_koma_data_size(TRICK) > 0) {
		if ((check_card_strength(mov.get_koma_type())) <= (check_card_strength(get_koma_type(TRICK, 0)))) {
#if PRINT_ILlegal
			illegal_id = 3;	//行動カードが場の強さと同等がそれ以下の場合 -> 現状 uw_flag に入れると PMC/NSが弱く UCTは強くなる模様
#endif
			return false;
		}
	}

	if (get_koma_data_ext(EXT_READY_NUM) > 0) {
		if (check_ready_action(*this, mov.get_koma_type()) == 1) {	//行動カードが提出準備カードに含まれてる
			if (get_koma_data_size(TRICK) != 0) {					//場にカードがある
				if (get_koma_data_ext(EXT_READY_NUM) != get_koma_data_size(TRICK)) {
#if PRINT_ILlegal
					illegal_id = 4; // 提出準備カードの枚数と，場のカードの枚数が異なる場合
#endif
					return false;
				}
			}

			if (get_koma_data_ext(EXT_READY_NUM) > 1) {
				if (count_ready_wo_joker(*this) <= 1)
					return true;

				if ( is_same_mark(get_koma_data_ext(EXT_READY), get_koma_data_ext(EXT_READY + 1)) ) {
					if (get_koma_data_ext(EXT_READY_NUM) <= 2) {
#if PRINT_ILlegal
						illegal_id = 5; //階段を2枚で提出
#endif
						return false;
					}
				}
			}
		}
	}

	if (uw_flag) {

		/*
		if (!is_following_suit(*this, mov)) {
#if PRINT_ILlegal
			illegal_id = 9;	//行動カードが場の強さと同等がそれ以下の場合 -> uw_flag へ以降予定
#endif
			return false;
		}
		*/
	}

	return true;
}

bool RULES_and_MAKE_MOVE::put_TE_before_process_millionaire(TE mov)		//問題なければtrueを返す
{
	// before では pass の処理を行う
	if (mov.is_pass()) {
#if RM_IIG_DUMP
		if (dump_flag == true) trash_card(*this, mov.get_player_name(), true);
#endif
		//連続行動をしない場合や，連続行動するプレイヤーがパスをした場合
		if ((get_koma_data_ext(EXT_READY_PLAYER) == 0) || (get_koma_data_ext(EXT_READY_PLAYER) == (mov.get_player_name() + 1))) {
			change_koma_data_ext(EXT_READY_PLAYER, 0);					//連続行動するプレイヤーをリセット
			for (int i = 0; i < get_koma_data_ext(EXT_READY_NUM); i++) {
				change_koma_data_ext(EXT_READY + i, 0);					//待機カードの駒データをリセット
			}
			change_koma_data_ext(EXT_READY_NUM, 0);						//待機状態のカード枚数を0に設定
		}
		if (get_koma_data_ext(EXT_TRICK_PLAYER) == (get_next_player(mov.get_player_name()) + 1)) { //場に出しているプレイヤ以外がpass
			change_koma_data_ext(EXT_CARDS_COMBINATION, 0);				//カード組み合わせ指定をリセット
			change_koma_data_ext(EXT_TURN_END, get_koma_data_ext(EXT_TRICK_PLAYER));
			mv_trick_to_discard(*this);									//場のカードを捨て札に移動
		}
	}
	return true;
}

void check_ready(RULES_and_MAKE_MOVE& rrm, TE& mov)
{
	for (int i = 0; i < rrm.get_koma_data_ext(EXT_READY_NUM); i++) {
		if (rrm.count_koma_type(rrm.get_koma_data_ext(EXT_READY + i), mov.get_player_name()) == 0) {
			rrm.print_TE(mov);
			fprintf(stderr, "READY_ERROR:(%d)", rrm.get_koma_data_ext(EXT_READY_NUM));
			for (int idx = 0; idx < rrm.get_koma_data_ext(EXT_READY_NUM); idx++) {
				fprintf(stderr, " %d", rrm.get_koma_data_ext(EXT_READY + idx));
			}
			fprintf(stderr, "\n");
			fprintf(stderr, " %dP: ", mov.get_player_name()+1);
			for (int idx = 0; idx < rrm.get_koma_data_size(mov.get_player_name()); idx++) {
				fprintf(stderr, " %d", rrm.get_koma_data(mov.get_player_name(), idx));
			}
			fprintf(stderr, "\n");
			exit(1);
		}
	}
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_millionaire(TE mov)		//問題なければtrueを返す
{
	if (check_ready_action(*this, mov.get_koma_type()) == 1) {			//行動カードが提出準備カードに含まれてるとき
		mv_trick_to_discard(*this);
		mv_ready_to_trick(*this, mov);
#if RM_IIG_DUMP
		if(dump_flag==true)	trash_card(*this, mov.get_player_name(),false);
#endif
		// 先にカードの組み合わせを判定するために、ロジックブロックをこちらに移動

		if (get_koma_data_size(TRICK) >= 3) {
			if (count_trick_wo_joker(*this) == 1)
				change_koma_data_ext(EXT_CARDS_COMBINATION, 2);	// 1枚以外はジョーカーの時は階段扱い(その方が強い・ルールとしてはあいまい)
			else {
				// 提出されたカードが「同じ数字の複数枚」か「階段」かを判定する
				// ※この部分は元コードのままで、場所を移動させただけです
				int prev_kt = 0;
				bool is_kaidan = false;
				for (int idx = 0; idx < get_koma_data_size(TRICK); ++idx) {
					if (is_joker(get_koma_type(TRICK, idx))) continue; // Jokerは判定から除外

					if (prev_kt == 0) {
						prev_kt = get_koma_type(TRICK, idx);
					}
					else {
						// 1枚目と2枚目の数字が違えば階段とみなす
						if (check_card_strength(prev_kt) != check_card_strength(get_koma_type(TRICK, idx))) {
							is_kaidan = true;
							break;
						}
					}
				}
				if (is_kaidan) {
					change_koma_data_ext(EXT_CARDS_COMBINATION, 2);	//階段に指定
				}
				else {
					change_koma_data_ext(EXT_CARDS_COMBINATION, 1);	//複数枚に指定
				}
			}
		}
		else if (get_koma_data_size(TRICK) == 2) {
			if (count_trick_joker(*this) != 0)
				change_koma_data_ext(EXT_CARDS_COMBINATION, 1);	// 2枚でジョーカーありなら複数枚に指定
			else
				if (check_card_strength(get_koma_type(TRICK, 0)) == check_card_strength(get_koma_type(TRICK, 1)))
					change_koma_data_ext(EXT_CARDS_COMBINATION, 1);	//複数枚に指定
				else {
					fprintf(stderr, "Error:2枚出しなのに数字が違う(%s %s)\n",
						koma_display_object[get_koma_type(TRICK, 0) - 1].c_str(), koma_display_object[get_koma_type(TRICK, 1) - 1].c_str());
					return false;
				}
		}
		else
		{
			change_koma_data_ext(EXT_CARDS_COMBINATION, 3); // シングル出し
		}


		// 組み合わせ判定が終わった後で、8切りのチェックを行う
		// 条件：場に8があり、かつ、カードの組み合わせが「階段(2)」ではない
		if (is_ya_giri(*this) && get_koma_data_ext(EXT_CARDS_COMBINATION) != 2) {
			// 8切りが成立した場合、即座に場を流す
			mv_trick_to_discard(*this);
			// カードの組み合わせ情報をリセット
			change_koma_data_ext(EXT_CARDS_COMBINATION, 0);
			// 次のターンは8を出したプレイヤーから開始する
			change_koma_data_ext(EXT_TURN_END, mov.get_player_name() + 1);
			return true;
		}
	}
	else {										//行動カードが待機状態でない場合、（連続行動）
		sequence_interpolation(*this, mov); //階段に関する ready 補間
		if (!is_following_suit(*this, mov)) {	// 場に適合しない場合
			ready_allclear(*this);				//現在の待機状態をリセット
		}
		add_ready(*this, mov.get_player_name(), mov.get_koma_type());
	}
	//check_ready(*this, mov); ready が選択中のプレイヤに含まれているかチェック・デバッグ用

	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_millionaire()
{
	ed.init(get_player_num());

	for (int pn = _1P; pn < get_player_num(); ++pn) {
		if (get_koma_data_size(pn) == 0) {
#if RM_IIG_DUMP
			if (dump_flag == true) trash_card_print();
#endif
			end_id.push_back(1);
			ed.set_win_player(pn);
			return;
		}
		ed.set_info(pn, max_card_num - get_koma_data_size(pn));
	}

	return;

}

int RULES_and_MAKE_MOVE::get_next_player_millionaire(int player_name)
{
	if (get_koma_data_ext(EXT_TURN_END) != 0) // trick の終了
		return get_koma_data_ext(EXT_TURN_END) - 1;
	else if (get_koma_data_ext(EXT_READY_PLAYER) != 0) // 提出の継続中
		return get_koma_data_ext(EXT_READY_PLAYER) - 1;
	else
		return (player_name + 1) % get_player_num();
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め _nn_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_millionaire(int level)
{
	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level != 0) {
		for (int pn = 0; pn < get_player_num(); ++pn) {
			ed.set_value(pn, ed.get_info(pn));
		}
	}

	return;
}

#if IIG_MODE
bool RULES_and_MAKE_MOVE::set_nn_input_millionaire(int player_name, float* data)
{
	int idx = 0;
	int player_num = get_player_num();


	// 1. 全員の履歴を「自分起点」でセット
	for (int i = 0; i < player_num; ++i) {
		int target_p = (player_name + i) % player_num;
		int size = trash_card_list[target_p].size();

		// 履歴が RM_IIG_NN_INPUT_HALF 分なくても 0 で埋めて処理を続行
		for (int j = 0; j < RM_IIG_NN_INPUT_HALF; j++) {
			// インデックスを計算（履歴が足りない場合は負の値になる）
			int history_idx = size - RM_IIG_NN_INPUT_HALF + j;

			for (int k = 0; k < 54; k++) {
				if (history_idx >= 0) {
					data[idx++] = (float)trash_card_list[target_p][history_idx][k];
				}
				else {
					data[idx++] = 0.0f; // 履歴不足分はパディング
				}

			}
		}
	}


	// 2. 自分の手札情報（最後：21行目）
	if (RM_IIG_1P_VIEW_FLAG == 1) {
		if (!millionaire_card_list[player_name].empty()) {
			int current_hand_idx = millionaire_card_list[player_name].size() - 1;
			for (int i = 0; i < 54; i++) {
				data[idx++] = (float)millionaire_card_list[player_name][current_hand_idx][i];
			}
		}
		else {
			// 手札データがない場合の安全策
			for (int i = 0; i < 54; i++) data[idx++] = 0.0f;
		}
	}

	return true; // 常に true を返し、1手目から NN を動かす

}
#endif