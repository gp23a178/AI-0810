#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	CMEN = 1,
	CKING,
	TOTAL
} KTS;

vector<int> koma_board_object_number_checkers = { CMEN, CKING };	//処理における駒の名前
string koma_display_object_checkers[] = { "〇"  ,  "Ｋ" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_checkers[] = { "m"   ,   "k" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_checkers() {

	koma_board_object_number = koma_board_object_number_checkers;
	koma_display_object = koma_display_object_checkers;
	koma_command_name = koma_command_name_checkers;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

#define X_POINT 0
#define Y_POINT 1

int cnari_masu_1P_ch;
int cnari_masu_2P_ch;

static int dir4[4][2] = { {1,1},{-1,1},{1,-1},{-1,-1} };


bool ckyousei_narazu_koma_ch(int koma_type)
{
	if (koma_type >= CKING)
		return true;
	else
		return false;
}

bool cnari_place_ch(TE mov) {

	if (mov.get_player_name() == _1P && (mov.get_to_pos_y() <= cnari_masu_1P_ch))
		return true;
	if (mov.get_player_name() == _2P && (mov.get_to_pos_y() >= cnari_masu_2P_ch))
		return true;
	return false;
}

#define KOMA_TYPE_QUANTITY 2
static int value_koma[KOMA_TYPE_QUANTITY + 1] = { 0, 2, 3 };

//==========================================処理==========================================

/** ----------------------------------------------------------------------------
 * @brief movが可能かの判断
 *
 * @param [in] mov : to_pos は 初期値(0)でも可 その場合は移動先任意で判断
 * @return 不可なら0, 1手移動可なら 1, 2手移動可なら2, 1&2の場合は2が優先
 */
int RULES_and_MAKE_MOVE::enable_mov(const TE& mov) // to_pos は 初期値(0)でも可 その場合は移動先任意で判断
{
	int si = (mov.get_player_name() == _1P && mov.get_koma_type() == CMEN) ? 2 : 0;
	int ei = (mov.get_player_name() == _2P && mov.get_koma_type() == CMEN) ? 2 : 4;

	int one_move_flag = 0;

	for (int i = si; i < ei; i++) {
		int target_x = mov.get_from_pos_x() + dir4[i][X_POINT];
		int target_y = mov.get_from_pos_y() + dir4[i][Y_POINT];
		//fprintf(stderr, "  (%d %d)(%d %d)%d\n", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));

		if ((mov.get_to_pos_x() == 0 || mov.get_to_pos_x() == target_x) && (mov.get_to_pos_y() == 0 || mov.get_to_pos_y() == target_y) && get_player_name_from_pnboard(xy_to_pos(target_x, target_y)) == EMPTY) {
			one_move_flag = 1;
		}

		if (get_player_name_from_pnboard(xy_to_pos(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT])) == OPPONENT_PLAYER(mov.get_player_name())) {
			target_x = mov.get_from_pos_x() + 2 * dir4[i][X_POINT]; //範囲外の可能性があるので get関数はpos ではなく xy を使う
			target_y = mov.get_from_pos_y() + 2 * dir4[i][Y_POINT];
			//fprintf(stderr, "(%d %d)(%d %d)%d ", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));
			if ((mov.get_to_pos_x() == 0 || mov.get_to_pos_x() == target_x) && (mov.get_to_pos_y() == 0 || mov.get_to_pos_y() == target_y) && get_player_name_from_pnboard(target_x, target_y) == EMPTY) { //ジャンプ先が空白
				//fprintf(stderr, "J ");
				return 2;
			}				
		}
	}
	return one_move_flag;
}


void RULES_and_MAKE_MOVE::state_board_checkers(int sb_debug)
{
	cnari_masu_1P_ch = 1;
	cnari_masu_2P_ch = height;

	//fprintf(stderr, "(%d %d)", width, height);
	if (sb_debug == SD_SETBD) { //何もしない
		return;
	}

	for (int y = 1; y <= height; y++) {
		if (y == height / 2 || y == (height / 2 + 1))
			continue;
		for (int x = 1; x <= width; x++) {
			if (y < height/2 && ((x + y) % 2) == 1) {
				add_koma_data(xy_to_pos(x, y), CMEN, _2P);
			}
			else if (y > height/2 && ((x + y) % 2) == 1){
				add_koma_data(xy_to_pos(x, y), CMEN, _1P);
			}
		}
	}

	if (sb_debug == 1) {
		//連続ジャンプテスト用
		del_koma_data(xy_to_pos(1, 2));
		add_koma_data(xy_to_pos(4, 5), CMEN, _2P);
		del_koma_data(xy_to_pos(6, 7));
		add_koma_data(xy_to_pos(8, 5), CMEN, _1P);
		del_koma_data(xy_to_pos(8, 7));
	}
}


bool RULES_and_MAKE_MOVE::legal_checkers(TE mov, bool uw_flag)
{

	/*　自コマしか動かせない・指定のコマがない は put_te() でチェックするのでここでは不要
	if (mov.get_player_name() != get_player_name_from_pnboard(mov.get_from_pos_x(), mov.get_from_pos_y())) {	//1Pの駒は1Pしか動かせない
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}
	*/

	if (get_koma_data_ext_size() != 0) { //初期盤面以外は次の player が[0], 初期盤面では data_ext が空なのでいきなりコマが取れる盤面は想定外
		//fprintf(stderr, "(%d %d %d)", mov.get_player_name(), get_koma_data_ext(0), mov.get_to_pos());

		if (mov.get_player_name() != (get_koma_data_ext(0) % get_player_num())) {
			if (mov.is_pass()) {
				return true;
			}
			else {
#if PRINT_ILlegal
				// 相手の手番(連続ジャンプモードを想定)ならPASS以外は非合法手
				illegal_id = 2;
#endif
				return false;
			}
		}
	}

	if (mov.is_pass()) {
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}

	bool jump_enable = false; // 1つでも jump 可能なら true
	bool match_flag = false;  // data_ext にある pos のコマなら true
	for (int idx = (int)get_koma_data_ext_size() - 1; idx > 0; idx--) {
		if (get_player_name_from_pnboard(get_koma_data_ext(idx)) == mov.get_player_name()) {
			jump_enable = true;
			if (get_koma_data_ext(idx) == mov.get_from_pos())
				match_flag = true;
		}
	}

	if (jump_enable){
		if (!match_flag) { //ジャンプ可能なのにそれ以外のコマを選択している場合は非合法手
#if PRINT_ILlegal
		//ジャンプ可能なのにそれ以外のコマを選択している
			illegal_id = 3;
#endif
			return false;
		}
		else if (abs(mov.get_from_pos_x() - mov.get_to_pos_x()) == 1) {
#if PRINT_ILlegal
			//ジャンプ可能なのに隣接コマに移動している
			illegal_id = 4;
#endif
			return false;
		}
	}

	if (enable_mov(mov) == 0) { //移動できない場所なら非合法手
#if PRINT_ILlegal
		//移動できない場所
		illegal_id = 5;
#endif
		return false;
	}

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_checkers(TE mov)		//問題なければtrueを返す
{
	if (abs(mov.get_to_pos_x() - mov.get_from_pos_x()) == 2) { // ジャンプの場合中間コマ削除
		del_koma_data( (mov.get_to_pos() + mov.get_from_pos()) / 2);
	}

	return true;
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_checkers(TE mov)		//問題なければtrueを返す
{
	int king_flag = false;

	if (ckyousei_narazu_koma_ch(mov.get_koma_type()) == false)
	{
		if (cnari_place_ch(mov)) {
			del_koma_data(mov.get_to_pos());
			add_koma_data(mov.get_to_pos(), CKING, mov.get_player_name());
			king_flag = true; // king になったら jump モードにはならない
		}
	}

	clear_koma_data_ext();
	// koma_data_ext[0] 次のプレイヤ(連続ジャンプの場合は + pnum)
	// koma_data_ext[1～] ジャンプ可能な場合対象コマの pos

	if (abs(mov.get_from_pos_x() - mov.get_to_pos_x()) == 2 && king_flag == false) { //現在の手がジャンプかつ king に成ったばかりではない
		TE next_mov;
		next_mov.set(mov.get_player_name(), mov.get_koma_type(), mov.get_to_pos_x(), mov.get_to_pos_y(), 0, 0, mov.get_additional_info());
		//fprintf(stderr, "a(%d %d)", next_mov.get_to_pos_x(), next_mov.get_to_pos_y());
		if (enable_mov(next_mov) == 2) { //連続ジャンプ可能
			set_koma_data_ext(mov.get_player_name() + get_player_num()); //[0] player_num を足しているのはジャンプモードを明確にするためのデバッグ用
			set_koma_data_ext(next_mov.get_from_pos());      //[1] pos
			return true;
		}
	}

	set_koma_data_ext(OPPONENT_PLAYER(mov.get_player_name())); //[0] player

	int koma_size_max = get_koma_data_size(OPPONENT_PLAYER(mov.get_player_name()));
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		TE next_mov;
		next_mov.setp(OPPONENT_PLAYER(mov.get_player_name()), get_koma_type(OPPONENT_PLAYER(mov.get_player_name()), koma_size), 
			get_pos(koma_size, OPPONENT_PLAYER(mov.get_player_name())), 0, play_comand_additional_information[0]);
		//fprintf(stderr, "%d(%d) ", next_mov.get_from_pos(), enable_mov(next_mov));
		if (enable_mov(next_mov) == 2) { //ジャンプ可能
			set_koma_data_ext(next_mov.get_from_pos()); //[1～] pos
		}		
	}

	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_checkers()
{
	ed.init(get_player_num());
	if (get_koma_data_ext_size() != 0) { //着手できなければ負け
		Timeevaf.start(checkers_put_check_legal_exist);
		if (check_legal_exist(_1P) == false && get_koma_data_ext(0) == _1P)
		{
			end_id.push_back(1);
			ed.set_win_player(_2P);
		}
		Timeevaf.end(checkers_put_check_legal_exist);
		Timeevaf.start(checkers_put_check_legal_exist);
		if (check_legal_exist(_2P) == false && get_koma_data_ext(0) == _2P)
		{
			end_id.push_back(0);
			ed.set_win_player(_1P);
		}
		Timeevaf.end(checkers_put_check_legal_exist);
	}

	ed.add_info(_1P, count_koma_type(CMEN, _1P));
	ed.add_info(_1P, count_koma_type(CKING, _1P));
	ed.add_info(_2P, count_koma_type(CMEN, _2P));
	ed.add_info(_2P, count_koma_type(CKING, _2P));

	return;
}

int RULES_and_MAKE_MOVE::get_next_player_checkers(int player_name)
{
	if (get_koma_data_ext_size() != 0)
		return (get_koma_data_ext(0) % get_player_num());
	else
		return OPPONENT_PLAYER(player_name);
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_checkers(int level)
{
	int value = 0;

	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level != 2)
		return;

	for (int x = 1; x <= width; x++) {
		for (int y = 1; y <= height; y++) {
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
				value -= value_koma[get_koma_type_from_board(xy_to_pos(x, y))];
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
				value += value_koma[get_koma_type_from_board(xy_to_pos(x, y))];
		}
	}

	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
