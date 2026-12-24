#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	STONE = 1,
	TOTAL
} KTS;

vector<int> koma_board_object_number_gomoku = { STONE };	//処理における駒の名前
string koma_display_object_gomoku[] = {"〇"};	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_gomoku[] = { "s" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_gomoku() {

	koma_board_object_number = koma_board_object_number_gomoku;	//この関数が呼び出されたときに駒やコマンドをこのゲーム用に初期化する
	koma_display_object = koma_display_object_gomoku;
	koma_command_name = koma_command_name_gomoku;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = false; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = true; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

int adj[8][2] = // 0〜3が上下左右 4〜7 が斜め 0,1 と2,3 と 4,5 と 6,7 は逆方向
{
	{ 1,0 },
	{-1,0 },
	{ 0,1 },
	{ 0,-1 },
	{ 1,1 },
	{-1,-1 },
	{ 1,-1 },
	{-1,1 }
};

//==========================================処理==========================================

//初期盤面形成処理
void RULES_and_MAKE_MOVE::state_board_gomoku(int sb_debug)
{
	//first_move_player_name = PN_TOTAL; //先手を設定するためのフラグ

	if (sb_debug == SD_SETBD) { //何もしない
		return;
	}

	/*
	//add_koma_data(7, 7, STONE, _1P);
	//add_koma_data(2, 2, STONE, _1P);
	add_koma_data(3, 3, STONE, _2P);
	add_koma_data(4, 4, STONE, _1P);
	add_koma_data(5, 5, STONE, _1P);
	add_koma_data(6, 3, STONE, _1P);
	add_koma_data(6, 4, STONE, _1P);
	add_koma_data(6, 5, STONE, _1P);
	add_koma_data(6, 7, STONE, _1P);
	add_koma_data(6, 8, STONE, _2P);
	*/
	/*
	add_koma_data(4, 6, STONE, _1P);
	add_koma_data(5, 5, STONE, _1P);
	add_koma_data(6, 4, STONE, _1P);
	add_koma_data(7, 3, STONE, _1P);
	add_koma_data(8, 2, STONE, _1P);

	add_koma_data(1, 1, STONE, _2P);
	add_koma_data(3, 7, STONE, _2P);
	add_koma_data(2, 8, STONE, _2P);
	fprintf(stderr, "sr=%d\n", search_row(9, 1, -1, 1, STONE, false));
	END_DATA E = check_game_end();
	fprintf(stderr, "r=(%d %d %d)\n", E.game_end, E._1P_win, E._2P_win);
	*/
}

// 指定位置・方向のラインに 並び3以上ができていればその値を返す　何もなければ 0
// legal_flag = true なら(st_x,st_y)にコマを置いた状態で判断
int RULES_and_MAKE_MOVE::search_row(int st_x, int st_y, int inc_x, int inc_y, int pn, bool legal_flag) {

	int x = st_x;
	int y = st_y;
	int cnum = 0;
	bool open_cflag = false; //シーケンスの最初がオープンかどうか

	while (true) { //端から探索したいのでまず端に寄せる
		x -= inc_x;
		y -= inc_y;
		if (get_player_name_from_pnboard(xy_to_pos(x, y)) == BOUND) {
			x += inc_x;
			y += inc_y;
			break;
		}
	}

	while (true) {
		if ((get_player_name_from_pnboard(xy_to_pos(x, y)) == pn) ||
			  (x == st_x && y == st_y && legal_flag))
		{
			cnum++;
			if (cnum >= 6)
				return 60;
		}
		else {
			if (cnum >= 5)
				return 50;
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == EMPTY) {
				//fprintf(stderr, "(%d %d)", cnum, open_cflag);
				if (cnum > 0) {
					bool open_nflag = false;
					int tmp_x = x + inc_x;
					int tmp_y = y + inc_y;
					int nnum = 0;
					while (1) {
						if ((get_player_name_from_pnboard(xy_to_pos(tmp_x, tmp_y)) == pn) ||
 								(tmp_x == st_x && tmp_y == st_y && legal_flag)){
							nnum++;
						}
						else {
							if(get_player_name_from_pnboard(xy_to_pos(tmp_x, tmp_y)) == EMPTY)
								open_nflag = true;
							break;
						}
						tmp_x += inc_x;
						tmp_y += inc_y;
					}
					//fprintf(stderr, "%d", nnum);
					if (cnum == 4 && open_cflag) //両側openな4
						return 45;
					else if ((cnum + nnum) >= 5 && (first_move_player_name != pn))
						return 40;
					else if ((cnum + nnum) == 4)
						return 40;
					else if ((cnum + nnum) == 3 && open_cflag && open_nflag)
						return 30;
				}
				cnum = 0;
				open_cflag = true;
			}
			else { // BOUND or OPPONENT_COLOR(col)
				if (cnum == 4) {
					if (open_cflag)
						return 40;
				}
				if (get_player_name_from_pnboard(xy_to_pos(x, y)) == BOUND)
					return 0;
				else {// OPPONENT_COLOR(col)
					cnum = 0;
					open_cflag = false;
				}
			}
		}
		x += inc_x;
		y += inc_y;
	}
	return 0;
}

//合法手判定処理
bool RULES_and_MAKE_MOVE::legal_gomoku(TE mov, bool uw_flag)
{

#if PRINT_ILlegal
	illegal_id = 0;
#endif
	if (mov.is_pass()) { // いつでもパス可能
		return true;
	}

	/*
	if (mov.get_to_pos() != GET_POINT(1, 2) && 
		mov.get_to_pos() != GET_POINT(1,3) &&
		mov.get_to_pos() != GET_POINT(1, 4) &&
		mov.get_to_pos() != GET_POINT(1,5) &&
		   mov.get_to_pos() != GET_POINT(6,4) &&
		mov.get_to_pos() != GET_POINT(7, 3) &&
		mov.get_to_pos() != GET_POINT(8, 2) &&
		mov.get_to_pos() != GET_POINT(3, 7) &&
		mov.get_to_pos() != GET_POINT(2,8) &&
   	 	 mov.get_to_pos() != GET_POINT(1,9))
		return false;
		*/

	if (get_player_name_from_pnboard(mov.get_to_pos_x(), mov.get_to_pos_y()) != EMPTY) {
#if PRINT_ILlegal
		// 既に置かれている場所には置けない
		illegal_id = 2;
#endif
		return false;
	}

	if (first_move_player_name != mov.get_player_name()) // 後手ならこの時点で合法手
		return true;

	int tree_num = 0;
	int four_num = 0;

	for (int dir = 0; dir < 8; dir += 2) {
		int nrow = search_row(mov.get_to_pos_x(), mov.get_to_pos_y(), adj[dir][0], adj[dir][1], mov.get_player_name(), true);
		//fprintf(stderr, "check %d=%d\n", dir, nrow);
		if (nrow == 30) {
			tree_num++;
			if (tree_num > 1) {
#if PRINT_ILlegal
				// 三三
				illegal_id = 3;
#endif
				return false;
			}
		}
		else if (nrow == 40 || nrow == 45) {
			four_num++;
			if (four_num > 1) {
#if PRINT_ILlegal
				//四四
				illegal_id = 4;
#endif
				return false; // 四四
			}
		}
		else if (nrow == 60) {
#if PRINT_ILlegal
			//長連
			illegal_id = 6;
#endif
			return false;
		}
	}

	if (uw_flag) {
		int halfx = (width + 1) / 2;
		int halfy = (height + 1) / 2;
		if ((abs(mov.get_to_pos_x() - halfx) < 2) && (abs(mov.get_to_pos_y() - halfy) < 2))
			return true; //中心付近の着手はOK

		for (int idx = 0; idx < 8; idx++) {
			int state = get_player_name_from_pnboard(xy_to_pos(mov.get_to_pos_x() + adj[idx][0], mov.get_to_pos_y() + adj[idx][1]));
			if (state == _1P || state == _2P) {
				return true; //近隣に石があればOK
			}
		}
		return false;
	}

	return true;
}

//着手前の処理
bool RULES_and_MAKE_MOVE::put_TE_before_process_gomoku(TE mov)
{
	if (first_move_player_name == PN_TOTAL)
		first_move_player_name = mov.get_player_name(); // 先手を設定
	return true;
}

//着手後の処理
bool RULES_and_MAKE_MOVE::put_TE_after_process_gomoku(TE mov)		//問題なければtrueを返す
{
	return true;
}

//終局判定
void RULES_and_MAKE_MOVE::check_game_end_gomoku()
{
	ed.init(get_player_num());

	int b_count = 0;
	int w_count = 0;
	//縦がそろっているか

	for (int x = 1; x <= width; x++) {
		b_count = search_row(x, 1, 0, 1, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(1);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(x, 1, 0, 1, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(2);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}

	//横がそろっているか
	for (int y = 1; y <= height; y++) {
		b_count = search_row(1, y, 1, 0, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(3);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(1, y, 1, 0, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(4);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}

	/*
	if (E._1P_win || E._2P_win) {
		E.game_end = true;
		return E;
	}
	*/

	//左下斜めがそろっているか
	for (int x = 5; x <= width; x++) {
		b_count = search_row(x, 1, -1, 1, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(5);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(x, 1, -1, 1, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(6);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}
	for (int y = 2; y <= height-(5-1); y++) {
		b_count = search_row(width, y, -1, 1, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(7);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(width, y, -1, 1, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(8);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}

	//右下斜めがそろっているか
	for (int x = (width-(5-1)); x >= 1; x--) {
		b_count = search_row(x, 1, 1, 1, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(9);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(x, 1, 1, 1, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(10);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}
	for (int y = 2; y <= height; y++) {
		b_count = search_row(1, y, 1, 1, _1P, false);
		if (b_count >= 50) {
			end_id.push_back(11);
			ed.set_win_player(_1P);
		}
		else
			ed.add_info(_1P, b_count);
		w_count = search_row(1, y, 1, 1, _2P, false);
		if (w_count >= 50) {
			end_id.push_back(12);
			ed.set_win_player(_2P);
		}
		else
			ed.add_info(_2P, w_count);
	}

	if (ed.is_end()) {
		return;
	}

	//パス以外の合法手がお互いになくなれば引き分け
	Timeevaf.start(gomoku_put_check_legal_exist);
	if ((check_legal_exist(_1P, false) == false && check_legal_exist(_2P, false) == false))
	{
		end_id.push_back(13);
		ed.set_draw();
	}
	Timeevaf.end(gomoku_put_check_legal_exist);
	return;
}




/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_gomoku(int level)
{
	int value = 0;

	check_game_end();

	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level == 0)
		return;

	value = ed.get_info(_2P) - ed.get_info(_1P);

	if (level == 2) {
		for (int x = 1; x <= width; x++)
		{
			for (int y = 1; y <= height; y++)
			{
				int pointx = min(x - 1, width - x);
				int pointy = min(y - 1, height - y);

				if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
					value += min(pointx, pointy);
				else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
					value -= min(pointx, pointy);
			}
		}
	}
	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}

