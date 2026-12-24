#include"RULES_and_MAKE_MOVE.h"

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	DISC = 1,
	TOTAL
} KTS;

vector<int> koma_board_object_number_othello = { DISC };	//処理における駒の名前
string koma_display_object_othello[] = { "〇" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_othello[] = { "d" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_othello() {

	koma_board_object_number = koma_board_object_number_othello;
	koma_display_object = koma_display_object_othello;
	koma_command_name = koma_command_name_othello;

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

int neighbor[8][2] =
{
	{ 1,0 },
	{-1,0 },
	{ 0,1 },
	{ 0,-1 },
	{ 1,1 },
	{-1,1 },
	{ 1,-1 },
	{-1,-1 }
};

bool can_turn_over(RULES_and_MAKE_MOVE& rm, int ox, int oy, int player_name)
{

	for (int dir = 0; dir < 8; dir++) {

		int x = ox;
		int y = oy;

		bool cond1_flag = false; // 条件１：隣接が相手のコマ

		while (true)
		{
			x += neighbor[dir][0];
			y += neighbor[dir][1];

			if (rm.get_player_name_from_pnboard(xy_to_pos(x, y)) == OPPONENT_PLAYER(player_name))
			{
				cond1_flag = true;
			}
			else if (rm.get_player_name_from_pnboard(xy_to_pos(x, y)) == player_name && cond1_flag)
			{
				return true;
			}
			else
			{
				break;
			}
		}
	}

	return false;

}

void turn_over(RULES_and_MAKE_MOVE& rm, int ox, int oy, int player_name)
{

	for (int dir = 0; dir < 8; dir++) {

		int x = ox;
		int y = oy;

		bool cond1_flag = false; // 条件１：隣接が相手のコマ
		bool can_turn_over_flag = false; // ひっくり返せる

		while (true)
		{
			x += neighbor[dir][0];
			y += neighbor[dir][1];

			if (rm.get_player_name_from_pnboard(xy_to_pos(x, y)) == OPPONENT_PLAYER(player_name))
			{
				cond1_flag = true;
			}
			else if (rm.get_player_name_from_pnboard(xy_to_pos(x, y)) == player_name && cond1_flag)
			{
				can_turn_over_flag = true;
				break;
			}
			else
			{
				break;
			}
		}

		x = ox;
		y = oy;

		if (can_turn_over_flag) {
			while (true)
			{
				x += neighbor[dir][0];
				y += neighbor[dir][1];

				if (rm.get_player_name_from_pnboard(x, y) == OPPONENT_PLAYER(player_name))
				{
					rm.del_koma_data(xy_to_pos(x, y));
					rm.add_koma_data(xy_to_pos(x, y), DISC, player_name);
				}
				else
				{
					break;
				}
			}
		}
	}

	return;
}

static int value_masu_size_6[2][6][6] =
{
	{
		{ 45,-11, 4, 4,-11, 45 },
		{ -11,-16, 1, 1,-16,-11 },
		{ 4,  1, 0, 0,  1,  4 },
		{ 4,  1, 0, 0,  1,  4 },
		{ -11,-16, 1, 1,-16,-11 },
		{ 45,-11, 4, 4,-11, 45 }
	},
	{
		{ 45,-11, 4, 4,-11, 45 },
		{ -11,-16, 1, 1,-16,-11 },
		{ 4,  1, 0, 0,  1,  4 },
		{ 4,  1, 0, 0,  1,  4 },
		{ -11,-16, 1, 1,-16,-11 },
		{ 45,-11, 4, 4,-11, 45 }
	}
};

/*
static int value_masu_size_6[6][6] = {
										{ 100,-40,20,20,-40,100} ,
										{ -40,-80,1, 1,-80 ,-40},
										{ 20 , 1 ,0 ,0 , 1 , 20},
										{ 20 , 1 ,0 ,0 , 1 , 20},
										{ -40,-80,1 ,1 ,-80,-40},
										{ 100,-40,20,20,-40,100} 
										{  45,-11, 4, 4,-11, 45},
										{ -11,-16, 1, 1,-16,-11},
										{   4,  1, 0, 0,  1,  4},
										{   4,  1, 0, 0,  1,  4},
										{ -11,-16, 1, 1,-16,-11},
										{  45,-11, 4, 4,-11, 45}
};
*/

static int value_masu_size_4[2][4][4] = 
{
	{
										{ 100,0,0,100},
										{ 0, 0, 0,  0},
										{ 0 ,0 ,0,  0},
										{100,0 ,0,100}
	},
	{
										{ 100,0,0,100},
										{ 0, 0, 0,  0},
										{ 0 ,0 ,0,  0},
										{100,0 ,0,100}
	}
};

static int value_masu_size_8[2][8][8] = 
{ 
	{
										{ 100,-40,20, 5, 5,20,-40,100} ,
										{ -40,-80,-1,-1,-1,-1,-80,-40},
										{ 20 , -1, 5 ,1 ,1, 5 ,-1, 20},
										{  5 , -1 ,1 ,0 ,0, 1 ,-1,  5},
										{  5 , -1 ,1 ,0 ,0, 1 ,-1,  5},
										{ 20 ,  1 ,5 ,1 ,1, 5 ,-1 ,20},
										{ -40,-80,-1 ,-1,-1,-1,-80,-40},
										{ 100,-40,20 ,5 , 5,20,-40,100}
	},
	{
										{ 100,-40,20, 5, 5,20,-40,100} ,
										{ -40,-80,-1,-1,-1,-1,-80,-40},
										{ 20 , -1, 5 ,1 ,1, 5 ,-1, 20},
										{  5 , -1 ,1 ,0 ,0, 1 ,-1,  5},
										{  5 , -1 ,1 ,0 ,0, 1 ,-1,  5},
										{ 20 ,  1 ,5 ,1 ,1, 5 ,-1 ,20},
										{ -40,-80,-1 ,-1,-1,-1,-80,-40},
										{ 100,-40,20 ,5 , 5,20,-40,100}
	}
};


void RULES_and_MAKE_MOVE::set_value_masu(const vector<int>& value_masu_seed) {

	//  (x,dn)
	//  (0,0) (1,0) (2,0)   
	//        (0,1) (1,1)
	//              (0,2)
	//        


	if (width == 4) {
		int inc = 0;
		for (int x = 0; x < width / 2; x++) {
			for (int dn = 0; dn < width / 2 - x; dn++) {
				value_masu_size_4[m_masu_idx][dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_4[m_masu_idx][height - 1 - dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_4[m_masu_idx][dn][width - 1 - dn - x] = value_masu_seed[dn + inc];
				value_masu_size_4[m_masu_idx][height - 1 - dn][width - 1 - dn - x] = value_masu_seed[dn + inc];

				if (x != 0) {
					value_masu_size_4[m_masu_idx][dn + x][dn] = value_masu_seed[dn + inc];
					value_masu_size_4[m_masu_idx][dn + x][height - 1 - dn] = value_masu_seed[dn + inc];
					value_masu_size_4[m_masu_idx][width - 1 - dn - x][dn] = value_masu_seed[dn + inc];
					value_masu_size_4[m_masu_idx][width - 1 - dn - x][height - 1 - dn] = value_masu_seed[dn + inc];
				}
			}
			inc += (width / 2 - x);
		}
	}
	else if (width == 6) {
		int inc = 0;
		for (int x = 0; x < width / 2; x++) {
			for (int dn = 0; dn < width / 2 - x; dn++) {
				value_masu_size_6[m_masu_idx][dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_6[m_masu_idx][height - 1 - dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_6[m_masu_idx][dn][width - 1 - dn - x] = value_masu_seed[dn + inc];
				value_masu_size_6[m_masu_idx][height - 1 - dn][width - 1 - dn - x] = value_masu_seed[dn + inc];

				if (x != 0) {
					value_masu_size_6[m_masu_idx][dn + x][dn] = value_masu_seed[dn + inc];
					value_masu_size_6[m_masu_idx][dn + x][height - 1 - dn] = value_masu_seed[dn + inc];
					value_masu_size_6[m_masu_idx][width - 1 - dn - x][dn] = value_masu_seed[dn + inc];
					value_masu_size_6[m_masu_idx][width - 1 - dn - x][height - 1 - dn] = value_masu_seed[dn + inc];
				}
			}
			inc += (width / 2 - x);
		}
	}
	else if (width == 8) {
		int inc = 0;
		for (int x = 0; x < width / 2; x++) {
			for (int dn = 0; dn < width / 2 - x; dn++) {
				value_masu_size_8[m_masu_idx][dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_8[m_masu_idx][height - 1 - dn][dn + x] = value_masu_seed[dn + inc];
				value_masu_size_8[m_masu_idx][dn][width - 1 - dn - x] = value_masu_seed[dn + inc];
				value_masu_size_8[m_masu_idx][height - 1 - dn][width - 1 - dn - x] = value_masu_seed[dn + inc];

				if (x != 0) {
					value_masu_size_8[m_masu_idx][dn + x][dn] = value_masu_seed[dn + inc];
					value_masu_size_8[m_masu_idx][dn + x][height - 1 - dn] = value_masu_seed[dn + inc];
					value_masu_size_8[m_masu_idx][width - 1 - dn - x][dn] = value_masu_seed[dn + inc];
					value_masu_size_8[m_masu_idx][width - 1 - dn - x][height - 1 - dn] = value_masu_seed[dn + inc];
				}
			}
			inc += (width / 2 - x);
		}
	}

}


//==========================================処理==========================================
void RULES_and_MAKE_MOVE::state_board_othello(int level, int sb_debug)
{
	if (sb_debug == SD_SETBD) { //何もしない
	}
	else if (sb_debug == 0) {
		add_koma_data(xy_to_pos(width / 2, height / 2), DISC, _1P);
		add_koma_data(xy_to_pos(width / 2 + 1, height / 2), DISC, _2P);
		add_koma_data(xy_to_pos(width / 2, height / 2 + 1), DISC, _2P);
		add_koma_data(xy_to_pos(width / 2 + 1, height / 2 + 1), DISC, _1P);

		if (level == 0) {
			m_masu_idx = _1P;
			set_value_masu({ -20, -12, -20, -24, -19, -21 });
			m_masu_idx = _2P;
			set_value_masu({ -20, -12, -20, -24, -19, -21 });
		}
		else {
			m_masu_idx = _1P;
			set_value_masu({ 41,-22,4,1,-8,4 });
			m_masu_idx = _2P;
			set_value_masu({ 41,-22,4,1,-8,4 });
		}
	}
	else if (sb_debug == SD_OPT) { //set_value_masu を操作しない
		add_koma_data(xy_to_pos(width / 2, height / 2), DISC, _1P);
		add_koma_data(xy_to_pos(width / 2 + 1, height / 2), DISC, _2P);
		add_koma_data(xy_to_pos(width / 2, height / 2 + 1), DISC, _2P);
		add_koma_data(xy_to_pos(width / 2 + 1, height / 2 + 1), DISC, _1P);
	}
	else {
		add_koma_data(xy_to_pos(1, 1), DISC, _1P);
		add_koma_data(xy_to_pos(1, 2), DISC, _1P);
		add_koma_data(xy_to_pos(1, 3), DISC, _1P);
		add_koma_data(xy_to_pos(1, 4), DISC, _1P);
		add_koma_data(xy_to_pos(1, 5), DISC, _1P);
		add_koma_data(xy_to_pos(1, 6), DISC, _1P);
		add_koma_data(xy_to_pos(2, 2), DISC, _1P);
		add_koma_data(xy_to_pos(2, 3), DISC, _1P);
		add_koma_data(xy_to_pos(2, 4), DISC, _1P);
		add_koma_data(xy_to_pos(2, 5), DISC, _1P);
		add_koma_data(xy_to_pos(2, 6), DISC, _1P);
		add_koma_data(xy_to_pos(3, 3), DISC, _1P);
		add_koma_data(xy_to_pos(3, 4), DISC, _1P);
		add_koma_data(xy_to_pos(3, 5), DISC, _1P);
		add_koma_data(xy_to_pos(3, 6), DISC, _1P);
		add_koma_data(xy_to_pos(4, 6), DISC, _1P);

		add_koma_data(xy_to_pos(4, 1), DISC, _2P);
		add_koma_data(xy_to_pos(4, 2), DISC, _2P);
		add_koma_data(xy_to_pos(4, 3), DISC, _2P);
		add_koma_data(xy_to_pos(4, 4), DISC, _2P);
		add_koma_data(xy_to_pos(4, 5), DISC, _2P);
		add_koma_data(xy_to_pos(5, 3), DISC, _2P);
		add_koma_data(xy_to_pos(5, 4), DISC, _2P);
		add_koma_data(xy_to_pos(6, 3), DISC, _2P);
		add_koma_data(xy_to_pos(6, 4), DISC, _2P);
		add_koma_data(xy_to_pos(6, 5), DISC, _2P);
	}
}



bool RULES_and_MAKE_MOVE::legal_othello(TE mov, bool uw_flag)
{
	if (mov.is_pass())
	{
		// 他に合法手があれば pass は非合法手
#if PRINT_ILlegal
		illegal_id = 4;
#endif
		for (int y = 1; y <= height; y++) {
			for (int x = 1; x <= width; x++) {
				if (get_koma_type_from_board(xy_to_pos(x, y)) == EMPTY) {
					if (can_turn_over(*this, x, y, mov.get_player_name())) return false;
				}
			}
		}
		return true;
	}

	/* 自コマしか動かせない・指定のコマがない は put_te() でチェックするのでここでは不要
	if (mov.get_player_name() == _1P && mov.get_koma_type() != DISC)
	{
#if PRINT_ILlegal
		illegal_id = 0;
#endif
		return false;
	}
	else if (mov.get_player_name() == _2P && mov.get_koma_type() != DISC)
	{
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}
	*/

	if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY) {
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}

	if (can_turn_over(*this, mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_player_name())) {
		return true;
	}

#if PRINT_ILlegal
	illegal_id = 3;
#endif
	return false;
}


bool RULES_and_MAKE_MOVE::put_TE_after_process_othello(TE mov)		//問題なければtrueを返す
{
	turn_over(*this, mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_player_name());
	return true;
}

void RULES_and_MAKE_MOVE::check_game_end_othello(int level)
{
	ed.init(get_player_num());

	ed.set_info(_1P, get_koma_data_size(_1P));
	ed.set_info(_2P, get_koma_data_size(_2P));
	Timeevaf.start(othello_put_check_legal_exist);
	if ((check_legal_exist(_1P, false) == false && check_legal_exist(_2P, false) == false)) //パスを抜いた合法手存在チェック
	{
		end_id.push_back(1);
		//fprintf(stderr, "cgeo(1P%d 2P%d) lv=%d", ed.get_info(_1P), ed.get_info(_2P), level);
		Timeevaf.end(othello_put_check_legal_exist);
		if (level == 0) {
			if (ed.get_info(_1P) > ed.get_info(_2P))
			{
				ed.set_win_player(_2P);
			}
			else if (ed.get_info(_2P) > ed.get_info(_1P))
			{
				ed.set_win_player(_1P);
			}
			else
			{
				ed.set_draw();
			}
		}
		else {
			if (ed.get_info(_1P) > ed.get_info(_2P))
			{
				ed.set_win_player(_1P);
			}
			else if (ed.get_info(_2P) > ed.get_info(_1P))
			{
				ed.set_win_player(_2P);
			}
			else
			{
				ed.set_draw();
			}
		}
		return;
	}
	Timeevaf.end(othello_put_check_legal_exist);
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_othello(int level)
{
	int value = 0;

	check_game_end(level);
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level == 1) {
		value = ed.get_info(_2P) - ed.get_info(_1P);
		ed.set_value(_1P, -value);
		ed.set_value(_2P, value);
		return;
	}

	//TE cond_mov;

	if (width == 6 && height == 6)
	{
		for (int x = 1; x <= width; x++)
		{
			for (int y = 1; y <= height; y++)
			{
				if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
					value += value_masu_size_6[m_masu_idx][x - 1][y - 1];
				else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
					value -= value_masu_size_6[m_masu_idx][x - 1][y - 1];
			}
		}
	}
	else if (width == 8 && height == 8)
	{
		for (int x = 1; x <= width; x++)
		{
			for (int y = 1; y <= height; y++)
			{
				if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
					value += value_masu_size_8[m_masu_idx][x - 1][y - 1];
				else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
					value -= value_masu_size_8[m_masu_idx][x - 1][y - 1];
			}
		}
	}
	else if (width == 4 && height == 4)
	{
		for (int x = 1; x <= width; x++)
		{
			for (int y = 1; y <= height; y++)
			{
				if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
					value += value_masu_size_4[m_masu_idx][x - 1][y - 1];
				else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
					value -= value_masu_size_4[m_masu_idx][x - 1][y - 1];
			}
		}
	}

	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
