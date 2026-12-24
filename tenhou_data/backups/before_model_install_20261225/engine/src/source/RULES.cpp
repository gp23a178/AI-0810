#include"RULES_and_MAKE_MOVE.h"
#include <AI.h>
#ifdef __linux__
#include "terminal_predictions.h"
#endif

int assist_param[B_ASSIST_NUM]; // 支援用情報で利用する各ゲーム独自パラメータを格納するための領域(0～93の値を入れること) 将来的には Boardとかに移したい

char color_code_bd[][8] =
{
	"\x1b[36m","\x1b[31m","\x1b[32m","\x1b[33m","\x1b[37m","\x1b[34m"
};

char color_code_kd[][15] =
{
	"\x1b[36m","\x1b[31m","\x1b[33m","\x1b[35m",
	"\x1b[37m",
	"\x1b[96m","\x1b[91m","\x1b[93m","\x1b[95m",
	"\x1b[37m","\x1b[97m",
	"\x1b[36m","\x1b[31m","\x1b[33m","\x1b[35m",
};

//==========================================設定==========================================
RULES_and_MAKE_MOVE::RULES_and_MAKE_MOVE()
{
	game_select = GM_OTHELLO;//実行時に初めに起動するゲームの指定(対応する数はOVEROALL参照)

	width = 6;
	height = 6;

}

// 引数を std::ostream& にする
void RULES_and_MAKE_MOVE::koma_data_dumpf(std::ostream& os)
{
	for (int pname = 0; pname < get_max_player_num(); pname++) {
		for (int idx = 0; idx < get_koma_data_size(pname); idx++) {
			os << koma_command_name[get_object_idx(get_koma_data(pname, idx))];
			if (board_usage_flag) {
				os << (char)(get_x(idx, pname) + '@');
				os << (char)(get_y(idx, pname) + '0');
			}
		}
		os << " ";
	}
	os << (char)('0' + (int)get_koma_data_ext_size());

	for (int idx = 0; idx < (int)get_koma_data_ext_size(); idx++) {
		int data = get_koma_data_ext(idx);
		if (data < 0) {
			os << "-";
			data = abs(data);
		}
		if (data > ('~' - '0')) {
			data -= ('~' - '0');
			int hw = 0;
			while (true) {
				if ((data >> (hw * 3)) != 0)
					hw++;
				else {
					hw--;
					break;
				}
			}
			for (; hw >= 0; hw--) {
				os << (char)('!' + ((data >> (hw * 3)) & 0x7));
			}
			os << "~";
		}
		else {
			os << (char)('0' + data);
		}
	}
	os << "\n";
}
void RULES_and_MAKE_MOVE::koma_data_dumpf(FILE* fpo)
{
	std::ostringstream oss;
	koma_data_dumpf(oss); // 新しい方を呼ぶ
	fprintf(fpo, "%s", oss.str().c_str()); // まとめてファイルに出力
}

void RULES_and_MAKE_MOVE::set_assist_param(const vector<int>& assist_in)
{

	switch (game_select) {
	case GM_IGO:
		break;
	case GM_OTHELLO:
		break;
	case GM_SHOGI:
		set_assist_param_shogi(assist_in);
		break;
	case GM_NOCCA_NOCCA:
		break;
	case GM_CONNECT_FOUR:
		break;
	case GM_GOMOKU:
		break;
	case GM_CHESS:
		break;
	case GM_CHECKERS:
		break;
	case GM_MAHJONG:
		set_assist_param_mahjong(assist_in);
		break;
	case GM_Millionaire:
		break;
	case GM_SUZUMEJONG:
		set_assist_param_suzumejong(assist_in);
		break;
	case GM_CHINESE_CHECKERS:
		break;
	case GM_QUORIDOR:
		break;
	case GM_POKER:
		break;
	default:
		break;
	}
}
//========================================================================================





//==========================================処理==========================================

//現在のボードの初期化を行う関数
void RULES_and_MAKE_MOVE::reset_Board(int level, int sb_debug)
{
	int max_player_num = 2;
	use_ren_flag = false;

	switch (game_select) {
	case GM_IGO:
		init_koma_array_igo();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_igo, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_OTHELLO:
		init_koma_array_othello();
		//legal = [&](TE a, bool b) { return this->legal_othello(a, b); };
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_othello, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_SHOGI:
		init_koma_array_shogi();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_shogi, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_NOCCA_NOCCA:
		init_koma_array_nocca();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_nocca, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_CONNECT_FOUR:
		init_koma_array_connect4();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_connect4, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_GOMOKU:
		init_koma_array_gomoku();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_gomoku, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_CHESS:
		init_koma_array_chess();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_chess, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_CHECKERS:
		init_koma_array_checkers();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_checkers, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_MAHJONG:
		max_player_num = PN_TOTAL;
		init_koma_array_mahjong();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_mahjong, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_Millionaire:
		max_player_num = PN_TOTAL_PLAYING_CARD;
		init_koma_array_millionaire();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_millionaire, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_SUZUMEJONG:
		max_player_num = PN_TOTAL;
		init_koma_array_suzumejong();
		//legal = [&](TE a, bool b) { return this->legal_comjong(a, b); };
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_comjong, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_CHINESE_CHECKERS:
		max_player_num = 6;
		init_koma_array_chinesecheckers();
		//legal = std::bind(&RULES_and_MAKE_MOVE::legal_chinesecheckers, this, std::placeholders::_1, std::placeholders::_2);
		break;
	case GM_QUORIDOR:
		max_player_num = 4;
		init_koma_array_quoridor();
		break;
	case GM_POKER:
		max_player_num = PN_TOTAL_PLAYING_CARD;
		init_koma_array_poker();
		break;
	default:
		break;
	}

	set_game_mode(game_select);

	if (get_round() >= get_max_round() || get_round() < 0) {
		set_round(0);
		//fprintf(stderr, "player_num=%d\n", get_player_num());
		init_tscore();
		//fprintf(stderr, "(%d %d %d %d)\n", get_tscore(_1P), get_tscore(_2P), get_tscore(_3P), get_tscore(_4P));
	}

	//fprintf(stderr, "pn:%d\n", player_name_size);

	Clear_koma_data(max_player_num);
	Clear_board();
#if DEBUG_Past_TE
	past_TE.clear();
#endif

	state_board(level, sb_debug);
	koma_type_quantity = (int)koma_board_object_number.size();

	play_comand_additional_information_quantity = (int)play_comand_additional_information.size();

	//set_TE(&latest_mov, KOMA_TEMOCHI, 0, 0, GRAY);
}


void RULES_and_MAKE_MOVE::state_board(int level, int sb_debug)
{
	if (sb_debug != SD_SETBD) {
		clear_koma_data_ext(); //初期盤面で koma_data_extを使う場合は state_board で設定するとよい
	}

	switch (game_select) {
	case GM_IGO:
		state_board_igo(sb_debug);
		break;
	case GM_OTHELLO:
		state_board_othello(level, sb_debug);
		break;
	case GM_SHOGI:
		state_board_shogi(sb_debug);
		break;
	case GM_NOCCA_NOCCA:
		state_board_nocca(sb_debug);
		break;
	case GM_CONNECT_FOUR:
		break;
	case GM_GOMOKU:
		state_board_gomoku(sb_debug);
		break;
	case GM_CHESS:
		state_board_chess(sb_debug);
		break;
	case GM_CHECKERS:
		state_board_checkers(sb_debug);
		break;
	case GM_MAHJONG:
		state_board_mahjong(sb_debug);
		break;
	case GM_Millionaire:
		state_board_millionaire(sb_debug);
		break;
	case GM_SUZUMEJONG:
		state_board_suzumejong(sb_debug);
		break;
	case GM_CHINESE_CHECKERS:
		state_board_chinesecheckers(sb_debug);
		break;
	case GM_QUORIDOR:
		state_board_quoridor(sb_debug);
		break;
	case GM_POKER:
		state_board_poker(sb_debug);
		break;
	default:
		break;
	}

	ed.init(get_player_num()); //終局状態の初期化(m_playe_numrが確定していること)

}


void RULES_and_MAKE_MOVE::check_game_end(int level)
{
	end_id.clear();
	if (ed.is_unresolved()) {
		return;
	}
	switch (game_select) {
	case GM_IGO:
		check_game_end_igo();
		break;
	case GM_OTHELLO:
		check_game_end_othello(level);
		break;
	case GM_SHOGI:
		check_game_end_shogi();
		break;
	case GM_NOCCA_NOCCA:
		check_game_end_nocca();
		break;
	case GM_CONNECT_FOUR:
		check_game_end_connect4();
		break;
	case GM_GOMOKU:
		check_game_end_gomoku();
		break;
	case GM_CHESS:
		check_game_end_chess();
		break;
	case GM_CHECKERS:
		check_game_end_checkers();
		break;
	case GM_MAHJONG:
		//check_game_end_mahjong();
		check_game_end_comjong();
		break;
	case GM_Millionaire:
		check_game_end_millionaire();
		break;
	case GM_SUZUMEJONG:
		check_game_end_comjong();
		break;
	case GM_CHINESE_CHECKERS:
		check_game_end_chinesecheckers();
		break;
	case GM_QUORIDOR:
		check_game_end_quoridor();
		break;
	case GM_POKER:
		check_game_end_poker();
		break;
	default:

		////テンプレート////

		bool mov_exist_flag = false;
		ed.init(get_player_num());

		for (int p = 0; p < get_player_num(); p++)
		{
			ed.set_info(p, get_koma_data_size(p)); // _1P～_4Pが 0～3であることが前提
			if (check_legal_exist(_1P, false))
				mov_exist_flag = true;
		}

		if (!mov_exist_flag) {
			int best_val = 0;
			for (int p = 0; p < get_player_num(); p++)
			{
				if (best_val < ed.get_info(p)) {
					best_val = ed.get_info(p);
					ed.set_win_player(p);
				}
				else if (best_val == ed.get_info(p)) {
					ed.set_draw();
				}
			}
		}
	}
}



int RULES_and_MAKE_MOVE::get_next_player(int player_name)	
{
	switch (game_select) {
	case GM_IGO:
		break;
	case GM_OTHELLO:
		break;
	case GM_SHOGI:
		break;
	case GM_NOCCA_NOCCA:
		break;
	case GM_CONNECT_FOUR:
		break;
	case GM_GOMOKU:
		break;
	case GM_CHESS:
		break;
	case GM_CHECKERS:
		return get_next_player_checkers(player_name);
	case GM_MAHJONG:
		//return get_next_player_mahjong(player_name);
		return get_next_player_comjong(player_name);
	case GM_Millionaire:
		return get_next_player_millionaire(player_name);
	case GM_SUZUMEJONG:
		return get_next_player_comjong(player_name);
	case GM_CHINESE_CHECKERS:
		return get_next_player_chinesecheckers(player_name);
	case GM_QUORIDOR:
		return get_next_player_quoridor(player_name);
	case GM_POKER:
		return get_next_player_poker(player_name);
	default:
		break;
	}

	switch (player_name) {
	case _1P:
		return _2P;
	case _2P:
		return _1P;
	default:
		fprintf(stderr, "Error: Illegal player_name=%d\n", player_name);
		exit(1);
	}

	return  PN_TOTAL; //エラーとして利用
}

#if TF_MODE
string RULES_and_MAKE_MOVE::get_board_string(int player_name)
{
	string result;

	result += '0' + player_name;

	for (int y = 1; y <= width; y++) {
		for (int x = 1; x <= width; x++) {
			int inc = ('0' + get_player_name_from_pnboard(x, y) * get_max_player_num() + get_koma_type_from_board(x, y));
			if ( (inc > '~' - '0') || (inc < '!' - '0')) {
				fprintf(stderr, "Error: get_board_string range over((%d,%d), p=%d, kt=%d)\n"
								,x,y, get_player_name_from_pnboard(x, y), get_koma_type_from_board(x, y));
				exit(1);
			}
			result += ('0' + inc);
		}
	}
	return result;
}

void RULES_and_MAKE_MOVE::set_nn_input(int player_name, float* data) {
	int idx = 0;
	for (int y = 1; y <= height; y++) {
		for (int x = 1; x <= width; x++) {
			if (get_player_name_from_pnboard(x, y) == player_name)
				data[idx] = 1.0;
			else if (get_player_name_from_pnboard(x, y) == OPPONENT_PLAYER(player_name))
				data[idx] = -1.0;
			else
				data[idx] = 0.0;
			idx++;
		}
	}
}

#endif

/*========================================================================
機能  盤面を評価する（評価関数本体）
引数　AIのレベル
戻値  AIのレベルに応じた評価値
========================================================================*/

//AIの関数で実際に使っている関数。一応ここに置いているだけなので、特に変更する必要はなし。

void RULES_and_MAKE_MOVE::ValueBoard(int level)
{
	switch (game_select) {
	case GM_IGO:
		Value_igo(level);
		return;
	case GM_OTHELLO:
		Value_othello(level);
		return;
	case GM_SHOGI:
		Value_shogi(level);
		return;
	case GM_NOCCA_NOCCA:
		Value_nocca(level);
		return;
	case GM_CONNECT_FOUR:
		Value_connect4(level);
		return;
	case GM_GOMOKU:
		Value_gomoku(level);
		return;
	case GM_CHESS:
		Value_chess(level);
		return;
	case GM_CHECKERS:
		Value_checkers(level);
		return;
	case GM_MAHJONG:
		Value_mahjong(level);
		return;
	case GM_Millionaire:
		Value_millionaire(level);
		return;
	case GM_SUZUMEJONG:
		Value_suzumejong(level);
		return;
	case GM_CHINESE_CHECKERS:
		Value_chinesecheckers(level);
		return;
	case GM_QUORIDOR:
		Value_quoridor(level);
		return;
	case GM_POKER:
		Value_poker(level);
		return;
	default:
		for(int pn = 0; pn<get_player_num();pn++)
			ed.set_value(pn, 0);
		return;
	}
}

void RULES_and_MAKE_MOVE::Print_Board(int mode, FILE* fp)
{
	bool color_flag = true;

	//fprintf(stderr, "fileno=%d\n", fileno(fp));

#ifndef __GNUC__
	if (fileno(fp) >= 3)
		color_flag = false;
#endif

	if (board_usage_flag) {
		int x, y, e;
		int min_x, max_x, min_y, max_y;

		if (game_select == GM_SHOGI) {
			Print_TM_board(_2P);
		}

		if (mode == 0) {
			min_x = 1;
			max_x = width;
			min_y = 1;
			max_y = height;
		}
		else {
			min_x = 0;
			max_x = width + 1;
			min_y = 0;
			max_y = height + 1;
		}

		//上の「A　B　C…」の表示
		fprintf(fp, "  ");
		for (int x = min_x; x <= max_x; x++) {
			if (x > 0 && x <= width)
				fprintf(fp, "   %c", 'A' + (x - 1));
			else
				fprintf(fp, "    ");
		}
		fprintf(fp, "\n");

		if (mode == 0) {
			//上の横線の表示
			fprintf(fp, "   ");
			for (int i = 1; i <= width; i++)
				fprintf(fp, "----");
			fprintf(fp, "-\n");
		}

		for (y = min_y; y <= max_y; y++)
		{
			//数字が入っている行の左の縦線の表示
			if (mode == 0)
				fprintf(fp, "%2d|", y);
			else if (y > 0 && y <= height)
				fprintf(fp, "%2d ", y);
			else
				fprintf(fp, "   ");

			//盤内の駒やマスの表示
			for (x = min_x; x <= max_x; x++)
			{
				e = 0;
				for (int i = 0; i < koma_type_quantity; i++)
				{
					if (get_koma_type_from_board(xy_to_pos(x, y)) == koma_board_object_number[i])
					{
						e = 1;
						int pn = get_player_name_from_pnboard(xy_to_pos(x, y));
						if (pn <= _6P) {
							if (color_flag) {
								fprintf(fp, "%s", color_code_bd[pn]);
								fprintf(fp, "　%s", koma_display_object[i].c_str());
								fprintf(fp, "\x1b[0m");
							}
							else {
								fprintf(fp, "　%d ", pn);
							}
						}
						else
						{
							fprintf(fp, "　%s", koma_display_object[i].c_str());
						}
					}
				}
				if (e == 0) {
					if (get_koma_type_from_board(xy_to_pos(x, y)) == EMPTY && get_player_name_from_pnboard(xy_to_pos(x, y)) == EMPTY)
						fprintf(fp, "　・");
					else if (get_koma_type_from_board(xy_to_pos(x, y)) == BOUND && get_player_name_from_pnboard(xy_to_pos(x, y)) == BOUND) {
						fprintf(fp, "　■");
					}
					else {
						fprintf(fp, "　(%d,%d)", get_koma_type_from_board(xy_to_pos(x, y)), get_player_name_from_pnboard(xy_to_pos(x, y)));
					}
				}

			}

			if (mode == 0)
				fprintf(fp, " |\n");	//数字が入っている行の右の縦線の表示
			else
				fprintf(fp, "\n");	//数字が入っている行の右の縦線の表示
			//数字が入っていない行の縦線の表示
			if (y < max_y)
			{
				if (mode == 0)
					fprintf(fp, "  |");
				else
					fprintf(fp, "   ");
				for (int i = 1; i <= width; i++)
					fprintf(fp, "　　");
				if (mode == 0)
					fprintf(fp, " |\n");
				else
					fprintf(fp, "  \n");
			}
		}

		if (mode == 0) {
			//下の横線の表示
			fprintf(fp, "   ");
			for (int a = 1; a <= width; a++)
				fprintf(fp, "----");
			fprintf(fp, "-\n");
		}

		if (game_select == GM_SHOGI) {
			Print_TM_board(_1P);
		}
	}
	else {
		koma_data_print(fp);
	}
}

void RULES_and_MAKE_MOVE::Past_Print_Board(int max_num, FILE *fp)
{
	int past_num = 0;

	while (past_num < max_num) {
		fprintf(fp, "-------------------------%d手前---------------------------\n", past_num);
#if DEBUG_Past_TE
		print_TE(get_past_TE(), fp);
		fprintf(fp, "next=P%d\n", pn_to_disppn(get_next_player(get_past_TE().get_player_name())));
#endif
		Print_Board(1, fp);
		print_koma_data_ext(fp);
		if (!pop_koma_data()) // pop_koma_data失敗
			break;
		past_num++;
	}
#if !DEBUG_Past_TE
	fprintf(fp, "正確な過去盤面の表示には OVERALL.h の DEBUG_Past_TE を有効にしてください(動作は遅くなる)\n");
#endif

}


void RULES_and_MAKE_MOVE::Print_TM_board(int player_name)
{
	if (player_name == _1P)
	{
		fprintf(stderr, "1P_持ち駒\n");
	}
	else if (player_name == _2P)
	{
		fprintf(stderr, "2P_持ち駒\n");
	}

	int count = 1;

	for (int i = 0; i < get_koma_data_size(player_name); i++)
	{
		if (is_tm(get_pos(i, player_name)))
		{
			for (int j = 0; j < koma_type_quantity; j++)
			{
				if (get_koma_type(player_name, i) == koma_board_object_number[j])
				{
					if (player_name <= _6P) {
						fprintf(stderr, "%s", color_code_bd[player_name]);
						fprintf(stderr, "　%s", koma_display_object[j].c_str());
						fprintf(stderr, "\x1b[0m");
					}
					else
					{
						fprintf(stderr, "　%s", koma_display_object[j].c_str());
					}
					count++;
				}
			}
		}
		if (count % 10 == 0) {
			fprintf(stderr, "\n");
			count++;
		}
	}
	fprintf(stderr, "\n\n");
}

void RULES_and_MAKE_MOVE::change_tscore() {

	switch (game_select) {
	case GM_IGO:
		break;
	case GM_OTHELLO:
		break;
	case GM_SHOGI:
		break;
	case GM_NOCCA_NOCCA:
		break;
	case GM_CONNECT_FOUR:
		break;
	case GM_GOMOKU:
		break;
	case GM_CHESS:
		break;
	case GM_CHECKERS:
		break;
	case GM_MAHJONG:
		break;
	case GM_Millionaire:
		break;
	case GM_SUZUMEJONG:
		break;
	case GM_CHINESE_CHECKERS:
		break;
	case GM_POKER:
		change_tscore_poker();
		return;
	default:
		break;
	}

	int wp = ed.get_win_player();
	if (wp >= _1P && wp <= get_player_num()) {
		set_tscore(wp, get_tscore(wp) + 1); //勝利プレイヤを +1
	}

}

void RULES_and_MAKE_MOVE::print_koma_data_ext(FILE* fp) {
	fprintf(fp, "data_ext");
	for (int idx = 0; idx < (int)get_koma_data_ext_size(); idx++) {
		fprintf(fp, ",%d", get_koma_data_ext(idx));
	}
	fprintf(fp, "\n");
	switch (game_select) {
	case GM_IGO:
		break;
	case GM_OTHELLO:
		break;
	case GM_SHOGI:
		break;
	case GM_NOCCA_NOCCA:
		break;
	case GM_CONNECT_FOUR:
		break;
	case GM_GOMOKU:
		break;
	case GM_CHESS:
		break;
	case GM_CHECKERS:
		break;
	case GM_MAHJONG:
		print_koma_data_ext_mahjong(fp);
		break;
	case GM_Millionaire:
		print_koma_data_ext_daifugo(fp);
		break;
	case GM_SUZUMEJONG:
		print_koma_data_ext_suzume(fp);
		break;
	case GM_CHINESE_CHECKERS:
	default:
		break;
	}
}

void RULES_and_MAKE_MOVE::koma_data_print(FILE* fp) {

	//fprintf(stderr, "(%zd %zd %zd)\n", koma_data.size(), koma_data[0].size(), koma_data[1].size());
	bool color_flag = true;

#ifndef __GNUC__
	if (fileno(fp) >= 3)
		color_flag = false;
#endif


	int first_zone = 0;
#ifdef __linux__
	if (print_terminal_predictions(*this, fp)) first_zone = 4;
#endif
	for (int pname = first_zone; pname < get_max_player_num(); pname++) {

		if (get_koma_data_size(pname) > 0)
			fprintf(fp, "p%d,", pname + 1);
		for (int idx = 0; idx < get_koma_data_size(pname); idx++) {
			int kt_ext = get_koma_data(pname, idx);
			int kt = kt_ext & 0x3f; //麻雀では副露で上位ビットを別に利用しているのでマスク
			bool furo_flag = (kt_ext >> 6) ? true : false;

			if (pname < PN_TOTAL) {
				if (color_flag)
					fprintf(fp, "%s", color_code_kd[pname]);
				if (furo_flag)
					fprintf(fp, "*%s,", koma_command_name[get_object_idx(kt)].c_str());
				else
					fprintf(fp, "%s,", koma_command_name[get_object_idx(kt)].c_str());
				if (color_flag)
					fprintf(fp, "\x1b[0m");
			}
			else
			{
				fprintf(fp, "%s,", koma_command_name[get_object_idx(kt)].c_str());
			}
		}
		if (get_koma_data_size(pname) > 0)
			fprintf(fp, "\n");
	}
}
