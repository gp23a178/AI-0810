#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	COIN = 1,
	TOTAL
} KTS;

vector<int> koma_board_object_number_connect4 = { COIN };	//処理における駒の名前
string koma_display_object_connect4[] = { "〇" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_connect4[] = { "c" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_connect4() {

	koma_board_object_number = koma_board_object_number_connect4;
	koma_display_object = koma_display_object_connect4;
	koma_command_name = koma_command_name_connect4;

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


//==========================================処理==========================================

bool RULES_and_MAKE_MOVE::legal_connect4(TE mov, bool uw_flag)
{
	if (mov.is_pass()) { // パス不可
#if PRINT_ILlegal
		illegal_id = 0;
#endif
		return false;
	}

	if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY) {//境界チェックなしの場合 passを除外しておく必要あり
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}

	if (mov.get_to_pos_y() != height && get_koma_type_from_board(xy_to_pos(mov.get_to_pos_x(), mov.get_to_pos_y() + 1)) == EMPTY) {
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_after_process_connect4(TE mov)		//問題なければtrueを返す
{
	return true;
}

void RULES_and_MAKE_MOVE::check_game_end_connect4()
{
	ed.init(get_player_num());

	int count[2];
	//縦がそろっているか
	for (int x = 1; x <= width; x++)
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int y = 1; y <= height; y++)
		{
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(0);
					ed.set_win_player(_1P);
					return;
				}
				else if(count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(1);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
		}
	}

	//横がそろっているか
	for (int y = 1; y <= height; y++)
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int x = 1; x <= width; x++)
		{
			if (get_player_name_from_pnboard(x, y) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(2);
					ed.set_win_player(_1P);
					return;
				}
				else if (count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(3);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
		}
	}


	//左下斜めがそろっているか
	int i = 0;
	for (int y = 1; y <= height - (4 - 1); y++)
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int x = 1; (y + i) <= height; x++)
		{
			if (get_player_name_from_pnboard(xy_to_pos(x, y + i)) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(4);
					ed.set_win_player(_1P);
					return;
				}
				else if (count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(xy_to_pos(x, y + i)) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(5);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
			i++;
		}
		i = 0;
	}

	//左下斜めその2がそろっているか
	i = 0;
	for (int x = 1; x <= width - (4 - 1); x++)
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int y = 1; (x + i) <= height; y++)
		{
			if (get_player_name_from_pnboard(xy_to_pos(x+i, y)) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(6);
					ed.set_win_player(_1P);
					return;
				}
				else if (count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(xy_to_pos(x+i, y)) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(7);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
			i++;
		}
		i = 0;
	}

	//右上斜めがそろっているか
	i = 0;
	for (int y = 1; y <= height - (4 - 1); y++) //この条件で良いのか要チェック
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int x = width; (y + i) <= height; x--)
		{
			if (get_player_name_from_pnboard(x, y+i) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(8);
					ed.set_win_player(_1P);
					return;
				}
				else if (count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(x, y+i) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(9);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
			i++;
		}
		i = 0;
	}

	//右上斜めその2がそろっているか
	i = 0;
	for (int x = width - (4 - 1); x <= width; x++)
	{
		count[_1P] = 0;
		count[_2P] = 0;
		for (int y = 1; (x - i) >= 1; y++)
		{
			if (get_player_name_from_pnboard(x-i, y) == _1P)
			{
				count[_1P]++;
				count[_2P] = 0;
				if (count[_1P] == 4)
				{
					end_id.push_back(10);
					ed.set_win_player(_1P);
					return;
				}
				else if (count[_1P] >= 2)
				{
					ed.add_info(_1P, 1);
				}
			}
			else if (get_player_name_from_pnboard(x-i, y) == _2P)
			{
				count[_1P] = 0;
				count[_2P]++;
				if (count[_2P] == 4)
				{
					end_id.push_back(11);
					ed.set_win_player(_2P);
					return;
				}
				else if (count[_2P] >= 2)
				{
					ed.add_info(_2P, 1);
				}
			}
			else {
				count[_1P] = 0;
				count[_2P] = 0;
			}
			i++;
		}
		i = 0;
	}

	for (int x = 1; x <= width; x++)
	{
		for (int y = 1; y <= height; y++)
		{
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == EMPTY)
				return;
		}
	}

	end_id.push_back(12);
	ed.set_draw();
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

void RULES_and_MAKE_MOVE::Value_connect4(int level)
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

	value = ed.get_info(_2P) - ed.get_info(_1P);

	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
