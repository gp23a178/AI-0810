#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
 B = 1,		
 BB,
 BBB,
 WB,
 WWB,
 BWB,
 WBB,
 W,
 WW,
 WWW,
 BW,
 BBW,
 WBW,
 BWW,
 TOTAL
} KTS;

vector<int> koma_board_object_number_nocca = { B,   BB,  BBB, WB,  WWB, BWB, WBB, W,   WW,  WWW, BW,  BBW, WBW, BWW };	//処理における駒の名前
string koma_display_object_nocca[] = { "1B","2B","3B","4B","5B","6B","7B","1W","2W","3W","4W","5W","6W","7W" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_nocca[] = { "1b","2b","3b","4b","5b","6b","7b","1w","2w","3w","4w","5w","6w","7w" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること


void RULES_and_MAKE_MOVE::init_koma_array_nocca() {

	koma_board_object_number = koma_board_object_number_nocca;
	koma_display_object = koma_display_object_nocca;
	koma_command_name = koma_command_name_nocca;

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


static int value_masu_size[5][8] = { { 0,0,1,4,8,13,24,1000},
										 { 0,0,2,5,9,14,25,1000},
										 { 0,0,2,5,9,14,25,1000},
										 { 0,0,2,5,9,14,25,1000},
										 { 0,0,1,4,8,13,24,1000} };


bool can_nocca(RULES_and_MAKE_MOVE& rm, int pos) {

	int koma_type1 = rm.get_koma_type_from_board(pos);  // 移動先にある駒が3段置かれている所には置けない。下の方でelseでまとめてfalseにしている

	switch (koma_type1)
	{
	case B:
	case W:
	case BB:
	case WW:
	case WB:
	case BW:
		return true;
	default:
		return false;
	}

}


int koma_up(int To_koma_type, int player_name) {   //移動先にある駒に乗っける

	if (player_name == _1P)
	{
		switch (To_koma_type)
		{
		case B:
			return BB;
		case W:
			return WB;
		case BB:
			return BBB;
		case WW:
			return WWB;
		case WB:
			return WBB;
		case BW:
			return BWB;
		default:
			return B;
		}
	}
	else if (player_name == _2P)
	{
		switch (To_koma_type)
		{
		case B:
			return BW;
		case W:
			return WW;
		case BB:
			return BBW;
		case WW:
			return WWW;
		case WB:
			return WBW;
		case BW:
			return BWW;
		default:
			return W;
		}
	}

	return EMPTY;

}

int koma_down(int koma_type) {	//移動元の駒を1段減らす


	switch (koma_type)
	{
	case BB:
	case BW:
		return B;
	case WW:
	case WB:
		return W;
	case BBB:
	case BBW:
		return BB;
	case WWW:
	case WWB:
		return WW;
	case BWB:
	case BWW:
		return BW;
	case WBW:
	case WBB:
		return WB;
	default:
		return EMPTY;
	}

}

/*
int check_turn(int mode) {	//ターン数を 0チェック 1増加 2リセット

	static int TE_count = 0;
	if (mode == 0) {
		//なにも加算せずに返す（ターン数確認用。勝敗判定に使う）
	}
	else if (mode == 1) {
		TE_count++; //ターン数増加
	}
	else {
		TE_count = 0; //ターン数リセット
	}
	return TE_count;
}
*/

//==========================================処理==========================================
void RULES_and_MAKE_MOVE::state_board_nocca(int sb_debug)
{
	if (sb_debug == SD_SETBD) { //何もしない
		return;
	}

	for (int i = 1; i <= width; i++) {	//初期盤面の形成（初期黒駒配置）
		add_koma_data(xy_to_pos(i, height-1), B, _1P);
	}
	for (int i = 1; i <= width; i++) {	//初期盤面の形成（初期白駒配置）
		add_koma_data(xy_to_pos(i, 2), W, _2P);
	}
	//check_turn(2); //ターン数をリセット
}



bool RULES_and_MAKE_MOVE::legal_nocca(TE mov, bool uw_flag)
{
	if (mov.is_pass()) { // パス不可
#if PRINT_ILlegal
		illegal_id = 0;
#endif
		return false;
	}

	/* 自コマしか動かせない・指定のコマがない は put_te() でチェックするのでここでは不要
	//1Pは■、2Pは□しか駒を動かしてはいけない
	if ((mov.get_player_name() == _1P && mov.get_koma_type() >= W) || (mov.get_player_name() == _2P && mov.get_koma_type() < W)) {
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}
	*/

	//盤外に駒を置いてはいけない
	if (get_koma_type_from_board(mov.get_to_pos()) == BOUND) {
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}

	//移動可能範囲を超えていないか（縦横斜め１マス）
	int sabun_x = abs(mov.get_from_pos_x() - mov.get_to_pos_x());	//絶対値を計算
	int sabun_y = abs(mov.get_from_pos_y() - mov.get_to_pos_y());

	if (sabun_x >= 2 || sabun_y >= 2 || (sabun_x == 0 && sabun_y == 0))
	{
#if PRINT_ILlegal
		illegal_id = 3;
#endif
		return false;
	}


	//自陣のゴールに入ってはいけない
	if ((mov.get_player_name() == _1P && mov.get_to_pos_y() == height) || (mov.get_player_name() == _2P && mov.get_to_pos_y() == 1))
	{
#if PRINT_ILlegal
		illegal_id = 4;
#endif
		return false;
	}

	//4段目に置いてはいけない（配置先の駒をチェック）
	if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY) {

		if (!can_nocca(*this, mov.get_to_pos()))	//指定した先の駒が3段積まれていたらfalseを返す
		{
#if PRINT_ILlegal
			illegal_id = 5;
#endif
			return false;
		}
	}

	//千日手防止未実装

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_nocca(TE mov)		//問題なければtrueを返す
{
	int To_koma_type = get_koma_type_from_board(mov.get_to_pos());	//移動先の駒
	nocca_from_koma = koma_down(mov.get_koma_type());	//移動元の駒を1段減らした駒を保存しておく
	nocca_to_koma = koma_up(To_koma_type, mov.get_player_name());	//移動先の駒にプレイヤーの色の駒を1段増やした駒
	del_koma_data(mov.get_to_pos()); //移動先の駒情報削除

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_after_process_nocca(TE mov)		//問題なければtrueを返す
{
	del_koma_data(mov.get_to_pos()); //駒情報削除
	if (nocca_from_koma != EMPTY) {	//保存していた駒が空でないならば
		int player = (nocca_from_koma < W) ? _1P : _2P;
		add_koma_data(mov.get_from_pos(), nocca_from_koma, player);	//保存した移動元から1段減らした駒を設置
	}
	int player = (mov.get_player_name() == _1P) ? _1P : _2P;
	add_koma_data(mov.get_to_pos(), nocca_to_koma, player);	//保存した移動先の駒を設置

	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_nocca()
{
	ed.init(get_player_num());

	ed.set_info(_1P, get_koma_data_size(_1P)); // get_koma_data_size() とは値が違う
	ed.set_info(_2P, get_koma_data_size(_2P)); // get_koma_data_size() とは値が違う

	//敵陣に駒があれば勝利
	for (int x = 1; x <= width; x++)
	{
		if (get_koma_type_from_board(xy_to_pos(x, 1)) == B) {
			end_id.push_back(0);
			ed.set_win_player(_1P);
		}
		else if (get_koma_type_from_board(xy_to_pos(x, height)) == W) {
			end_id.push_back(0);
			ed.set_win_player(_2P);
		}
	}

	//動ける駒がなくなったら負け
	if (ed.get_info(_1P) == 0) {
		end_id.push_back(1);
		ed.set_win_player(_2P);
	}
	else if (ed.get_info(_2P) == 0) {
		end_id.push_back(1);
		ed.set_win_player(_1P);
	}
}




/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_nocca(int level)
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
	else if (level == 1) {
		//もし何かの間違いで盤面サイズが変わったら別で評価値を設定しなおす必要あり
		for (int x = 1; x <= width; x++)
		{
			for (int y = 2; y <= height - 1; y++)
			{
				int tmp_koma = get_koma_type_from_board(xy_to_pos(x, y));

				switch (tmp_koma)
				{
				case W:
				case BW:
				case BBW:
				case WB:
				case BWB:
				case WBB:
					value += value_masu_size[x - 1][y - 1];
					break;
				case WW:
				case BWW:
				case WBW:
				case WWB:
					value += value_masu_size[x - 1][y - 1] * 2;
					break;
				case WWW:
					value += value_masu_size[x - 1][y - 1] * 3;
					break;
				}

			}

			int koma_type = get_koma_type_from_board(xy_to_pos(x, 2));
			switch (koma_type)
			{
			case B:
			case BB:
			case BBB:
			case WB:
			case WWB:
			case BWB:
			case WBB:
			case BW:
			case BBW:
			case WBW:
			case BWW:
				value -= 1000;
			}
		}
	}
	else
	{
		//テンプレート//
		//駒が多いほうが評価値を高く
		value += (ed.get_info(_2P) - ed.get_info(_1P)) * 10;
		//value += (5 - result.information_1P)*2;

		//もし何かの間違いで盤面サイズが変わったら別で評価値を設定しなおす必要あり
		int w_count = 0;
		int b_count = 0;
		int b_count2 = 0;
		int w_count2 = 0;

		for (int x = 1; x <= width; x++)
		{
			for (int y = 2; y <= height - 1; y++)
			{
				int tmp_koma = get_koma_type_from_board(xy_to_pos(x, y));

				if ((tmp_koma >= W || tmp_koma == BWB) && y == height - 3) {
					w_count++;

					if (tmp_koma == WW || tmp_koma == BWW)
						w_count++;

					if (w_count == 2)
						value += 100;
				}
				else if (((tmp_koma >= B && tmp_koma < W) || tmp_koma == WBW) && y == 4) {
					b_count++;

					if (tmp_koma == BB || tmp_koma == WBB)
						b_count++;

					if (b_count == 2)
						value -= 100;
				}

				if (tmp_koma == BWB && y == height - 1) {
					value += 50;
				}
				else if (tmp_koma == WBW && y == 2) {
					value -= 50;
				}

				if (tmp_koma >= W && y >= height - 2) {
					w_count2++;

					if ((tmp_koma == WBW || tmp_koma == BWW || tmp_koma == WW) && (2 <= x && x <= width - 1))
						w_count2++;

					if (w_count2 == 2)
						value += 200;
				}
				else if ((tmp_koma >= B && tmp_koma < W) && y <= 3) {
					b_count2++;

					if ((tmp_koma == BWB || tmp_koma == WBB || tmp_koma == BB) && (2 <= x && x <= width - 1))
						b_count2++;

					if (b_count2 == 2)
						value -= 200;
				}

				switch (tmp_koma)
				{
					//白
				case W:
					value += value_masu_size[x - 1][y - 1];
					break;
				case WW:
					value += value_masu_size[x - 1][y - 1] * 2;
					break;
				case WWW:
					value += value_masu_size[x - 1][y - 1] * 3;
					break;
					//黒
				case B:
					value -= value_masu_size[x - 1][height - y];
					break;
				case BB:
					value -= value_masu_size[x - 1][height - y] * 2;
					break;
				case BBB:
					value -= value_masu_size[x - 1][height - y] * 3;
					break;
					//白黒
				case BW:
				case WB:
					value += value_masu_size[x - 1][y - 1] - value_masu_size[x - 1][height - y];
					break;
				case BBW:
				case BWB:
				case WBB:
					value += value_masu_size[x - 1][y - 1] - (value_masu_size[x - 1][height - y] * 2);
					break;
				case WWB:
				case WBW:
				case BWW:
					value += (value_masu_size[x - 1][y - 1] * 2) - value_masu_size[x - 1][height - y];
					break;
				}
			}
		}
	}

	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
