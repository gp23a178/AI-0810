#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	STONE = 1,
	TOTAL
} KTS;

vector<int> koma_board_object_number_igo = { STONE };	//処理における駒の名前
string koma_display_object_igo[] = { "〇"};	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_igo[] = { "s" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_igo() {

	koma_board_object_number = koma_board_object_number_igo;	//この関数が呼び出されたときに駒やコマンドをこのゲーム用に初期化する
	koma_display_object = koma_display_object_igo;
	koma_command_name = koma_command_name_igo;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = false; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = true; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	use_ren_flag = true; //trueにすると連の情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

double komi_ = 0.0;


#define B_BEFORE_PN 0
#define B_BEFORE_POS 1
#define B_BEFORE2_PN 2
#define B_BEFORE2_POS 3
#define B_TAKE_PN   4
#define B_TAKE_POS   5


bool Check_Eye(KOMA_DATA &km, TE mov) //欠け眼じゃない眼 True(不文律の着手禁止対象)
{
	int	nb = 0; //上下左右の境界数
	int	dc = 0; //斜めの相手石数

	for (int i = 0; i < 4; i++) {
		if (km.get_player_name_from_pnboard(mov.get_to_pos() + adj_pos[i]) == BOUND)
		{
			nb++;
		}
		else if (km.get_player_name_from_pnboard(mov.get_to_pos() + adj_pos[i]) != mov.get_player_name()) {
			return false; //周辺が自石もしくは境界じゃない場合
		}

		if (km.get_player_name_from_pnboard(mov.get_to_pos() + adj_pos[i+ADJ_DIAGONAL_ST]) == OPPONENT_PLAYER(mov.get_player_name())) dc++;
	}

	if (nb > 0) { //境界で眼の候補
		if (dc > 0) //相手の石あり(カケ眼)
			return false;
	}
	else if (dc > 1) { //中央で斜めに相手の石2つ以上(カケ眼)
		return false;
	}
	return true;
}

int Take_Storn(KOMA_DATA& km, REN_DATA &rd, int tak_pos, int tak_pn)
{
	int num = 0;
	int i, k;
	REN* take_ren;

	km.change_koma_data_ext(B_TAKE_POS, EMPTY);
	km.change_koma_data_ext(B_TAKE_PN, EMPTY);
	for (k = 0; k < 4; k++)
	{
		if (km.get_player_name_from_pnboard( tak_pos + adj_pos[k]) == OPPONENT_PLAYER(tak_pn))
		{
			take_ren = rd.Get_Ren_from_pos( tak_pos + adj_pos[k]);
			//Add_Before_Take_Ren(take_ren);

			if (take_ren->Get_Ko_Size() == 1)
			{
				num += take_ren->Get_Ren_Size();
				for (i = 0; i < take_ren->Get_Ren_Size(); i++)
				{
					//Clear_Storn(
					km.del_koma_data( take_ren->Get_Ren_Point(i) );
					if (num == 1)
					{
						km.change_koma_data_ext(B_TAKE_POS, tak_pos + adj_pos[k]);
						km.change_koma_data_ext(B_TAKE_PN, OPPONENT_PLAYER(tak_pn));
					}
					else
					{
						km.change_koma_data_ext(B_TAKE_POS, EMPTY);
						km.change_koma_data_ext(B_TAKE_PN, EMPTY);
					}
				}
				rd.Clear_Ren(take_ren);
			}
		}
	}
	return num;
}






//==========================================処理==========================================

//初期盤面形成処理
void RULES_and_MAKE_MOVE::state_board_igo(int sb_debug)
{
	rd.init_ren(width, height);

	for (int idx = 0; idx <  6; idx++) {
		set_koma_data_ext(EMPTY);
	}

	change_koma_data_ext(B_TAKE_PN, EMPTY);
	change_koma_data_ext(B_TAKE_POS, EMPTY);
	change_koma_data_ext(B_BEFORE_PN, EMPTY);
	change_koma_data_ext(B_BEFORE_POS, EMPTY);
	change_koma_data_ext(B_BEFORE2_PN, EMPTY);
	change_koma_data_ext(B_BEFORE2_POS, EMPTY);

	//first_move_player_name = PN_TOTAL; //先手を設定するためのフラグ
	komi_ = 6.5;
	rd.All_Clear_Ren();

	if (sb_debug == SD_SETBD) {
		int nkp[4];
#ifdef USE_REN
		for (int x = 1; x <= width; x++) {
			for (int y = 1; y <= height; y++) {
				int pos = xy_to_pos(x, y);
				if (get_player_name_from_pnboard(pos) != EMPTY) {
					for (int i = 0; i < 4; i++)
					{
						nkp[i] = get_player_name_from_pnboard(pos + adj_pos[i]);
					}
					nkp[0] = EMPTY;
					nkp[2] = EMPTY;
					rd.Set_Ren(pos, get_player_name_from_pnboard(pos), nkp);
				}
			}
		}
		rd.Print_Ren();
#endif
	}
	else if (sb_debug == 1) {
		TE mov;
		mov.TM_set(_1P, STONE, 3, 3, ' ');
		put_TE(mov, false);
		mov.TM_set(_1P, STONE, 2, 4, ' ');
		put_TE(mov, false);
		mov.TM_set(_1P, STONE, 3, 5, ' ');
		put_TE(mov, false);
		mov.TM_set(_2P, STONE, 4, 3, ' ');
		put_TE(mov, false);
		mov.TM_set(_2P, STONE, 3, 4, ' ');
		put_TE(mov, false);
		mov.TM_set(_2P, STONE, 4, 5, ' ');
		put_TE(mov, false);
		mov.TM_set(_2P, STONE, 5, 4, ' ');
		put_TE(mov, false);
	}
}

//合法手判定処理
bool RULES_and_MAKE_MOVE::legal_igo(TE mov, bool uw_flag)
{
	if (mov.is_pass()) { // いつでもパス可能
		return true;
	}
	//既に置かれている場所には置けないようにする
	if (get_player_name_from_pnboard(mov.get_to_pos()) != EMPTY) {
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}

	//欠け眼じゃない眼(不文律の着手禁止対象)
	if (uw_flag) {
		if (Check_Eye(*this, mov)) {
#if PRINT_ILlegal
			illegal_id = 3;
#endif
			return false;
		}
	}


#ifdef USE_REN

	int mpos = mov.get_to_pos();
	int set_pn = mov.get_player_name();
	int next_pn = OPPONENT_PLAYER(set_pn);

	if (get_koma_data_ext(B_BEFORE_PN) != set_pn && get_koma_data_ext(B_TAKE_PN) == set_pn)
	{
		//fprintf(stderr, "check kou(%d %d) (%d %d)\n", GET_POINT_X(get_koma_data_ext(B_TAKE_POS)), GET_POINT_Y(get_koma_data_ext(B_TAKE_POS)), GET_POINT_X(mov.get_to_pos()), GET_POINT_Y(mov.get_to_pos()));

		if (get_player_name_from_pnboard(mpos) == EMPTY)
		{
			if ((get_koma_data_ext(B_TAKE_POS) != mpos) ||
				!(rd.Get_Ren_from_pos(get_koma_data_ext(B_BEFORE_POS))->Get_Ko_Size() <= 1 &&
					rd.Get_Ren_from_pos(get_koma_data_ext(B_BEFORE_POS))->pn == get_koma_data_ext(B_BEFORE_PN) &&
					rd.Get_Ren_from_pos(get_koma_data_ext(B_BEFORE_POS))->Get_Ren_Size() == 1))
			{
				//自殺手の判定
				for (int idx = ADJ_DIR_ST; idx <= ADJ_DIR_ED; idx++) {
					if (get_player_name_from_pnboard(mpos + adj_pos[idx]) == EMPTY)
						return true;
				}
				for (int idx = ADJ_DIR_ST; idx <= ADJ_DIR_ED; idx++) {
					if ((rd.Get_Ren_from_pos(mpos + adj_pos[idx])->Get_Ko_Size() > 1 && rd.Get_Ren_from_pos(mpos + adj_pos[idx])->pn == set_pn) ||
						(rd.Get_Ren_from_pos(mpos + adj_pos[idx])->Get_Ko_Size() == 1 && rd.Get_Ren_from_pos(mpos + adj_pos[idx])->pn == next_pn))
						return true;
				}
			}
		}
	}
	else
	{
		//fprintf(stderr, "Non check kou\n");
		if(get_player_name_from_pnboard(mpos) == EMPTY)
		{
			//自殺手の判定
			//計算時間増大の原因
			for (int idx = ADJ_DIR_ST; idx <= ADJ_DIR_ED; idx++) {
				if (get_player_name_from_pnboard(mpos + adj_pos[idx]) == EMPTY)
					return true;
			}
			for (int idx = ADJ_DIR_ST; idx <= ADJ_DIR_ED; idx++) {
				if ((rd.Get_Ren_from_pos(mpos + adj_pos[idx])->Get_Ko_Size() > 1 && rd.Get_Ren_from_pos(mpos + adj_pos[idx])->pn == set_pn) ||
					(rd.Get_Ren_from_pos(mpos + adj_pos[idx])->Get_Ko_Size() == 1 && rd.Get_Ren_from_pos(mpos + adj_pos[idx])->pn == next_pn))
					return true;
			}
		}
	}

#else
	if (before_col != set_col && b_take_col == set_col)
	{
		if (GO_BOARD::Set_Storn(set_x, set_y, set_col))
		{
			if ((b_take_x != set_x || b_take_y != set_y) ||
				Check_Take_Storn(before_x, before_y, before_col, NULL) != 1)
			{
				//自殺手の判定
				//計算時間増大の原因
				if (Check_Take_Storn(set_x, set_y, set_col, NULL) <= 0 ||
					(Check_Take_Storn(set_x + 1, set_y, OPPONENT_COLOR(set_col), NULL) > 0) ||
					(Check_Take_Storn(set_x - 1, set_y, OPPONENT_COLOR(set_col), NULL) > 0) ||
					(Check_Take_Storn(set_x, set_y + 1, OPPONENT_COLOR(set_col), NULL) > 0) ||
					(Check_Take_Storn(set_x, set_y - 1, OPPONENT_COLOR(set_col), NULL) > 0))
				{
					GO_BOARD::Clear_Storn(set_x, set_y);
					return true;
				}
			}
			GO_BOARD::Clear_Storn(set_x, set_y);

		}
	}
	else
	{
		if (GO_BOARD::Set_Storn(set_x, set_y, set_col))
		{
			//自殺手の判定
			if (Check_Take_Storn(set_x, set_y, set_col, NULL) <= 0 ||
				(Check_Take_Storn(set_x + 1, set_y, OPPONENT_COLOR(set_col), NULL) > 0) ||
				(Check_Take_Storn(set_x - 1, set_y, OPPONENT_COLOR(set_col), NULL) > 0) ||
				(Check_Take_Storn(set_x, set_y + 1, OPPONENT_COLOR(set_col), NULL) > 0) ||
				(Check_Take_Storn(set_x, set_y - 1, OPPONENT_COLOR(set_col), NULL) > 0))
			{
				GO_BOARD::Clear_Storn(set_x, set_y);
				return true;
			}

			GO_BOARD::Clear_Storn(set_x, set_y);

		}
	}
#endif
#if PRINT_ILlegal
	illegal_id = 4;
#endif
	return false;

}

//着手前の処理
bool RULES_and_MAKE_MOVE::put_TE_before_process_igo(TE mov)
{
	if (first_move_player_name == PN_TOTAL)
		first_move_player_name = mov.get_player_name(); // 先手を設定

	change_koma_data_ext(B_BEFORE2_POS, get_koma_data_ext(B_BEFORE_POS));
	change_koma_data_ext(B_BEFORE2_PN, get_koma_data_ext(B_BEFORE_PN));
	change_koma_data_ext(B_BEFORE_POS, mov.get_to_pos());
	change_koma_data_ext(B_BEFORE_PN, mov.get_player_name());
	return true;
}

//着手後の処理
bool RULES_and_MAKE_MOVE::put_TE_after_process_igo(TE mov)		//問題なければtrueを返す
{
	Take_Storn(*this, rd, mov.get_to_pos(), mov.get_player_name());
	int nkp[4];
	for (int i = 0; i < 4; i++)
	{
		nkp[i] = get_player_name_from_pnboard(mov.get_to_pos() + adj_pos[i]);
	}

	rd.Set_Ren(mov.get_to_pos(), mov.get_player_name(), nkp);
	//Print_Ren();

	return true;
}

//終局判定
void RULES_and_MAKE_MOVE::check_game_end_igo()
{
	ed.init(get_player_num());

	int b_count = 0;
	int w_count = 0;
	for (int y = 1; y <= height; y++) {
		for (int x = 1; x <= width; x++) {
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P) b_count++;
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P) w_count++;
			else {
				TE mov;
				mov.TM_set(_1P, STONE, x, y, ' ');
				if (Check_Eye(*this, mov)) b_count++;
				mov.TM_set(_2P, STONE, x, y, ' ');
				if (Check_Eye(*this, mov)) w_count++;
			}
		}
	}

	ed.set_info(_1P, b_count);
	ed.set_info(_2P, w_count);

	TE b1, b2;

	b1.set_to_pos(get_koma_data_ext(B_BEFORE_POS));
	b2.set_to_pos(get_koma_data_ext(B_BEFORE2_POS));

	//お互いがパスすれば終局
	if ( get_koma_data_ext(B_BEFORE_PN) != get_koma_data_ext(B_BEFORE2_PN) && b1.is_pass() && b2.is_pass())
	{
		double score_1P = (double)ed.get_info(_1P);
		double score_2P = (double)ed.get_info(_2P); 

		if (first_move_player_name == _1P)
			score_2P += komi_;
		else
			score_1P += komi_;

		if (score_1P > score_2P)
		{
			ed.set_win_player(_1P);
		}
		else // 等しくなることはない
		{
			ed.set_win_player(_2P);
		}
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

void RULES_and_MAKE_MOVE::Value_igo(int level)		//最強AI用の評価値を書く関数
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
