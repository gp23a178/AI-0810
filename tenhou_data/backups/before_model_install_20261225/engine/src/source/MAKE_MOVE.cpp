#include "RULES_and_MAKE_MOVE.h"


//AI探索の合法手生成とルールチェックの合法手存在は明確に分ける必要があるが現在は共用しているためバグのリスクがある。

//「check_legal_existはmode引数を0」にして関数を呼び出している
//mode0は合法手が存在するか確かめるもので、一つでも存在すればOKを出す処理なので合法手が見つかった瞬間に関数を抜ける
vector <TE> RULES_and_MAKE_MOVE::FindLegalMov_tm_put_te_all(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	//手持ちからの着手に関する着手可能手(持ち駒の制限なし)
	int koma_type = 1; // IGO / GOMOKU / OTHELLO / CONNECT4
	for (int x = 1; x <= width; x++) {
		for (int y = 1; y <= height; y++) {
			for (int i = 0; i < play_comand_additional_information_quantity; i++) {
				cond_mov->TM_set(player_name, koma_type, x, y, play_comand_additional_information[i]);
				if (legal(*cond_mov, uw_enable)) {
					legal_te.push_back(*cond_mov);

					if (mode == 0) {
						return legal_te;
					}
				}
			}
		}
	}
	return legal_te;
}

vector <TE> RULES_and_MAKE_MOVE::FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	//駒の移動に関する着手可能手
	int koma_size_max = get_koma_data_size(player_name);
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		if ( !is_tm(get_pos(koma_size,player_name)) ) {
			for (int i = 0; i < play_comand_additional_information_quantity; i++) {
				for (int x = 1; x <= width; x++) {
					for (int y = 1; y <= height; y++) {
						cond_mov->set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
						//cond_mov->set(get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, get_koma_type(player_name, koma_size), player_name, play_comand_additional_information[i]);
						if (legal(*cond_mov, uw_enable)) {
							legal_te.push_back(*cond_mov);
							if (mode == 0) {
								return legal_te;
							}
						}
					}
				}
#ifdef MOVE_TO_TM_TE_PERMISSION	//defineからフラグ変数に変えたい＆ここも関数化したい
				move_set_TE(cond_mov, koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), KOMA_TEMOCHI_X, KOMA_TEMOCHI_Y, koma_type, player_name, play_comand_additional_information[i]);
				if (legal(*cond_mov, true)) {
					legal_te.push_back(*cond_mov);

					if (mode == 0) {
						return legal_te;
					}
				}
#endif
			}
		}
	}
	return legal_te;
}

vector <TE> RULES_and_MAKE_MOVE::FindLegalMov_tm_put_te_and_move_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	//駒の移動と持ち駒の制限ありの手持ちからの着手に関する着手可能手
	int koma_size_max = get_koma_data_size(player_name);
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		for (int i = 0; i < play_comand_additional_information_quantity; i++) {
			for (int x = 1; x <= width; x++) {
				for (int y = 1; y <= height; y++) {
					//cond_mov->set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
					cond_mov->setp(player_name, get_koma_type(player_name, koma_size), get_pos(koma_size, player_name), xy_to_pos(x, y), play_comand_additional_information[i]);
					if (legal(*cond_mov, uw_enable)) {
						legal_te.push_back(*cond_mov);

						if (mode == 0) {
							return legal_te;
						}
					}
				}
			}
		}
#ifdef MOVE_TO_TM_TE_PERMISSION
			if (koma_pos(koma_type, idx) != KOMA_TEMOCHI) {
				move_set_TE(cond_mov, koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), KOMA_TEMOCHI_X, KOMA_TEMOCHI_Y, koma_type, player_name, play_comand_additional_information[i]);
				if (legal(*cond_mov, true)) {
					legal_te.push_back(*cond_mov);

					if (mode == 0) {
						return legal_te;
					}
				}
			}
#endif
	}
	return legal_te;
}

vector <TE>  RULES_and_MAKE_MOVE::FindLegalMov_tm_put_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	//手持ちからの着手に関する着手可能手(持ち駒の制限あり)
	int koma_size_max = get_koma_data_size(player_name);
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		if ( is_tm(get_pos(koma_size, player_name)) ) {
			for (int x = 1; x <= width; x++) {
				for (int y = 1; y <= height; y++) {
					for (int i = 0; i < play_comand_additional_information_quantity; i++) {
						cond_mov->TM_set(player_name, get_koma_type(player_name, koma_size), x, y, play_comand_additional_information[i]);
						if (legal(*cond_mov, uw_enable)) {
							legal_te.push_back(*cond_mov);

							if (mode == 0) {
								return legal_te;
							}
						}
					}
				}
			}
		}
	}
	return legal_te;
}

vector <TE>  RULES_and_MAKE_MOVE::FindLegalMov_move_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	//駒の移動に関する着手可能手
	int koma_size_max = get_koma_data_size(player_name);
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		if ( !is_tm(get_pos(koma_size, player_name)) ) {
			for (int i = 0; i < play_comand_additional_information_quantity; i++) {
				for (int x = 1; x <= width; x++) {
					for (int y = 1; y <= height; y++) {
						cond_mov->set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
						//cond_mov->set(get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, get_koma_type(player_name, koma_size), player_name, play_comand_additional_information[i]);
						if (legal(*cond_mov, uw_enable)) {
							legal_te.push_back(*cond_mov);
							//fprintf(stderr, "(%d %d(%d %d)) (%d %d)->(%d %d)\n", get_koma_type(player_name, koma_size), get_pos(koma_size, player_name), get_x(koma_size, player_name), get_y(koma_size, player_name),
							//	get_board(get_pos(koma_size, player_name)), get_pnboard(get_pos(koma_size, player_name)), get_board(xy_to_pos(x,y)), get_pnboard(xy_to_pos(x, y)));
							if (mode == 0) {
								return legal_te;
							}
						}
						/* //非合法手のデバッグ用
						else {
							if(illegal_id != 9)
								fprintf(stderr, "%d(%d %d)->(%d %d)=%d\n", koma_player_name(koma_type, idx), koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), x, y, illegal_id);
						}
						*/
					}
				}
#ifdef MOVE_TO_TM_TE_PERMISSION
						move_set_TE(cond_mov, koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), KOMA_TEMOCHI_X, KOMA_TEMOCHI_Y, koma_type, player_name, play_comand_additional_information[i]);
						if (legal(*cond_mov, true)) {
							legal_te.push_back(*cond_mov);

							if (mode == 0) {
								return legal_te;
							}
						}
#endif
			}
		}
	}
	return legal_te;
}

vector <TE>  RULES_and_MAKE_MOVE::FindLegalMov_koma_type(TE* cond_mov, int player_name, vector<TE> &legal_te, int mode, bool uw_enable) {

	//vector <TE> legal_te;
	int koma_size_max = get_koma_data_size(player_name);
	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		for (int i = 0; i < play_comand_additional_information_quantity; i++) {
			cond_mov->set(player_name, get_koma_type(player_name, koma_size), 0, 0, 0, 0, play_comand_additional_information[i]);
			if (legal(*cond_mov, uw_enable)) {
				legal_te.push_back(*cond_mov);

				if (mode == 0) {
					return legal_te;
				}
			}
		}
	}
	return legal_te;
}


bool RULES_and_MAKE_MOVE::check_put_TE(TE mov, bool uw_flag)
{
	if (!legal(mov, uw_flag))
		return false;

	if (put_TE(mov,true))
	{
		return true;
	}
	else
	{
		pop_koma_data();
		return false;
	}
}

bool RULES_and_MAKE_MOVE::put_TE(TE mov, bool push_back_flag)
{

#if DEBUG_Past_TE
	push_koma_data();
	past_TE.push_back(mov);
#else
	if (push_back_flag) {
		push_koma_data();
	}
#endif

	ed.init(get_player_num());
	Timeevaf.start(before_process);
	put_TE_before_process(mov);	//着手前に必要な処理を呼び出す関数
	Timeevaf.end(before_process);

	if (mov.is_pass()) // Pass のときは after_process は実行されない点に留意
	{
		//pass_count[mov.get_player_name()]++; //現状はdebug_ai でのみ使用
		return true;
	}

	int player_name = mov.get_player_name();

	if (board_usage_flag) { // 現状 board_usege_flag が false のゲームは各 put_TE_afte_X で
							// koma_data変更を行っている 将来的には何とかしたい
		if (tm_put_te_all_permission_flag) {
			if (add_koma_data(mov.get_to_pos(), mov.get_koma_type(), player_name) == false) {
				fprintf(stderr, "put_te Error\n");
				return false;
			}
		}
		else {
			if (move_koma_data(mov.get_from_pos(), mov.get_to_pos(), mov.get_koma_type(), player_name) == false) {
				//fprintf(stderr, "illegal put_te IL(%d) (f%d(%d %d) t%d(%d %d))\n", illegal_id, mov.get_from_pos(), get_pnboard(mov.get_from_pos()), get_board(mov.get_from_pos()), mov.get_to_pos(), get_pnboard(mov.get_to_pos()), get_board(mov.get_to_pos()));
				fprintf(stderr, "illegal put_te IL(%d) (f%d t%d)\n", illegal_id, mov.get_from_pos(), mov.get_to_pos());
				exit(1);
				return false;
			}
		}
	}
	//#endif
	put_TE_after_process(mov);	//着手後に必要な処理を呼び出す関数
	return true;
}





//---------------------------------------合法手の列挙------------------------------------------------------
bool RULES_and_MAKE_MOVE::check_legal_exist(int player_name, bool pass_flag) { // psss を含む合法手が存在すれば true

	TE cond_mov;
	vector<TE> legal_te;

#ifdef PASS_PERMISSION
	if (pass_flag) {
		cond_mov.set_PASS(player_name);
		if (legal(cond_mov,false)) { // 正式な合法手チェックを行う（不文律ルールは使わない）
			return true;
		}
	}
#endif

	if (!board_usage_flag) { // koma_typeのゲームのみ
		if (FindLegalMov_koma_type(&cond_mov, player_name, legal_te, 0).size() != 0) {
			return true;
		}
		return false;
	}


	//この辺を統合したい

//#ifdef TM_PUT_TE_ALL_PERMISSION

	//手持ちからの着手に関する着手可能確認(持ち駒の制限なし)
	Timeevaf.start(put_check_legal_exist);

	if (tm_put_te_all_permission_flag) {
		
		if (FindLegalMov_tm_put_te_all(&cond_mov, player_name, legal_te, 0).size() != 0) {
			Timeevaf.end(put_check_legal_exist);
			return true;
		}
	}
	//#endif

	//#if defined(TM_PUT_TE_PERT_OF_PERMISSION) && defined(MOVE_TE_PERMISSION) && defined(TM_PUT_TE_ALL_PERMISSION)
	if (tm_put_te_pert_of_permission_flag && move_te_permission_flag && tm_put_te_all_permission_flag) {
		//駒の移動に関する着手可能確認
		if (FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all(&cond_mov, player_name, legal_te, 0).size() != 0) {
			Timeevaf.end(put_check_legal_exist);
			return true;
		}
	}
	//#elif defined(TM_PUT_TE_PERT_OF_PERMISSION) && defined(MOVE_TE_PERMISSION)
	else if (tm_put_te_pert_of_permission_flag && move_te_permission_flag) {
		//駒の移動と持ち駒の制限ありの手持ちからの着手に関する着手可能確認
		if (FindLegalMov_tm_put_te_and_move_te(&cond_mov, player_name, legal_te, 0).size() != 0) {
			Timeevaf.end(put_check_legal_exist);
			return true;
		}
	}
	//#elif defined(TM_PUT_TE_PERT_OF_PERMISSION)
	else if (tm_put_te_pert_of_permission_flag) {

		//手持ちからの着手に関する着手可能確認(持ち駒の制限あり)
		if (FindLegalMov_tm_put_te(&cond_mov, player_name, legal_te, 0).size() != 0) {
			Timeevaf.end(put_check_legal_exist);
			return true;
		}
	}
	//#elif defined(MOVE_TE_PERMISSION)
	else if (move_te_permission_flag) {
		//駒の移動に関する着手可能確認
		if (FindLegalMov_move_te(&cond_mov, player_name, legal_te, 0).size() != 0) {
			Timeevaf.end(put_check_legal_exist);
			return true;
		}
	}
	//#else
	//#endif
	Timeevaf.end(put_check_legal_exist);
	return false;
}

int RULES_and_MAKE_MOVE::get_legal_num(int player_name) {	//合法手の数をカウント

	size_t num = 0;
	TE cond_mov;
	vector<TE> legal_te;


#ifdef PASS_PERMISSION
	cond_mov.set_PASS(player_name);
	if (legal(cond_mov, true)) {
		num++;
	}
#endif

	if (!board_usage_flag) { // koma_typeのゲームのみ
		num += FindLegalMov_koma_type(&cond_mov, player_name,legal_te, 1).size();
		return (int)num;
	}

	if (tm_put_te_all_permission_flag) {
		//手持ちからの着手に関する着手可能数(持ち駒の制限なし)
		
		num += FindLegalMov_tm_put_te_all(&cond_mov, player_name, legal_te, 1).size();
	}

	if (tm_put_te_pert_of_permission_flag && move_te_permission_flag && tm_put_te_all_permission_flag) {
		//駒の移動に関する着手可能数
		num += FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all(&cond_mov, player_name, legal_te, 1).size();
	}

	else if (tm_put_te_pert_of_permission_flag && move_te_permission_flag) {
		//駒の移動と持ち駒の制限ありの手持ちからの着手に関する着手可能手を列挙
		num += FindLegalMov_tm_put_te_and_move_te(&cond_mov, player_name, legal_te, 1).size();
	}

	else if (tm_put_te_pert_of_permission_flag) {
		//手持ちからの着手に関する着手可能数(持ち駒の制限あり)
		num += FindLegalMov_tm_put_te(&cond_mov, player_name, legal_te, 1).size();
	}

	else if (move_te_permission_flag) {
		//駒の移動に関する着手可能数
		num += FindLegalMov_move_te(&cond_mov, player_name, legal_te, 1).size();
	}

	return (int)num;
}