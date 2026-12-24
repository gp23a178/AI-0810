#include"KOMA_DATA.h"

int g_ewidth = 8;
int g_ewidth_bit = 3;
int g_ewidth_mask = 0x7;
int adj_pos[8];

void KOMA_DATA::set_board(int xy_pos,int koma_type)
{
	board[xy_pos] = koma_type;
}

int KOMA_DATA::get_board(int xy_pos)
{
	return board[xy_pos];
}

void KOMA_DATA::set_pnboard(int xy_pos, int player_name)
{
	player_name_board[xy_pos] = player_name;
}

int KOMA_DATA::get_pnboard(int xy_pos)
{
	return player_name_board[xy_pos];
}

bool KOMA_DATA::add_koma_data(int pos, int koma_type, int player_name)
{
	KOMA data;
	data.pos = pos;
	data.koma_type = koma_type;

	koma_data[NEWEST_IDX][player_name].push_back(data);

	if ( !is_tm(pos) )
		set_board_and_pnboard(pos, koma_type, player_name);
	return true;
}

bool KOMA_DATA::add_koma_data(int koma_type, int player_name)
{
	KOMA data;
	data.pos = KOMA_TEMOCHI;
	data.koma_type = koma_type;

	koma_data[NEWEST_IDX][player_name].push_back(data);

	return true;
}

bool KOMA_DATA::add_begin_koma_data(int koma_type, int player_name)
{
	KOMA data;
	data.pos = KOMA_TEMOCHI;
	data.koma_type = koma_type;

	koma_data[NEWEST_IDX][player_name].insert(koma_data[NEWEST_IDX][player_name].begin(),data);

	return true;
}

void KOMA_DATA::insert_koma_data(int koma_type, int player_name, int idx) {
	KOMA data;
	data.koma_type = koma_type;
	data.pos = KOMA_TEMOCHI;
	koma_data[NEWEST_IDX][player_name].insert(koma_data[NEWEST_IDX][player_name].begin() + idx, data);
};

void KOMA_DATA::change_koma_data(int koma_type, int player_name, int idx)
{
	KOMA data;
	data.pos = KOMA_TEMOCHI;
	data.koma_type = koma_type;
	koma_data[NEWEST_IDX][player_name][idx] = data;
}

void KOMA_DATA::set_board_and_pnboard(int pos, int koma_type, int player_name)
{
	set_board(pos, koma_type);
	set_pnboard(pos, player_name);
}

bool KOMA_DATA::del_koma_data(int pos)
{
	bool error_flag = true;

	for (int i = 0; i < get_max_player_num(); i++)
	{
		for (int j = 0; j < get_koma_data_size(i); j++)
		{
			if (koma_data[NEWEST_IDX][i][j].pos == pos)
			{
				koma_data[NEWEST_IDX][i].erase(cbegin(koma_data[NEWEST_IDX][i]) + j);
				error_flag = false;
				break;
			}
		}
	}

	if (error_flag)
	{
		return false;
	}
	if ( !is_tm(pos) )
		del_bd_and_pnboard(pos);
	return true;
}

bool KOMA_DATA::del_koma_data(int koma_type, int player_name)
{
	for (int i = get_koma_data_size(player_name) - 1; i >= 0; i--)
	{
		if (koma_data[NEWEST_IDX][player_name][i].koma_type == koma_type) {
			koma_data[NEWEST_IDX][player_name].erase(cbegin(koma_data[NEWEST_IDX][player_name]) + i);
			return true;			
		}
	}

	return false;
}

void KOMA_DATA::del_bd_and_pnboard(int pos)
{
	set_board(pos, EMPTY);
	set_pnboard(pos, EMPTY);
}

bool KOMA_DATA::move_koma_data(int from_pos, int to_pos, int koma_type, int player_name)
{
	bool error_flag = true;

	for (int j = 0; j < get_koma_data_size(player_name); j++)
	{
		if (koma_data[NEWEST_IDX][player_name][j].pos == from_pos && (koma_data[NEWEST_IDX][player_name][j].koma_type == koma_type))
		{
			koma_data[NEWEST_IDX][player_name][j].pos = to_pos;
			error_flag = false;
			break;
		}
	}

	if (error_flag)
	{
		return false;
	}
	if ( !is_tm(to_pos) ) {
		set_board_and_pnboard(to_pos, koma_type, player_name);
	}
	if (!is_tm(from_pos)) {
		del_bd_and_pnboard(from_pos);
	}
	return true;
}

void KOMA_DATA::Clear_koma_data(int max_player_num)
{
	//koma_dataのサイズを設定
	koma_data.clear();
	koma_data_extension.clear();
	koma_data_extension.resize(1);
	koma_data.resize(1);
	koma_data[0].resize(max_player_num); //実際のプレイヤ数とは限らない		
}

void KOMA_DATA::Clear_player(int player_num) //特定のプレイヤのコマをリセット(setboard用)
{
	koma_data[NEWEST_IDX][player_num].clear();
}


//---------------------------------------プライベート関数----------------------------------------------


void KOMA_DATA::set_board()
{
	Clear_practical_board();
	for (int i = 0; i < get_max_player_num(); i++)
	{
		for (int j = 0; j < (int)koma_data[NEWEST_IDX][i].size(); j++)
		{
			if ( !is_tm(koma_data[NEWEST_IDX][i][j].pos) )
			{
				set_board(koma_data[NEWEST_IDX][i][j].pos, koma_data[NEWEST_IDX][i][j].koma_type);
				set_pnboard(koma_data[NEWEST_IDX][i][j].pos, i);

			}
		}
	}
}

int KOMA_DATA::get_koma_type_from_board(int pos)
{
	return get_board(pos);
}

int KOMA_DATA::get_koma_type_from_board(int x, int y)
{
	if (In_board( x, y))
	{
		return get_board(xy_to_pos(x, y));
	}
	//fprintf(stderr, "Error:kds\n");
	//exit(0);
	return KD_ERROR;
}

int KOMA_DATA::count_koma_type(int koma_type, int player_name) // status 情報は抜きでカウント
{
	int count=0;

	/*
	if (player_name >= koma_data[NEWEST_IDX].size()) {
		fprintf(stderr, "OverFlow Error:(%d %d)\n", player_name, koma_data[NEWEST_IDX].size());
		exit(1);
	}
	*/

	for (int i = 0; i < get_koma_data_size(player_name); i++)
	{
		//fprintf(stderr, "koma_data[NEWEST_IDX][player_name][i].koma_type = %d\n", koma_data[NEWEST_IDX][player_name][i].koma_type);
		if ( (koma_data[NEWEST_IDX][player_name][i].koma_type&0x3f) == koma_type) {
			count++;
		}
	}
	return  count;
}

int KOMA_DATA::get_player_name_from_pnboard(int pos)
{
	return get_pnboard(pos);
}

int KOMA_DATA::get_player_name_from_pnboard(int x, int y)
{
	if (In_board(x, y))
	{
		return get_pnboard(xy_to_pos(x, y));
	}
	//fprintf(stderr, "Error:pns\n");
	//exit(0);
	return KD_ERROR;
}

void KOMA_DATA::Clear_board()
{
	board.clear();
	board.resize(board_max_size());
	player_name_board.clear();
	player_name_board.resize(board_max_size());
	for (int i = 0; i < board_max_size(); i++) {
		set_board(i, BOUND);
		set_pnboard(i, BOUND);
	}

	Clear_practical_board();

}

void KOMA_DATA::Clear_practical_board()
{

	int x, y;

	if (game_select == GM_CHINESE_CHECKERS) {//チャイニーズチェッカー専用盤面
		int cc_xdia;//x直線最大
		int cc_xsub;//x盤面の切れ端
		int cc_ydia;//x直線最大
		int cc_ysub;//x盤面の切れ端

		cc_xdia = width - int(width / 4);
		cc_xsub = width - cc_xdia;
		cc_ydia = height - int(width / 4);
		cc_ysub = height - cc_ydia;

		for (x = cc_xsub + 1; x <= (width - cc_xsub); x++) {//中央正方形
			for (y = (cc_ysub + 1); y <= (height - cc_ysub); y++) {
				set_board(xy_to_pos(x, y), EMPTY);
				set_pnboard(xy_to_pos(x, y), EMPTY);
			}
		}
		for (y = 1; y <= cc_ysub;y++) {//上の△
			for (x = (cc_xsub * 3 + 1); x > (cc_xsub * 3 + 1 - y); x--) {
				set_board(xy_to_pos(x, y), EMPTY);
				set_pnboard(xy_to_pos(x, y), EMPTY);
			}
		}
		for (x = width; x > (cc_xsub * 3 + 1); x--) {//右の△
			for (y = (cc_ysub + 1); y < (cc_ysub + 2 + (width - x)); y++) {
				set_board(xy_to_pos(x, y), EMPTY);
				set_pnboard(xy_to_pos(x, y), EMPTY);
			}
		}
		for (x = 1; x <= cc_xsub; x++) {//左の△
			for (y = (cc_ysub*3 + 1); y > (cc_ysub*3 + 1 -x); y--) {
				set_board(xy_to_pos(x, y), EMPTY);
				set_pnboard(xy_to_pos(x, y), EMPTY);
			}
		}
		for (y = height; y > (cc_ysub * 3 + 1); y--) {//下の△
			for (x = (cc_xsub + 1); x < (cc_xsub + 2 + (height - y)); x++) {
				set_board(xy_to_pos(x, y), EMPTY);
				set_pnboard(xy_to_pos(x, y), EMPTY);
			}
		}

		return;
	}//ここまでチャイニーズチェッカー専用盤面

	for (x = 1; x <= width; x++) {
		for (y = 1; y <= height; y++) {
			set_board(xy_to_pos(x, y), EMPTY);
			set_pnboard(xy_to_pos(x, y), EMPTY);
		}
	}
}


int KOMA_DATA::get_koma_data(int player_name, int idx)
{
	return koma_data[NEWEST_IDX][player_name][idx].koma_type;
}

void KOMA_DATA::set_koma_data(int player_name, int idx, int koma_type)
{
	koma_data[NEWEST_IDX][player_name][idx].koma_type = koma_type;
}

int KOMA_DATA::get_koma_data_size(int player_name) 
{
	return (int)koma_data[NEWEST_IDX][player_name].size();
}

int KOMA_DATA::get_x(int koma_size, int player_name)
{
	return pos_to_x(koma_data[NEWEST_IDX][player_name][koma_size].pos);
}

int KOMA_DATA::get_y(int koma_size, int player_name)
{
	return pos_to_y(koma_data[NEWEST_IDX][player_name][koma_size].pos);
}

int KOMA_DATA::get_koma_type(int player_name, int koma_size)
{
	return koma_data[NEWEST_IDX][player_name][koma_size].koma_type;
}

int KOMA_DATA::get_pos(int koma_size, int player_name)
{
	return koma_data[NEWEST_IDX][player_name][koma_size].pos;
}

bool KOMA_DATA::change_koma_data_ext(int idx, int value) {
	if ((int)get_koma_data_ext_size() < idx) {
		fprintf(stderr, "Error: idx(%d) over in change_data_ext(size=%d)\n", idx, (int)get_koma_data_ext_size());
		return false;
	}
	koma_data_extension[NEWEST_IDX_EX][idx] = value;
	return true;
}

void KOMA_DATA::clear_not_allowed_player(int player_name, vector<KOMA>& removed_koma)
{
	for (int p = 0; p < (int)koma_data[NEWEST_IDX].size(); p++) {
		if (player_access_privileges[p] == _AP_TOTAL)
			break;
		if (player_access_privileges[p] == _ANA || (player_access_privileges[p] == _TSV && p != player_name)) {
			for (int idx = 0; idx < (int)koma_data[NEWEST_IDX][p].size(); idx++) {
				KOMA km = koma_data[NEWEST_IDX][p][idx];
				removed_koma.push_back(km);
				koma_data[NEWEST_IDX][p][idx] = CLEARED_KM; // 元のsize() がわかるように pop はしない
			}
		}

	}
}

bool KOMA_DATA::set_unknown_koma_data(const vector<KOMA> &restored_koma)
{
	int left_num = (int)restored_koma.size();

	for (int p = 0; p < (int)koma_data[NEWEST_IDX].size(); p++) {
		for (int idx = 0; idx < (int)koma_data[NEWEST_IDX][p].size(); idx++) {
			if (koma_data[NEWEST_IDX][p][idx].pos == CLEARED_KM.pos && koma_data[NEWEST_IDX][p][idx].koma_type == CLEARED_KM.koma_type) {
				if (left_num <= 0)
					return false;
				koma_data[NEWEST_IDX][p][idx] = restored_koma[--left_num];
			}
		}
	}
	return true;
}

#if IIG_MODE
bool KOMA_DATA::set_predicted_koma_data(int player_name, Element *elements, vector<KOMA>& restored_koma)
{
	int left_num = (int)restored_koma.size();

	int eidx = 0;

	for (int idx = 0; idx < (int)koma_data[NEWEST_IDX][player_name].size(); idx++) {
		int cand_km_type;

		bool detected_flag = false;
		while (!detected_flag) { //候補 koma_type が見つかるまでループ
			cand_km_type = elements[eidx++].index;
			for (int ridx = 0; ridx < restored_koma.size(); ) {
				if (restored_koma[ridx].koma_type == cand_km_type) {
					koma_data[NEWEST_IDX][player_name][idx++] = restored_koma[ridx];
					restored_koma.erase(restored_koma.begin() + ridx);
					detected_flag = true; // while 文を抜ける
					break;
				}
				else {
					ridx++; // 見つかった場合は restored_komaから現在の要素が削除されるのでインクリメントする必要がない
				}
			}
			if (detected_flag == false && eidx >= 54)
				return false;
		}
	}
	return true;
}
#endif

/*
int KOMA_DATA::xy_to_pos(int x, int y)
{
	//return ((x)*MAX_BOARD_SIZE + (y));
	//return ((x) * (height + 2) + (y));//実際の盤面の場合
	return ((y) * (g_width + 2) + (x));
}

int KOMA_DATA::pos_to_x(int xy_pos)
{
	//return ((xy_pos) / MAX_BOARD_SIZE);
	//return (xy_pos / (height + 2));//実際の盤面の場合
	return (xy_pos % (g_width + 2));
}

int KOMA_DATA::pos_to_y(int xy_pos)
{
	//return ((xy_pos) % MAX_BOARD_SIZE);
	//return (xy_pos % (height + 2));//実際の盤面の場合
	return (xy_pos / (g_width + 2));
}
*/

bool KOMA_DATA::In_board(int x, int y)
{
	if ((0 <= (x) && (x) < (width + 2)) && (0 <= (y) && (y) < (height + 2)))
	{
		return true;
	}
	return false;
}
int KOMA_DATA::board_max_size()
{
	//return (width + 2) * (height + 2);
	return xy_to_pos(width + 2, height + 2);
}