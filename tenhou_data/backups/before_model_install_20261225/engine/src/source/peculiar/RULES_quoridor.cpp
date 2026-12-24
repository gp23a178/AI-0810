#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	QMEN = 1,
	QWALL,
	TOTAL
} KTS;

vector<int> koma_board_object_number_quoridor = { QMEN, QWALL };	//処理における駒の名前
string koma_display_object_quoridor[] = { "〇"  ,  "｜" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_quoridor[] = { "m"   ,   "w" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_quoridor() {

	koma_board_object_number = koma_board_object_number_quoridor;
	koma_display_object = koma_display_object_quoridor;
	koma_command_name = koma_command_name_quoridor;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = true; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

#define X_POINT 0
#define Y_POINT 1


static int dir4[4][2] = { {0,-2},{0,2},{2,0},{-2,0} };	//上下右左




#define KOMA_TYPE_QUANTITY 2

bool qenable_mov(RULES_and_MAKE_MOVE& rmm, const TE& mov, int mode)
{	//mode 0：movの箇所に着手可能か，mode 1：着手可能箇所が存在するか
	for (int idx = 0; idx < 4; idx++) 
	{
		if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] / 2, mov.get_from_pos_y() + dir4[idx][1] / 2) == EMPTY)
		{	//進行方向に壁がない時
			if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1]) == EMPTY)
			{	//移動座標に駒がない時
				if (mode == 1)return true;	//モード1ならこの時点でtrueを返す

				if (mov.get_to_pos() == xy_to_pos(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1])) 
				{	//着手したい位置と移動可能座標が一致するとき
					return true;
				}
			}
			else if ((rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1]) == _1P) ||
				(rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1]) == _2P) ||
				(rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1]) == _3P) ||
				(rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0], mov.get_from_pos_y() + dir4[idx][1]) == _4P)) 
			{	//移動座標に他の駒がある時
				if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] * 3 / 2, mov.get_from_pos_y() + dir4[idx][1] * 3 / 2) == EMPTY)
				{	//ジャンプ時の進行方向に壁がない時
					if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] * 2, mov.get_from_pos_y() + dir4[idx][1] * 2) == EMPTY)
					{	//ジャンプ時の移動座標に駒がない時
						if (mode == 1)return true;	//モード1ならこの時点でtrueを返す

						if (mov.get_to_pos() == xy_to_pos(mov.get_from_pos_x() + dir4[idx][0] * 2, mov.get_from_pos_y() + dir4[idx][1] * 2))
						{	//着手したい位置と移動可能座標が一致するとき
							return true;
						}
					}
				}
				else 
				{	//ジャンプ時の進行方向が壁または盤外である時
					if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] + abs(dir4[idx][1] / 2), mov.get_from_pos_y() + dir4[idx][1] + abs(dir4[idx][0] / 2)) == EMPTY)
					{	//斜めその１方向ジャンプ時に進行方向に壁がないか
						if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] + abs(dir4[idx][1]), mov.get_from_pos_y() + dir4[idx][1] + abs(dir4[idx][0])) == EMPTY)
						{	//斜めその１方向にジャンプ時の移動座標に駒がない時
							if (mode == 1)return true;	//モード1ならこの時点でtrueを返す

							if (mov.get_to_pos() == xy_to_pos(mov.get_from_pos_x() + dir4[idx][0] + abs(dir4[idx][1]), mov.get_from_pos_y() + dir4[idx][1] + abs(dir4[idx][0])))
							{	//着手したい位置と移動可能座標が一致するとき
								return true;
							}
						}
					}
					if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] - abs(dir4[idx][1] / 2), mov.get_from_pos_y() + dir4[idx][1] - abs(dir4[idx][0] / 2)) == EMPTY)
					{	//斜めその２方向にジャンプ時の進行方向に壁がないか
						if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[idx][0] - abs(dir4[idx][1]), mov.get_from_pos_y() + dir4[idx][1] - abs(dir4[idx][0])) == EMPTY)
						{	//斜めその２方向にジャンプ時の移動座標に駒がない時
							if (mode == 1)return true;	//モード1ならこの時点でtrueを返す

							if (mov.get_to_pos() == xy_to_pos(mov.get_from_pos_x() + dir4[idx][0] - abs(dir4[idx][1]), mov.get_from_pos_y() + dir4[idx][1] - abs(dir4[idx][0])))
							{	//着手したい位置と移動可能座標が一致するとき
								return true;
							}
						}
					}
				}
			}
		}
	}
	//どれも一致しない時
	return false;
}

bool end_check_quoridor(RULES_and_MAKE_MOVE& rmm, int player_name, int tp)
{
	int x, y;

	if (player_name == _1P) 
	{
		for (x = 1, y = 1; x <= rmm.width; x += 2)
			if (xy_to_pos(x, y) == tp) {
				return true;
			}
	}
	else if (player_name == _2P) 
	{
		for (x = 1, y = rmm.height; x <= rmm.width; x += 2)
			if (xy_to_pos(x, y) == tp) {
				return true;
			}
	}
	else if (player_name == _3P) 
	{
		for (x = rmm.width, y = 1; y <= rmm.height; y += 2)
			if (xy_to_pos(x, y) == tp) {
				return true;
			}
	}
	else if (player_name == _4P) 
	{
		for (x = 1, y = 1; y <= rmm.height; y += 2)
			if (xy_to_pos(x, y) == tp) {
				return true;
			}
	}

	return false;
}


bool le_sim_quoridor(RULES_and_MAKE_MOVE& rmm, int pos_1, int pos_2) 
{	//全てのプレイヤーが壁を置いてゴールできるか検証する
	for (int pn = 0; pn < rmm.get_player_num(); pn++) 
	{
		int win_count = 0;

		int koma_size_max = rmm.get_koma_data_size(pn);
		int koma_size;
		for (koma_size = 0; (koma_size < koma_size_max) && (rmm.get_koma_type(pn, koma_size) != QMEN); koma_size++);	//koma_sizeには移動駒のインデックス
		

		vector<vector<int>> q_root;	//どのルートを探索しているのか
		vector<int> q_list;	//これまで通った座標

		vector<int> q_point;


		q_point.push_back(0);
		q_point.push_back(rmm.get_pos(koma_size, pn));
		q_point.push_back(rmm.get_x(koma_size, pn));
		q_point.push_back(rmm.get_y(koma_size, pn));

		q_root.push_back(q_point);
		q_list.push_back(q_point[1]);

		int idx = 0;

		while (q_root[0][0] < 4) {	//根のノードが全て探索すると全探索終了
			if (q_root[idx][0] < 4) {
				bool q_next_flag = true;	//何に使うの

				int target_x = q_root[idx][2];
				int target_y = q_root[idx][3];
				int tw_x = target_x + dir4[q_root[idx][0]][X_POINT] / 2;
				int tw_y = target_y + dir4[q_root[idx][0]][Y_POINT] / 2;

				if ((rmm.get_player_name_from_pnboard(tw_x, tw_y) == EMPTY) && (pos_1 != xy_to_pos(tw_x, tw_y)) && (pos_2 != xy_to_pos(tw_x, tw_y)))
				{	//移動先に壁がない時（盤外もはじいてくれるはず）また、これから壁でふさぐ2マスもない時（間１マスは移動時には無視してヨシ）
					bool q_root_flag = true;

					TE e_mov;
					e_mov.set(pn, QMEN, target_x, target_y, target_x + dir4[q_root[idx][0]][X_POINT], target_y + dir4[q_root[idx][0]][Y_POINT], rmm.play_comand_additional_information[0]);

					for (int i = 0; i < (int)q_list.size(); i++) {	//これまでの探索中に通ったか調べたい
						if (q_list[i] == e_mov.get_to_pos())
						{	//行ったことがある
							q_root_flag = false;
						}
					}

					if (q_root_flag) {	//行ったことが無い
						if (end_check_quoridor(rmm, pn, e_mov.get_to_pos()))
						{
							win_count++;
							break;	//while文までのみループ抜けしてくれお願いします
						}


						q_point.clear();

						q_point.push_back(0);
						q_point.push_back(e_mov.get_to_pos());
						q_point.push_back(e_mov.get_to_pos_x());
						q_point.push_back(e_mov.get_to_pos_y());

						q_root.push_back(q_point);
						q_list.push_back(q_point[1]);

						idx++;

						q_next_flag = false;

						//koma_data_ext
					}
				}
				if (q_next_flag) {
					int box[4];
					box[0] = q_root[idx][0] + 1;	//次の方向
					box[1] = q_root[idx][1];
					box[2] = q_root[idx][2];
					box[3] = q_root[idx][3];

					q_root[idx].clear();

					q_root[idx].push_back(box[0]);
					q_root[idx].push_back(box[1]);
					q_root[idx].push_back(box[2]);
					q_root[idx].push_back(box[3]);
				}
			}
			else {	//葉ノードの探索終了で一つ戻る
				q_root.pop_back();
				idx--;
			}
		}

		
		if (win_count == 0)
			return false;

	}
	return true;
}

int dis_sim_quoridor(RULES_and_MAKE_MOVE& rmm, int pn, int x, int y)
{	//指定されたプレイヤーのゴールまでの距離を計る
	int g_dis = rmm.width * rmm.height;	//最高距離を想定する

	int koma_size_max = rmm.get_koma_data_size(pn);
	int koma_size;
	for (koma_size = 0; (koma_size < koma_size_max) && (rmm.get_koma_type(pn, koma_size) != QMEN); koma_size++);	//koma_sizeには移動駒のインデックス


	vector<vector<int>> q_root;	//どのルートを探索しているのか
	vector<int> q_list;	//これまで通った座標と距離
	vector<int> q_list_dis;

	vector<int> q_point;


	q_point.push_back(0);
	q_point.push_back(xy_to_pos(x, y));
	q_point.push_back(x);
	q_point.push_back(y);
	q_point.push_back(0);

	q_root.push_back(q_point);

	q_list.push_back(q_point[1]);	//スタート地点の座標
	q_list_dis.push_back(q_point[4]);		//スタート地点の距離

	int idx = 0;

	while (q_root[0][0] < 4) {	//根のノードが全て探索すると全探索終了
		if (q_root[idx][0] < 4) {

			//if (pn == 1) fprintf(stderr, "\n方向%d,座標(%d,%d),距離%d,最大距離%d,koma_type%d", q_root[idx][0], q_root[idx][2], q_root[idx][3], q_root[idx][4], g_dis, rmm.get_koma_type(pn, koma_size));

			bool q_next_flag = true;

			int target_x = q_root[idx][2];
			int target_y = q_root[idx][3];
			int tw_x = target_x + dir4[q_root[idx][0]][X_POINT] / 2;
			int tw_y = target_y + dir4[q_root[idx][0]][Y_POINT] / 2;

			if (rmm.get_player_name_from_pnboard(tw_x, tw_y) == EMPTY)
			{	//移動先に壁がない時（盤外もはじいてくれるはず)
				bool q_root_flag = true;
				bool q_goal_flag = true;

				int x_tp = target_x + dir4[q_root[idx][0]][X_POINT];
				int y_tp = target_y + dir4[q_root[idx][0]][Y_POINT];

				for (size_t i = 0; i < q_list.size(); i++) {	//これまでの探索中に通ったか調べたい
					if (q_list[i] == xy_to_pos(x_tp, y_tp))
					{	//行ったことがある
						if (q_list_dis[i] > q_root[idx][4]) 
						{	//行ったことある場所で距離が短い時

							//if (pn == 1) fprintf(stderr, "行ったことあり%d→", q_list_dis[i]);

							q_list_dis[i] = q_root[idx][4];	//新ルートの距離を更新

							//if (pn == 1) fprintf(stderr, "%d", q_list_dis[i]);

							if (end_check_quoridor(rmm, pn, xy_to_pos(x_tp, y_tp)))
							{	//ゴールする場合
								if (g_dis > q_root[idx][4] + 1)
								{
									//if (pn == 1) fprintf(stderr, "ゴールする%d→", g_dis);

									g_dis = q_root[idx][4] + 1;

									//if (pn == 1) fprintf(stderr, "%d", g_dis);
								}
								q_goal_flag = false;	//一度ゴール探索をした
							}
						}
						else 
						{	//距離が同じかより遠い時
							q_root_flag = false;	//見込みなしでこれ以上は見ない
						}
						break;	//一致したということはこれ以上探索する必要無し
					}
				}

				if (q_root_flag) {	//行ったことが無いか行ったことあるが見込みがない時
					if (q_goal_flag) 
					{	//行ったことない場所でゴール確認していない時
						if (end_check_quoridor(rmm, pn, xy_to_pos(x_tp, y_tp)))
						{	//ゴールする場合
							if (g_dis > q_root[idx][4] + 1)
							{
								//if (pn == 1) fprintf(stderr, "ゴールする%d→", g_dis);

								g_dis = q_root[idx][4] + 1;

								//if (pn == 1) fprintf(stderr, "%d", g_dis);
							}
						}
					}

					int dis = q_root[idx][4];	//現在の距離

					q_point.clear();

					q_point.push_back(0);
					q_point.push_back(xy_to_pos(x_tp, y_tp));
					q_point.push_back(x_tp);
					q_point.push_back(y_tp);
					q_point.push_back(dis + 1);	//次の距離

					q_root.push_back(q_point);

					q_list.push_back(q_point[1]);
					q_list_dis.push_back(q_point[4]);

					idx++;

					q_next_flag = false;	//新しい地点から次の方向は見ないように
				}
			}
			if (q_next_flag) {	//行ったことがあったり壁があって進めないと無視して現地点から次の方向を見る
				int box[5];
				box[0] = q_root[idx][0] + 1;	//次の方向
				box[1] = q_root[idx][1];
				box[2] = q_root[idx][2];
				box[3] = q_root[idx][3];
				box[4] = q_root[idx][4];

				q_root[idx].clear();

				q_root[idx].push_back(box[0]);
				q_root[idx].push_back(box[1]);
				q_root[idx].push_back(box[2]);
				q_root[idx].push_back(box[3]);
				q_root[idx].push_back(box[4]);

			}
		}
		else {	//葉ノードの探索終了で一つ戻る
			q_root.pop_back();
			idx--;
		}
	}

	//if (pn == 1) fprintf(stderr, "\n\n");
	return g_dis;
}


void RULES_and_MAKE_MOVE::state_board_quoridor(int sb_debug)
{	//奇数かつ正方形に盤面を作成すること9×9または17×17など
	int mid = width / 2 + 1;

	int max_wall_count;
	int wall_count;
	if (get_player_num() > 2)max_wall_count = (width + 3) / 4;
	else max_wall_count = (width + 3) / 2;

	add_koma_data(xy_to_pos(mid, height), QMEN, _1P);
	for (wall_count = 0; wall_count < max_wall_count; wall_count++)add_koma_data(QWALL, _1P);

	add_koma_data(xy_to_pos(mid, 1), QMEN, _2P);
	for (wall_count = 0; wall_count < max_wall_count; wall_count++)add_koma_data(QWALL, _2P);

	if (get_player_num() == 2)return;

	add_koma_data(xy_to_pos(1, mid), QMEN, _3P);
	for (wall_count = 0; wall_count < max_wall_count; wall_count++)add_koma_data(QWALL, _3P);

	if (get_player_num() == 3)return;

	add_koma_data(xy_to_pos(width, mid), QMEN, _4P);
	for (wall_count = 0; wall_count < max_wall_count; wall_count++)add_koma_data(QWALL, _4P);

}


bool RULES_and_MAKE_MOVE::legal_quoridor(TE mov, bool uw_flag)
{
	int x_fp = mov.get_from_pos_x();
	int y_fp = mov.get_from_pos_y();
	int x_tp = mov.get_to_pos_x();
	int y_tp = mov.get_to_pos_y();

#if PRINT_ILlegal
	illegal_id = 0;
#endif

	int koma_size_max = get_koma_data_size(mov.get_player_name());
	int koma_size;
	for (koma_size = 0; (koma_size < koma_size_max) && (get_koma_type(mov.get_player_name(), koma_size) != QMEN); koma_size++);	//koma_sizeには移動駒のインデックス
	TE e_mov;
	e_mov.setp(mov.get_player_name(), get_koma_type(mov.get_player_name(), koma_size), get_pos(koma_size, mov.get_player_name()), 0, play_comand_additional_information[0]);

	if (qenable_mov(*this, e_mov, 1) == false)
	{	//駒の着手可能場所がない時
		if (mov.is_pass()) 
		{
			return true;
		}
	}
	else if (mov.is_pass()) 
	{	//パス以外で着手できるのにパスする
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}



	if (x_tp < 1 || x_tp > width || y_tp < 1 || y_tp > height)
	{
#if PRINT_ILlegal
		//盤外に着手しようとしている
		illegal_id = 2;
#endif
		return false;
	}

	
	if (get_player_name_from_pnboard(mov.get_to_pos()) != EMPTY)
	{
#if PRINT_ILlegal
		//既に駒が置かれている
		illegal_id = 3;
#endif
		return false;
	}
	else if (mov.get_koma_type() == QMEN)
	{	//移動駒を着手するとき
		if (x_tp % 2 != 1 || y_tp % 2 != 1) 
		{	//横か縦が奇数でないとき
#if PRINT_ILlegal
			//移動駒の着手位置ではない
			illegal_id = 4;
#endif
			return false;
		}
		else 
		{
			if (qenable_mov(*this, mov, 0) == false)
			{	
#if PRINT_ILlegal
				//移動可能座標に着手していない
				illegal_id = 5;
#endif
				return false;
			}
		}
	}
	else
	{	//壁を着手するとき
		//壁は移動できない
		if (x_fp > 0 && x_fp <= width && y_fp > 0 && y_fp <= height)
		{
#if PRINT_ILlegal
			//盤内の壁を動かそうとしているとき
			illegal_id = 6;
#endif
			return false;
		}
		else if (x_tp % 2 == y_tp % 2)
		{	//奇数かつ奇数または偶数かつ偶数のとき
#if PRINT_ILlegal
			//移動駒の着手位置
			illegal_id = 7;
#endif
			return false;
		}
		else if ( (x_tp % 2 == 0 && y_tp >= 1 && y_tp <= height) || (x_tp % 2 == 1 && x_tp >= 1 && x_tp <= width))
		{	//置けるエリア内の時
			if (x_tp % 2 == 0) 
			{	//縦方向に確認したい
				if ((get_player_name_from_pnboard(xy_to_pos(x_tp, y_tp + 1)) != EMPTY)||(get_player_name_from_pnboard(xy_to_pos(x_tp, y_tp + 2)) != EMPTY)) {
#if PRINT_ILlegal
					//縦に置けない
					illegal_id = 8;
#endif
					return false;
				}
				else if (le_sim_quoridor(*this, mov.get_to_pos(), xy_to_pos(x_tp, y_tp + 2)) == false) 
				{
#if PRINT_ILlegal
					//詰みが発生し縦に置けない
					illegal_id = 9;
#endif
					return false;
				}
			}
			else 
			{	//横方向に確認したい
				if ((get_player_name_from_pnboard(xy_to_pos(x_tp + 1, y_tp)) != EMPTY) || (get_player_name_from_pnboard(xy_to_pos(x_tp + 2, y_tp)) != EMPTY)) {
#if PRINT_ILlegal
					//横に置けない
					illegal_id = 10;
#endif
					return false;
				}
				else if (le_sim_quoridor(*this, mov.get_to_pos(), xy_to_pos(x_tp + 2, y_tp)) == false)
				{
#if PRINT_ILlegal
					//詰みが発生し縦に置けない
					illegal_id = 11;
#endif
					return false;
				}
			}
		}
		else
		{
#if PRINT_ILlegal
			//壁の3つ分の大きさが確保できない時
			illegal_id = 12;
#endif
			return false;
		}
	}


	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_quoridor(TE mov)		//問題なければtrueを返す(add_koma_dataをしたいならここ)
{
	if (mov.get_koma_type() == QWALL)
	{	//壁を配置する際（壁は3マス分の着手になるので壁の開始地点から+2駒をここで置く）
		int x_tp = mov.get_to_pos_x();
		int y_tp = mov.get_to_pos_y();
		if (x_tp % 2 == 0)
		{	//縦に壁を置く
			add_koma_data(xy_to_pos(x_tp, y_tp + 1), QWALL, mov.get_player_name());
			add_koma_data(xy_to_pos(x_tp, y_tp + 2), QWALL, mov.get_player_name());
		}
		else
		{	//横に壁を置く
			add_koma_data(xy_to_pos(x_tp + 1, y_tp), QWALL, mov.get_player_name());
			add_koma_data(xy_to_pos(x_tp + 2, y_tp), QWALL, mov.get_player_name());
		}
	}

	return true;
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_quoridor(TE mov)		//問題なければtrueを返す
{


	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_quoridor()
{
	ed.init(get_player_num());

	int koma_size_max;
	int koma_size;

	for (int pn = 0; pn < get_player_num(); pn++) {
		koma_size_max = get_koma_data_size(pn);
		for (koma_size = 0; (koma_size < koma_size_max) && (get_koma_type(pn, koma_size) != QMEN); koma_size++);
		if (end_check_quoridor(*this, pn, get_pos(koma_size, pn))) 
		{
			end_id.push_back(1);
			ed.set_win_player(pn);
		}
	}
	
	return;
}

int RULES_and_MAKE_MOVE::get_next_player_quoridor(int player_name)
{
	return(player_name + 1) % get_player_num();
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_quoridor(int level)
{
	int value[4][2] = { { 0, 0 },{ 0,0 },{ 0,0 },{0,0} };
	int weight[3][2] = { { 1, 1 },{ 1,2 },{ 2,1 } };	//level0～2の重み自分重視か邪魔重視か・・・level 0：通常，level 1：相手を邪魔しようとする，level 2：自分重視

	int level_q = level;
	int max_score = width * height;

	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	for (int pn = 0; pn < get_player_num(); pn++) {
		int koma_size_max = get_koma_data_size(pn);
		int koma_size;
		for (koma_size = 0; (koma_size < koma_size_max) && (get_koma_type(pn, koma_size) != QMEN); koma_size++);

		value[pn][0] = max_score - dis_sim_quoridor(*this, pn, get_x(koma_size, pn), get_y(koma_size, pn));
		//fprintf(stderr, "\n(%d,%d[%d,%d])", pn, value[pn][0], get_x(koma_size, pn), get_y(koma_size, pn));
	}
	for (int pn_1 = 0; pn_1 < get_player_num(); pn_1++) {
		for (int pn_2 = 0; pn_2 < get_player_num(); pn_2++) {
			if (pn_1 != pn_2)value[pn_1][1] += value[pn_2][0] / get_player_num();
		}
		ed.set_value(pn_1, value[pn_1][0] * weight[level_q][0] - value[pn_1][1] * weight[level_q][1]);
	}
	//評価値は自プレイヤのゴールまでの距離*重み-相手プレイヤのゴールまでの距離/プレイヤ人数*重み

	return;
}
