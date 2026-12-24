#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	CMEN = 1,
	TOTAL
} KTS;

vector<int> koma_board_object_number_chinesecheckers = { CMEN };	//処理における駒の名前
string koma_display_object_chinesecheckers[] = { "〇"  ,  "Ｋ" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_chinesecheckers[] = { "m"   ,   "k" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること

void RULES_and_MAKE_MOVE::init_koma_array_chinesecheckers() {

	koma_board_object_number = koma_board_object_number_chinesecheckers;
	koma_display_object = koma_display_object_chinesecheckers;
	koma_command_name = koma_command_name_chinesecheckers;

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

static int dir4[6][2] = { {-1,1},{0,1},{-1,0},{1,0},{0,-1},{1,-1} };//[0]左下、[1]下、[2]左、[3]右、[4]上、[5]右上

bool cckyousei_narazu_koma_ch(int koma_type)
{
	//なりが無いのでいらないかも
	return true;
}

bool ccnari_place_ch(TE mov) {

	//これもなりが無いのでいらない
	return true;
}

int next_player_cc(int player_name, int player_num)	//6人まで対応するOPPONENT_PLAYER
{
	return(player_name + 1) % player_num;

	return OPPONENT_PLAYER(player_name);
}


#define KOMA_TYPE_QUANTITY 2

//==========================================処理==========================================

/** ----------------------------------------------------------------------------
 * @brief movが可能かの判断
 *
 * @param [in] mov : to_pos は 初期値(0)でも可 その場合は移動先任意で判断
 * @return 不可なら0, 1手移動可なら 1, 2手移動可なら2, 1&2の場合は2が優先
 */
int RULES_and_MAKE_MOVE::ccenable_mov(const TE& mov) // to_pos は 初期値(0)でも可 その場合は移動先任意で判断
{

	int one_move_flag = 0;//動いた回数のフラッグ

	for (int i = 0; i < 6; i++) {
		int target_x = mov.get_from_pos_x() + dir4[i][X_POINT];//駒によって動ける場所x
		int target_y = mov.get_from_pos_y() + dir4[i][Y_POINT];//駒によって動ける場所y
		//fprintf(stderr, "  (%d %d)(%d %d)%d\n", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));

		if ((mov.get_to_pos_x() == 0 || mov.get_to_pos_x() == target_x) && (mov.get_to_pos_y() == 0 || mov.get_to_pos_y() == target_y) && get_player_name_from_pnboard(target_x, target_y) == EMPTY) {//行ける場所でかつEMPTYかどうか(get_to_posの==0はどのようなときかわからない)
			one_move_flag = 1;
		}

		if (get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _1P ||
			get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _2P ||
			get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _3P ||
			get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _4P ||
			get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _5P ||
			get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _6P) {//行ける場所に1Pか2Pの駒がある時(複数人いる場合はもっと増やす)
			target_x = mov.get_from_pos_x() + 2 * dir4[i][X_POINT];//2倍の移動した座標
			target_y = mov.get_from_pos_y() + 2 * dir4[i][Y_POINT];//2倍の移動した座標
			//fprintf(stderr, "(%d %d)(%d %d)%d ", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));
			if ((mov.get_to_pos_x() == 0 || mov.get_to_pos_x() == target_x) && (mov.get_to_pos_y() == 0 || mov.get_to_pos_y() == target_y) && get_player_name_from_pnboard(target_x, target_y) == EMPTY) { //ジャンプ先が空白
				//fprintf(stderr, "J ");
				return 2;
			}
		}
	}
	return one_move_flag;//0動けない、1隣に動ける、2敵の駒をまたいだ先に行ける
}

bool player_aria_le(RULES_and_MAKE_MOVE& rmm, const TE& mov) {	//移動先がプレイエリアかどうか
	int x, y;
	int cc_xdia;//x直線最大
	int cc_xsub;//x盤面の切れ端
	int cc_ydia;//x直線最大
	int cc_ysub;//x盤面の切れ端

	x = mov.get_to_pos_x();
	y = mov.get_to_pos_y();

	cc_xdia = rmm.width - int(rmm.width / 4);
	cc_xsub = rmm.width - cc_xdia;
	cc_ydia = rmm.height - int(rmm.width / 4);
	cc_ysub = rmm.height - cc_ydia;

	if (mov.get_player_name() == _1P || mov.get_player_name() == _6P) {
		if (x > cc_xsub && x <= cc_xdia && x <= rmm.width + cc_xsub - y + 1 && x >= rmm.width - cc_xsub - y + 1) {	//1Pと6Pのエリア
			return true;
		}
	}
	else if (mov.get_player_name() == _2P || mov.get_player_name() == _4P) {
		if (y > cc_ysub && y <= cc_ydia && x <= rmm.width + cc_xsub - y + 1 && x >= rmm.width - cc_xsub - y + 1) {	//2Pと4Pのエリア
			return true;
		}
	}
	else if (mov.get_player_name() == _3P || mov.get_player_name() == _5P) {
		if (x > cc_xsub && x <= cc_xdia && y > cc_ysub && y <= cc_ydia) {	//3Pと5Pのエリア
			return true;
		}
	}
	return false;
}

int ccenable_jump_value(RULES_and_MAKE_MOVE& rmm, const TE& mov, int koma_size, int tier_0_0, int tier_0_1, int tier_1_0, int tier_1_1) //駒が行きたい方向にジャンプできるか
{
	bool jump_enable_flag = false;

	for (int i = 0; i < 6; i++) {
		int target_x = mov.get_from_pos_x() + dir4[i][X_POINT];//駒によって動ける場所x
		int target_y = mov.get_from_pos_y() + dir4[i][Y_POINT];//駒によって動ける場所y

		if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _1P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _2P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _3P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _4P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _5P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _6P) {//行ける場所に1Pか2Pの駒がある時(複数人いる場合はもっと増やす)
			target_x = mov.get_from_pos_x() + 2 * dir4[i][X_POINT];//2倍の移動した座標
			target_y = mov.get_from_pos_y() + 2 * dir4[i][Y_POINT];//2倍の移動した座標

			TE jump_mov;
			jump_mov.set(mov.get_player_name(), rmm.get_koma_type(mov.get_player_name(), koma_size), mov.get_from_pos_x(), mov.get_from_pos_y(), target_x, target_y, rmm.play_comand_additional_information[0]);
			if (rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY) { //ジャンプ先が空白
				if (player_aria_le(rmm, jump_mov)) {	//移動先がEMPTYでプレイヤーのエリア内の時

					if (i == tier_0_0 || i == tier_0_1) {	//行きたい方向の時
						jump_enable_flag = true;
					}
				}
			}
		}
	}

	if (!jump_enable_flag) {	//6方向をみて一つもジャンプできない場合はゴールからの距離に応じてペナルティを返却する
		int x, y;
		int cc_xdia;//x直線最大
		int cc_xsub;//x盤面の切れ端

		x = mov.get_from_pos_x();
		y = mov.get_from_pos_y();
		cc_xdia = rmm.width - int(rmm.width / 4);
		cc_xsub = rmm.width - cc_xdia;

		if (mov.get_player_name() == _1P) {
			return -y;
		}
		else if (mov.get_player_name() == _2P) {
			return -x;
		}
		else if (mov.get_player_name() == _3P) {
			return -(rmm.height + rmm.width - x - y + 2);
		}
		else if (mov.get_player_name() == _4P) {
			return -(rmm.width - x + 1);
		}
		else if (mov.get_player_name() == _5P) {
			return -(x + y + cc_xsub - cc_xdia);
		}
		else if (mov.get_player_name() == _6P) {
			return -(rmm.height - y + 1);
		}
	}

	return 0;	//行きたい方向にジャンプできる場合はペナルティなし 最大はkomaの数×width
}


int ccenable_mov_le(RULES_and_MAKE_MOVE& rmm, const TE& mov, int koma_size) // to_pos は 初期値(0)でも可 その場合は移動先任意で判断
{

	int one_move_flag = 0;//動いた回数のフラッグ

	for (int i = 0; i < 6; i++) {
		int target_x = mov.get_from_pos_x() + dir4[i][X_POINT];//駒によって動ける場所x
		int target_y = mov.get_from_pos_y() + dir4[i][Y_POINT];//駒によって動ける場所y
		//fprintf(stderr, "  (%d %d)(%d %d)%d\n", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));

		TE e_mov;
		e_mov.set(mov.get_player_name(), rmm.get_koma_type(mov.get_player_name(), koma_size), mov.get_from_pos_x(), mov.get_from_pos_y(), target_x, target_y, rmm.play_comand_additional_information[0]);

		if (rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY) {//行ける場所でかつEMPTYかどうか(get_to_posの==0はどのようなときかわからない)
			if (player_aria_le(rmm, e_mov)) {	//移動先がEMPTYでプレイヤーのエリア内の時
				one_move_flag = 1;
			}
		}

		if (rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _1P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _2P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _3P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _4P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _5P ||
			rmm.get_player_name_from_pnboard(mov.get_from_pos_x() + dir4[i][X_POINT], mov.get_from_pos_y() + dir4[i][Y_POINT]) == _6P) {//行ける場所に1Pか2Pの駒がある時(複数人いる場合はもっと増やす)
			target_x = mov.get_from_pos_x() + 2 * dir4[i][X_POINT];//2倍の移動した座標
			target_y = mov.get_from_pos_y() + 2 * dir4[i][Y_POINT];//2倍の移動した座標
			//fprintf(stderr, "(%d %d)(%d %d)%d ", target_x, target_y, mov.get_to_pos_x(), mov.get_to_pos_y(), get_player_name_from_pnboard(target_x, target_y));

			TE ee_mov;
			ee_mov.set(mov.get_player_name(), rmm.get_koma_type(mov.get_player_name(), koma_size), mov.get_from_pos_x(), mov.get_from_pos_y(), target_x, target_y, rmm.play_comand_additional_information[0]);
			if (rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY) { //ジャンプ先が空白
				if (player_aria_le(rmm, ee_mov)) {	//移動先がEMPTYでプレイヤーのエリア内の時
					return 2;
				}
			}
		}
	}
	return one_move_flag;//0動けない、1隣に動ける、2敵の駒をまたいだ先に行ける
}

void ccenable_mov_1(RULES_and_MAKE_MOVE& rmm, const TE& mov) {	//2ターン目以降はこれ
	vector<vector<int>> cc_root;	//どのルートを探索しているのか
	vector<int> cc_list;	//これまで通った座標

	vector<int> cc_point;

	cc_point.push_back(0);
	cc_point.push_back(mov.get_from_pos());
	cc_point.push_back(mov.get_from_pos_x());
	cc_point.push_back(mov.get_from_pos_y());

	cc_root.push_back(cc_point);
	cc_list.push_back(cc_point[1]);

	int idx = 0;

	for (int i = 0; i < 6; i++) {
		int target_x = cc_root[idx][2] + dir4[i][X_POINT];//駒によって動ける場所x
		int target_y = cc_root[idx][3] + dir4[i][Y_POINT];//駒によって動ける場所y

		TE ee_mov;
		ee_mov.set(mov.get_player_name(), mov.get_koma_type(), cc_root[idx][2], cc_root[idx][3], target_x, target_y, rmm.play_comand_additional_information[0]);

		if (rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY && player_aria_le(rmm, ee_mov)) {//行ける場所でかつEMPTYかどうか
			cc_list.push_back(ee_mov.get_to_pos());
		}
	}

	while (cc_root[0][0] < 6) {	//根のノードが全て探索すると全探索終了
		if (cc_root[idx][0] < 6) {
			bool cc_next_flag = true;

			int target_x = cc_root[idx][2] + dir4[cc_root[idx][0]][X_POINT];//駒によって動ける場所x
			int target_y = cc_root[idx][3] + dir4[cc_root[idx][0]][Y_POINT];//駒によって動ける場所y

			if (rmm.get_player_name_from_pnboard(target_x, target_y) == _1P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _2P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _3P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _4P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _5P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _6P) {//行ける場所に1Pか2Pの駒がある時(複数人いる場合はもっと増やす)
				int j_target_x = cc_root[idx][2] + 2 * dir4[cc_root[idx][0]][X_POINT];//2倍の移動した座標
				int j_target_y = cc_root[idx][3] + 2 * dir4[cc_root[idx][0]][Y_POINT];//2倍の移動した座標

				bool cc_root_flag = true;
				TE e_mov;
				e_mov.set(mov.get_player_name(), mov.get_koma_type(), cc_root[idx][2], cc_root[idx][3], j_target_x, j_target_y, rmm.play_comand_additional_information[0]);

				if (rmm.get_player_name_from_pnboard(j_target_x, j_target_y) == EMPTY && player_aria_le(rmm, e_mov)) { //ジャンプ先が空白でなおかつプレイヤーエリア内か
					for (size_t i = 0; i < cc_list.size(); i++) {	//これまでの探索中に通ったか調べたい
						if (cc_list[i] == e_mov.get_to_pos()) {	//行ったことがある
							cc_root_flag = false;
						}
					}

					if (cc_root_flag) {	//行ったことが無い
						cc_point.clear();

						cc_point.push_back(0);
						cc_point.push_back(e_mov.get_to_pos());
						cc_point.push_back(e_mov.get_to_pos_x());
						cc_point.push_back(e_mov.get_to_pos_y());

						cc_root.push_back(cc_point);
						cc_list.push_back(cc_point[1]);

						idx++;

						cc_next_flag = false;

						//koma_data_ext
					}
				}
			}
			if (cc_next_flag) {
				int box[4];
				box[0] = cc_root[idx][0] + 1;	//次の方向
				box[1] = cc_root[idx][1];
				box[2] = cc_root[idx][2];
				box[3] = cc_root[idx][3];

				cc_root[idx].clear();

				cc_root[idx].push_back(box[0]);
				cc_root[idx].push_back(box[1]);
				cc_root[idx].push_back(box[2]);
				cc_root[idx].push_back(box[3]);
			}
		}
		else {	//葉ノードの探索終了で一つ戻る
			cc_root.pop_back();
			idx--;
		}
	}

	rmm.set_koma_data_ext(-1);
	for (size_t i = 0; i < cc_list.size(); i++) {
		rmm.set_koma_data_ext(cc_list[i]);	//cc_list[i]には駒が動くことのできる全ての座標が格納されているはず
	}

	return;
	//駒一つについての全てのルートを探索した
}

int ccenable_mov_2(RULES_and_MAKE_MOVE& rmm, const TE& mov) {	//連続ジャンプの試験用ccenable_mov_2（1ターン目のみこれを使う）
	vector<vector<int>> cc_root;	//どのルートを探索しているのか
	vector<int> cc_list;	//これまで通った座標

	vector<int> cc_point;

	cc_point.push_back(-1);
	cc_point.push_back(mov.get_from_pos());
	cc_point.push_back(mov.get_from_pos_x());
	cc_point.push_back(mov.get_from_pos_y());

	cc_root.push_back(cc_point);
	cc_list.push_back(cc_point[1]);

	int idx = 0;

	for (int i = 0; i < 6; i++) {
		int target_x = cc_root[idx][2] + dir4[i][X_POINT];//駒によって動ける場所x
		int target_y = cc_root[idx][3] + dir4[i][Y_POINT];//駒によって動ける場所y

		if (mov.get_to_pos_x() == target_x && mov.get_to_pos_y() == target_y && rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY) {//行ける場所でかつEMPTYかどうか
			if (player_aria_le(rmm, mov)) {	//ジャンプしたい場所が一マスとなりで一致してなおかつEMPTYである時
				//koma_data_ext?
				return 1;
			}
		}
	}

	while (cc_root[0][0] < 6) {	//根のノードが全て探索すると全探索終了
		if (cc_root[idx][0] < 6) {
			int box[4];
			box[0] = cc_root[idx][0] + 1;	//次の方向
			box[1] = cc_root[idx][1];
			box[2] = cc_root[idx][2];
			box[3] = cc_root[idx][3];

			cc_root[idx].clear();

			cc_root[idx].push_back(box[0]);
			cc_root[idx].push_back(box[1]);
			cc_root[idx].push_back(box[2]);
			cc_root[idx].push_back(box[3]);


			int target_x = cc_root[idx][2] + dir4[cc_root[idx][0]][X_POINT];//駒によって動ける場所x
			int target_y = cc_root[idx][3] + dir4[cc_root[idx][0]][Y_POINT];//駒によって動ける場所y

			if (rmm.get_player_name_from_pnboard(target_x, target_y) == _1P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _2P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _3P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _4P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _5P ||
				rmm.get_player_name_from_pnboard(target_x, target_y) == _6P) {//行ける場所に1Pか2Pの駒がある時(複数人いる場合はもっと増やす)
				target_x = cc_root[idx][2] + 2 * dir4[cc_root[idx][0]][X_POINT];//2倍の移動した座標
				target_y = cc_root[idx][3] + 2 * dir4[cc_root[idx][0]][Y_POINT];//2倍の移動した座標

				bool cc_root_flag = true;
				TE e_mov;
				e_mov.set(mov.get_player_name(), mov.get_koma_type(), cc_root[idx][2], cc_root[idx][3], target_x, target_y, rmm.play_comand_additional_information[0]);

				if (rmm.get_player_name_from_pnboard(target_x, target_y) == EMPTY && player_aria_le(rmm, e_mov)) { //ジャンプ先が空白でなおかつプレイヤーエリア内か
					for (size_t i = 0; i < cc_list.size(); i++) {	//これまでの探索中に通ったか調べたい
						if (cc_list[i] == e_mov.get_to_pos()) {	//行ったことがある
							cc_root_flag = false;
						}
					}

					if (cc_root_flag) {	//行ったことが無い
						cc_point.clear();

						cc_point.push_back(-1);
						cc_point.push_back(e_mov.get_to_pos());
						cc_point.push_back(e_mov.get_to_pos_x());
						cc_point.push_back(e_mov.get_to_pos_y());

						cc_root.push_back(cc_point);
						cc_list.push_back(cc_point[1]);

						idx++;

						if (mov.get_to_pos() == e_mov.get_to_pos()) {//目的地かどうか
							//koma_data_ext?

							return 2;
						}
					}
				}
			}
		}
		else {	//葉ノードの探索終了で一つ戻る
			cc_root.pop_back();
			idx--;
		}
	}

	return 0;
	//0動けない、1隣に動ける、2敵の駒をまたいだ先に行ける
}


void RULES_and_MAKE_MOVE::state_board_chinesecheckers(int sb_debug)
{
	//fprintf(stderr, "(%d %d)", width, height);
	int x, y, vx;
	int cc_xdia;//x直線最大
	int cc_xsub;//x盤面の切れ端
	int cc_ydia;//x直線最大
	int cc_ysub;//x盤面の切れ端

	cc_xdia = width - int(width / 4);
	cc_xsub = width - cc_xdia;
	cc_ydia = height - int(width / 4);
	cc_ysub = height - cc_ydia;

	if (sb_debug == SD_SETBD) { //何もしない
	}
	else
	{
		if (sb_debug == 2) { //テスト盤面
			add_koma_data(xy_to_pos(7, 1), CMEN, _1P);
			add_koma_data(xy_to_pos(6, 2), CMEN, _1P);
			add_koma_data(xy_to_pos(7, 3), CMEN, _1P);
			add_koma_data(xy_to_pos(1, 7), CMEN, _2P);
			add_koma_data(xy_to_pos(2, 7), CMEN, _2P);
			add_koma_data(xy_to_pos(3, 6), CMEN, _2P);
			if (get_player_num() == _2P)return;
			add_koma_data(xy_to_pos(7, 7), CMEN, _3P);
			add_koma_data(xy_to_pos(7, 6), CMEN, _3P);
			add_koma_data(xy_to_pos(6, 6), CMEN, _3P);
			if (get_player_num() == _3P)return;
			add_koma_data(xy_to_pos(8, 3), CMEN, _4P);
			add_koma_data(xy_to_pos(9, 3), CMEN, _4P);
			add_koma_data(xy_to_pos(7, 4), CMEN, _4P);
			if (get_player_num() == _4P)return;
			add_koma_data(xy_to_pos(3, 3), CMEN, _5P);
			add_koma_data(xy_to_pos(3, 4), CMEN, _5P);
			add_koma_data(xy_to_pos(4, 4), CMEN, _5P);
			if (get_player_num() == _5P)return;
			add_koma_data(xy_to_pos(3, 9), CMEN, _6P);
			add_koma_data(xy_to_pos(3, 8), CMEN, _6P);
			add_koma_data(xy_to_pos(4, 7), CMEN, _6P);
			return;
		}
		else if (sb_debug == 3) { //デバッグ3のとき
			for (x = width; x > (cc_xsub * 3); x--) {//右の△プレイヤー2の初期配置
				for (y = (cc_ysub + 1); y < (cc_ysub + 2 + (width - x)); y++) {
					add_koma_data(xy_to_pos(x, y), CMEN, _2P);
				}
			}

			for (y = height; y > (cc_ysub * 3); y--) {//下の△プレイヤー1の初期配置
				for (x = (cc_xsub + 1); x < (cc_xsub + 2 + (height - y)); x++) {
					add_koma_data(xy_to_pos(x, y), CMEN, _1P);
				}
			}
			if (get_player_num() == 2) return;

			for (vx = cc_xsub + 1; vx <= cc_xsub * 2 + 1; vx++) {//左の角プレイヤー3の初期配置
				for (y = cc_ysub + 1, x = vx; x > cc_xsub; x--, y++) {
					add_koma_data(xy_to_pos(x, y), CMEN, _3P);
				}
			}
			return;
		}
		else {	//デバッグ2と3以外
			for (x = width; x > (cc_xsub * 3 + 1); x--) {//右の△プレイヤー2の初期配置
				for (y = (cc_ysub + 1); y < (cc_ysub + 2 + (width - x)); y++) {
					add_koma_data(xy_to_pos(x, y), CMEN, _2P);
				}
			}

			for (y = height; y > (cc_ysub * 3 + 1); y--) {//下の△プレイヤー1の初期配置
				for (x = (cc_xsub + 1); x < (cc_xsub + 2 + (height - y)); x++) {
					add_koma_data(xy_to_pos(x, y), CMEN, _1P);
				}
			}
			if (get_player_num() == 2) {
				if (sb_debug == 1) {
					add_koma_data(xy_to_pos(4, 9), CMEN, _1P);
					add_koma_data(xy_to_pos(5, 8), CMEN, _1P);
				}
				return;
			}

			if (sb_debug == 1) {
				add_koma_data(xy_to_pos(7, 5), CMEN, _3P);
				add_koma_data(xy_to_pos(6, 6), CMEN, _3P);
				add_koma_data(xy_to_pos(6, 7), CMEN, _3P);
			}
			else {
				for (vx = cc_xsub + 1; vx <= cc_xsub * 2; vx++) {//左の角プレイヤー3の初期配置
					for (y = cc_ysub + 1, x = vx; x > cc_xsub; x--, y++) {
						add_koma_data(xy_to_pos(x, y), CMEN, _3P);
					}
				}
			}
			if (get_player_num() == 3)return;

			for (x = 1; x <= cc_xsub; x++) {//左の△4Pの初期配置
				for (y = (cc_ysub * 3 + 1); y > (cc_ysub * 3 + 1 - x); y--) {
					add_koma_data(xy_to_pos(x, y), CMEN, _4P);
				}
			}
			if (get_player_num() == 4)return;

			for (vx = width - cc_xsub; vx > width - cc_xsub * 2; vx--) {//右の角プレイヤー5の初期配置
				for (x = vx, y = height - cc_ysub; x <= cc_xdia; x++, y--) {
					add_koma_data(xy_to_pos(x, y), CMEN, _5P);
				}
			}
			if (get_player_num() == 5)return;

			for (y = 1; y <= cc_ysub; y++) {//上の△
				for (x = (cc_xsub * 3 + 1); x > (cc_xsub * 3 + 1 - y); x--) {
					add_koma_data(xy_to_pos(x, y), CMEN, _6P);
				}
			}
			if (get_player_num() == 6)return;
		}
	}
}


bool RULES_and_MAKE_MOVE::legal_chinesecheckers(TE mov, bool uw_flag)
{
	//fprintf(stderr, "%d ", 2);

#if PRINT_ILlegal
	illegal_id = 0;
#endif

	if (get_koma_data_ext_size() != 0) {	//一番最初はkoma_data_ext_size()が0なので例外
		int koma_size_max = get_koma_data_size(mov.get_player_name());

		if ((int)get_koma_data_ext_size() == (int)(koma_size_max * 2 + 2) && mov.get_player_name() == get_koma_data_ext((int)get_koma_data_ext_size() - 1)) {
			//合法手にインデックスと駒座標と末尾の-1だけで着手可能座標がない時
			if (mov.is_pass()) {
				return true;
			}
			else {
#if PRINT_ILlegal
				illegal_id = 1;
#endif
				return false;
			}
		}
	}

	if (get_player_name_from_pnboard(mov.get_from_pos_x(), mov.get_from_pos_y()) != mov.get_player_name()) {	//着手するプレイヤーが自分の駒以外を選択しているとき
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}

	if (get_koma_data_ext_size() == 0) {	//一番最初だけkoma_data_extに何も入っていないので、全探索を行う

		if (ccenable_mov_2(*this, mov) == 0) { //移動できない場所なら非合法手
#if PRINT_ILlegal
			//移動できない場所
			illegal_id = 3;
#endif
			return false;
		}
	}
	else {	//最初以降は前ターンの着手前処理でプレイヤーの着手可能場所を格納する
		bool enable_mov_flag = false;

		for (int i = 0, j = 0; i + 2 < (int)get_koma_data_ext_size();) {
			if (get_koma_data_ext(i) == -1 && mov.get_from_pos() == get_koma_data_ext(i + 1)) {	//移動させようとする駒と一致しているか
				for (j = i + 2; get_koma_data_ext(j) > -1; j++) {	//j < get_koma_data_ext_size()は起きないことが前提だが、これで不具合が起きるのは良くない
					if (mov.get_to_pos() == get_koma_data_ext(j)) {
						enable_mov_flag = true;
					}
				}
				i = j;
			}
			else {
				i++;
			}
		}

		if (!enable_mov_flag) {
#if PRINT_ILlegal
			//移動できない場所
			illegal_id = 4;
#endif
			return false;
		}

		//同じくkoma_data_ext_sizeが0でない時にしかできないuw_flagの処理
		bool enable_uw_flag = false;	//uw_flagによる

		//AIプレイ時に明らかに不要な手を打てないようにする
		if (uw_flag) {
			//koma_data_extを参照して前に1つでも動くことができるか確認する
			for (int i = 0, j = 0; i + 2 < (int)get_koma_data_ext_size() && !enable_uw_flag;) {
				if (get_koma_data_ext(i) == -1) {
					for (j = i + 2; get_koma_data_ext(j) > -1 && !enable_uw_flag; j++) {

						//get_koma_data_ext(i + 1)...from_pos
						//get_koma_data_ext(j)...to_pos
						TE kari_mov;
						kari_mov.setp(mov.get_player_name(), mov.get_koma_type(), get_koma_data_ext(i + 1), get_koma_data_ext(j), play_comand_additional_information[0]);

						if (kari_mov.get_player_name() == _1P) {
							if (kari_mov.get_to_pos_y() < kari_mov.get_from_pos_y()) {
								enable_uw_flag = true;
							}
						}
						else if (kari_mov.get_player_name() == _2P) {
							if (kari_mov.get_to_pos_x() < kari_mov.get_from_pos_x()) {
								enable_uw_flag = true;
							}
						}
						else if (kari_mov.get_player_name() == _3P) {
							if (kari_mov.get_to_pos_x() + kari_mov.get_to_pos_y() > kari_mov.get_from_pos_x() + kari_mov.get_from_pos_y()) {
								enable_uw_flag = true;
							}
						}
						else if (kari_mov.get_player_name() == _4P) {
							if (kari_mov.get_to_pos_x() > kari_mov.get_from_pos_x()) {
								enable_uw_flag = true;
							}
						}
						else if (kari_mov.get_player_name() == _5P) {
							if (kari_mov.get_to_pos_x() + kari_mov.get_to_pos_y() < kari_mov.get_from_pos_x() + kari_mov.get_from_pos_y()) {
								enable_uw_flag = true;
							}
						}
						else if (kari_mov.get_player_name() == _6P) {
							if (kari_mov.get_to_pos_y() > kari_mov.get_from_pos_y()) {
								enable_uw_flag = true;
							}
						}
					}
					i = j;
				}
				else {
					i++;
				}
			}

			//一つでも動けるなら前以外の移動は非合法手とする
			if (enable_uw_flag) {

				bool cant_back_flag = false;

				if (mov.get_player_name() == _1P) {
					if (mov.get_to_pos_y() >= mov.get_from_pos_y()) {
						cant_back_flag = true;
					}
				}
				else if (mov.get_player_name() == _2P) {
					if (mov.get_to_pos_x() >= mov.get_from_pos_x()) {
						cant_back_flag = true;
					}
				}
				else if (mov.get_player_name() == _3P) {
					if (mov.get_to_pos_x() + mov.get_to_pos_y() <= mov.get_from_pos_x() + mov.get_from_pos_y()) {
						cant_back_flag = true;
					}
				}
				else if (mov.get_player_name() == _4P) {
					if (mov.get_to_pos_x() <= mov.get_from_pos_x()) {
						cant_back_flag = true;
					}
				}
				else if (mov.get_player_name() == _5P) {
					if (mov.get_to_pos_x() + mov.get_to_pos_y() >= mov.get_from_pos_x() + mov.get_from_pos_y()) {
						cant_back_flag = true;
					}
				}
				else if (mov.get_player_name() == _6P) {
					if (mov.get_to_pos_y() <= mov.get_from_pos_y()) {
						cant_back_flag = true;
					}
				}

				if (cant_back_flag) {
#if PRINT_ILlegal
					//CPの駒が横か後ろに下がるのを阻止
					illegal_id = 5;
#endif
					return false;
				}

			}
		}
	}

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_chinesecheckers(TE mov)		//問題なければtrueを返す（着手前の座標で探索したらあかんやろがい）
{
	if (mov.is_pass()) {	//パスの時はこっちで次の合法手判定
		//次プレイヤーの着手可能を探索
		clear_koma_data_ext();
		int koma_size_max = get_koma_data_size(get_next_player(mov.get_player_name()));

		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			TE next_mov;
			next_mov.set(get_next_player(mov.get_player_name()), get_koma_type(get_next_player(mov.get_player_name()), koma_size),
				get_x(koma_size, get_next_player(mov.get_player_name())), get_y(koma_size, get_next_player(mov.get_player_name())), 0, 0, play_comand_additional_information[0]);

			ccenable_mov_1(*this, next_mov);
		}
		//set_koma_data_ext(-1);	//koma_data_extの末尾は-1とする（今後個の後ろに着手する場合のルートを格納したい）
		set_koma_data_ext(-2);

		set_koma_data_ext(get_next_player(mov.get_player_name()));
	}

	return true;
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_chinesecheckers(TE mov)		//問題なければtrueを返す（パスするとafterは行われない？）
{
	//次プレイヤーの着手可能を探索
	clear_koma_data_ext();
	int koma_size_max = get_koma_data_size(get_next_player(mov.get_player_name()));

	for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
		TE next_mov;
		next_mov.set(get_next_player(mov.get_player_name()), get_koma_type(get_next_player(mov.get_player_name()), koma_size),
			get_x(koma_size, get_next_player(mov.get_player_name())), get_y(koma_size, get_next_player(mov.get_player_name())), 0, 0, play_comand_additional_information[0]);

		ccenable_mov_1(*this, next_mov);
	}
	//set_koma_data_ext(-1);	//koma_data_extの末尾は-1とする（今後個の後ろに着手する場合のルートを格納したい）
	set_koma_data_ext(-2);

	set_koma_data_ext(get_next_player(mov.get_player_name()));

	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_chinesecheckers()
{
	int x, y;
	int cc_xdia;//x直線最大
	int cc_xsub;//x盤面の切れ端
	int cc_ydia;//x直線最大
	int cc_ysub;//x盤面の切れ端
	bool win_flag_1p = true;
	bool win_flag_2p = true;
	bool win_flag_3p = true;
	bool win_flag_4p = true;
	bool win_flag_5p = true;
	bool win_flag_6p = true;

	cc_xdia = width - int(width / 4);
	cc_xsub = width - cc_xdia;
	cc_ydia = height - int(width / 4);
	cc_ysub = height - cc_ydia;

	ed.init(get_player_num());
	Timeevaf.start(checkers_put_check_legal_exist);

	for (y = 1; y <= cc_ysub; y++) {//上の△
		for (x = (cc_xsub * 3 + 1); x > (cc_xsub * 3 + 1 - y); x--) {
			if (get_player_name_from_pnboard(x, y) != _1P) {
				win_flag_1p = false;
			}
		}
	}
	if (win_flag_1p) {
		end_id.push_back(1);
		ed.set_win_player(_1P);
	}
	Timeevaf.end(checkers_put_check_legal_exist);
	Timeevaf.start(checkers_put_check_legal_exist);
	for (x = 1; x <= cc_xsub; x++) {//左の△
		for (y = (cc_ysub * 3 + 1); y > (cc_ysub * 3 + 1 - x); y--) {
			if (get_player_name_from_pnboard(x, y) != _2P) {
				win_flag_2p = false;
			}
		}
	}
	if (win_flag_2p) {
		end_id.push_back(1);
		ed.set_win_player(_2P);
	}
	Timeevaf.end(checkers_put_check_legal_exist);

	for (x = width - cc_xsub; x >= width - cc_xsub * 2; x--) {//右の角プレイヤー3のゴール配置
		for (y = height - cc_ysub; y > height - (cc_ysub * 2) + (width - cc_xsub - x); y--) {
			if (get_player_name_from_pnboard(x, y) != _3P) {
				win_flag_3p = false;
			}
		}
	}
	if (win_flag_3p) {
		end_id.push_back(1);
		ed.set_win_player(_3P);
	}

	for (x = width; x > (cc_xsub * 3 + 1); x--) {//右の△プレイヤー4のゴール配置
		for (y = (cc_ysub + 1); y < (cc_ysub + 2 + (width - x)); y++) {
			if (get_player_name_from_pnboard(x, y) != _4P) {
				win_flag_4p = false;
			}
		}
	}
	if (win_flag_4p) {
		end_id.push_back(1);
		ed.set_win_player(_4P);
	}

	for (x = cc_xsub + 1; x <= cc_xsub * 2; x++) {//左の角プレイヤー5のゴール配置
		for (y = cc_ysub + 1; y <= (cc_ysub * 2) - (x - cc_xsub - 1); y++) {
			if (get_player_name_from_pnboard(x, y) != _5P) {
				win_flag_5p = false;
			}
		}
	}
	if (win_flag_5p) {
		end_id.push_back(1);
		ed.set_win_player(_5P);
	}

	for (y = height; y > (cc_ysub * 3 + 1); y--) {//下の△プレイヤー6のゴール配置
		for (x = (cc_xsub + 1); x < (cc_xsub + 2 + (height - y)); x++) {
			if (get_player_name_from_pnboard(x, y) != _6P) {
				win_flag_6p = false;
			}
		}
	}
	if (win_flag_6p) {
		end_id.push_back(1);
		ed.set_win_player(_6P);
	}


	ed.add_info(_1P, count_koma_type(CMEN, _1P));
	ed.add_info(_2P, count_koma_type(CMEN, _2P));
	ed.add_info(_3P, count_koma_type(CMEN, _3P));
	ed.add_info(_4P, count_koma_type(CMEN, _4P));
	ed.add_info(_5P, count_koma_type(CMEN, _5P));
	ed.add_info(_6P, count_koma_type(CMEN, _6P));

	return;
}

int RULES_and_MAKE_MOVE::get_next_player_chinesecheckers(int player_name)
{
	return next_player_cc(player_name, get_player_num());
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_chinesecheckers(int level)
{
	int value[6][2] = { { 0,0 }, { 0,0 }, { 0,0 }, { 0,0 }, { 0,0 }, { 0,0 } };	//[0]距離の評価値、[1]ジャンプ可能の評価値、[2]集まっているかの評価値
	int weight[3][2] = { { 1000, 280 },{ 1000, 140 },{ 1000, 130 } };	//level0～2の重み

	int x, y;
	int cc_xdia;//x直線最大
	int cc_xsub;//x盤面の切れ端

	cc_xdia = width - int(width / 4);
	cc_xsub = width - cc_xdia;

	int level_cc = level;
	int cc_vari = 2;	//0:ジャンプしたい、1:バランス型、2:前進重視
	if (get_player_num() <= 2) 
	{	//2人プレイ時は協力関係ではなく，動き方をかえる
		cc_vari = level_cc;
	}

	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}


	//新手法ここから

	for (int cc_player_count = 0; cc_player_count < get_player_num(); cc_player_count++) {
		int koma_size_max = get_koma_data_size(cc_player_count);
		int d_score_max = koma_size_max * width;	//正規化の為に使う距離の最大値（正確には少し違う）
		int j_score_max = koma_size_max * width;

		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {	//駒サイズの全てを参照する？
			x = get_x(koma_size, cc_player_count);
			y = get_y(koma_size, cc_player_count);

			TE value_mov;
			value_mov.set(cc_player_count, get_koma_type(cc_player_count, koma_size), x, y, 0, 0, play_comand_additional_information[0]);

			if (cc_player_count == _1P) {
				value[cc_player_count][0] += height - y + 1;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 4, 5, 2, 3);
			}
			else if (cc_player_count == _2P) {
				value[_2P][0] += width - x + 1;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 0, 2, 1, 4);
			}
			else if (cc_player_count == _3P) {
				value[_3P][0] += x + y + cc_xsub - cc_xdia;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 1, 3, 0, 5);
			}
			else if (cc_player_count == _4P) {
				value[_4P][0] += x;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 3, 5, 1, 4);
			}
			else if (cc_player_count == _5P) {
				value[_5P][0] += height + width - x - y + 2 + cc_xsub - cc_xdia;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 2, 4, 0, 5);
			}
			else if (cc_player_count == _6P) {
				value[_6P][0] += y;
				value[cc_player_count][1] += ccenable_jump_value(*this, value_mov, koma_size, 0, 1, 2, 3);
			}
		}

		value[cc_player_count][0] = (value[cc_player_count][0] * weight[cc_vari][0]) / d_score_max;
		value[cc_player_count][1] = weight[cc_vari][1] + ((value[cc_player_count][1] * weight[cc_vari][1]) / j_score_max);
	}

	int value_1P = value[_1P][0] + value[_1P][1];
	int value_2P = value[_2P][0] + value[_2P][1];
	int value_3P = value[_3P][0] + value[_3P][1];
	int value_4P = value[_4P][0] + value[_4P][1];
	int value_5P = value[_5P][0] + value[_5P][1];
	int value_6P = value[_6P][0] + value[_6P][1];

	if (get_player_num() <= 2)
	{	//2人プレイ時のみ2人零和の評価値を設定する
		//levelによる難易度調整はナシ
		ed.set_value(_1P, value_1P - value_2P);
		ed.set_value(_2P, value_2P - value_1P);

		return;
	}

	int value_ave = (value_1P + value_2P + value_3P + value_4P + value_5P + value_6P) / 6;

	if (level_cc == 0 || level_cc == 1) {
		ed.set_value(_1P, value_1P);
		ed.set_value(_2P, value_2P);
	}
	else if (level_cc == 2) {
		ed.set_value(_1P, value_1P - value_ave);
		ed.set_value(_2P, value_2P - value_ave);
	}


	if (get_player_num() >= 3) {
		if (level_cc == 0 || level_cc == 1) {
			ed.set_value(_3P, value_3P);
		}
		else if (level_cc == 2) {
			ed.set_value(_3P, value_3P - value_ave);
		}

	}

	if (get_player_num() >= 4) {
		if (level_cc == 0 || level_cc == 1) {
			ed.set_value(_4P, value_4P);
		}
		else if (level_cc == 2) {
			ed.set_value(_4P, value_4P - value_ave);
		}
	}

	if (get_player_num() >= 5) {
		if (level_cc == 0 || level_cc == 1) {
			ed.set_value(_5P, value_5P);
		}
		else if (level_cc == 2) {
			ed.set_value(_5P, value_5P - value_ave);
		}
	}

	if (get_player_num() >= 6) {
		if (level_cc == 0 || level_cc == 1) {
			ed.set_value(_6P, value_6P);
		}
		else if (level_cc == 2) {
			ed.set_value(_6P, value_6P - value_ave);
		}
	}

	return;
}