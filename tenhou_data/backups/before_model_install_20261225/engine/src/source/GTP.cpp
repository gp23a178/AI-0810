#define _CRT_SECURE_NO_WARNINGS // strncpy() の warning 抑制

#include <thread>
#include <chrono>
#include <mutex>
#include <functional>
#include <cstring>
#include "wsock.h" // windows.h より先に include する！
#include "GTP.h"
#include"TLibTimeEva.h"

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#include <io.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

// 独自のロック関数
int lock_file(FILE* fp) {
#if defined(_WIN32) || defined(_WIN64)
	HANDLE hFile = (HANDLE)_get_osfhandle(_fileno(fp));
	OVERLAPPED overlapped = { 0 };
	if (LockFileEx(hFile, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &overlapped)) {
		return 0;
	}
	return -1;
#else
	return flock(fileno(fp), LOCK_EX);
#endif
}

int unlock_file(FILE* fp) {
#if defined(_WIN32) || defined(_WIN64)
	HANDLE hFile = (HANDLE)_get_osfhandle(_fileno(fp));
	OVERLAPPED overlapped = { 0 };
	if (UnlockFileEx(hFile, 0, MAXDWORD, MAXDWORD, &overlapped)) {
		return 0;
	}
	return -1;
#else
	return flock(fileno(fp), LOCK_UN);
#endif
}

int num_invalid_comand = 0;
#define MAX_IC 10
#define DUMP_LOG 1   // GTPコマンドによる対戦結果を log.csv に出力(オープンキャンパス用)

#if DUMP_LOG
bool dl_finish_flag = true; //終局したかどうか
#endif

#if IIG_MODE
extern float* nn_data_in;
#endif

//#include<direct.h>

std::mutex mtx; //グローバルミューテックス

vector<vector<int>> value_masu_seed_1P; // othello 先手重み最適化
vector<vector<int>> value_masu_seed_2P; // othello 後手重み最適化

extern std::wstring convert_to_wstring(const std::string& str);

bool verbose_flag = true; // -n で falsee
bool gui_flag = true; // -c で false
bool tcp_flag = true; // -s / -c で false
bool arena_flag = false; // -a で true(aを指定すると他の4つのフラグは無条件で false になる)
bool tutorial_flag = true; // -n で false
bool tutorial_reset_flag = true; // GUI で retry したときに true
bool next_round_flag = false;    // maxround でなければ tscoreをリセットしない
std::string tutorial_dir[3] = { "../../tutorial","../tutorial","./tutorial" };

// arena 用
int mov_num = 0; // arena 以外でも使用
int genmov_num;
int total_leaf;
double total_dResult;

char sockp_buf[DATA_TRAFFIC];
char sockr_buf[DATA_MAXGTP];

int port_id = 10081;
#ifdef __GNUC__
int sockfd;
int* sockp0 = &sockfd;
int client_sockfd;
int* sockp = &client_sockfd;
#else
SOCKET sockp0;
SOCKET sockp;
#endif

// assist 用
vector<int> assist_in;

bool is_numeric_char_only(const std::string& s) { // string の文字が全て 0-9 のとき true
	return !s.empty() && std::all_of(s.begin(), s.end(), ::isdigit);
}

void check_count(int count, int ideal_count) {
	if (count != ideal_count)
		fprintf(stderr, "Error:StringBoard %d != %d\n", count, ideal_count);
}


vector<int> random_change(int width, vector<vector<int>>& value_masu_seed) {
	//seteclt prev

	vector<int> target;

	std::random_device get_rand_dev;
	std::mt19937_64 get_rand_mt(get_rand_dev());
	std::uniform_int_distribution<int> dist_1(0, (int)value_masu_seed.size() - 1);    //1次元目の乱数(どの世代を使うか)
	std::uniform_int_distribution<int> dist_2(0, (int)value_masu_seed[0].size() - 1); //2次元目の乱数(どの値を使うか)
	std::uniform_int_distribution<int> abs5(1, 5); //増減値の決定

	int d1 = dist_1(get_rand_dev);
	int d2a = dist_2(get_rand_dev);
	int inc = abs5(get_rand_dev);
	int d2b;
	while (true) {
		d2b = dist_2(get_rand_dev);
		if (d2a != d2b) // 同一の値でないことをチェック
			break;
	}

	target = value_masu_seed[d1];

	/*
	std::cerr << "b ";
	for (int v : target) {
		std::cerr << v << " ";
	}
	std::cerr << "\n";
	*/

	if (d2a < width / 2 && d2b >= width / 2) {
		target[d2a] += 2 * inc;
		target[d2b] -= inc;
	}
	else if (d2a >= width / 2 && d2b < width / 2) {
		target[d2a] += inc;
		target[d2b] -= 2 * inc;
	}
	else {
		target[d2a] += inc;
		target[d2b] -= inc;
	}
	/*
	std::cerr << "a ";
	for (int v : target) {
		std::cerr << v << " ";
	}
	std::cerr << "\n";
	*/
	return target;
}

void Print_illegal_mov(AI& ai, TE& mov, int arena_player_name = -1) {
	FILE* fp;
	char fn[64];
	if(arena_player_name == -1)
		snprintf(fn, sizeof(fn), "illegal_mov.txt");
	else
		snprintf(fn, sizeof(fn), "illegal_mov_p%d.txt", arena_player_name + 1);
#ifdef __GNUC__
	if ((fp = fopen(fn, "a")) == NULL) {
#else				
	if ((fopen_s(&fp, fn, "a")) != 0) {
#endif
		fprintf(stderr, "Error: %s can not oepn\n", fn);
		exit(-1);
	}
	//std::wstring w_player_name = convert_to_wstring(players_name[mov.get_player_name()]);
	if(arena_player_name == -1)
		ai.Print_Board(0, fp);
	else
		ai.Past_Print_Board(10, fp);
	fprintf(fp, "\n player = %s", players_name[mov.get_player_name()].c_str());
	if (mov.is_pass())
		fprintf(fp, "pass\n\n");
	else
		fprintf(fp, "\n koma_type = %d\n 着手座標 (%d, %d)=>(%d, %d) %c\n　　　↓\n\n",
		mov.get_koma_type(), mov.get_from_pos_x(), mov.get_from_pos_y(), mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_additional_info());
	fprintf(fp, "Warning_0917: Illegal mov IL(%d) %d %d\n\n", ai.illegal_id, mov.get_player_name(), mov.get_koma_type());
	fclose(fp);
}


bool play_game(AI &ai, int tid, int max_tnum, const PD_in& pdi, PD_out& pdo, PD_sout& pdso, int first_move_player_name, int game_count, int verbose_level, bool opt_flag = false)
{
	TE mov;
	int player_name = first_move_player_name;

	int max_game_num = game_count / max_tnum;
	if (tid < (game_count % max_tnum))
		max_game_num++;
	int game_num = 0;

	//std::fprintf(stderr, "verbose_level=%d, opt_flag=%s\n", verbose_level, (opt_flag) ? "true" : "false");

	while (true) {
		ai.m_masu_idx = player_name; // othello用(探索中は固定)

		ai.set_AI_parameter(pdi.level[player_name], pdi.depth[player_name], pdi.AI_select[player_name],
			pdi.ordering[player_name], pdi.ordering_depth[player_name]);
		ai.m_po_thread_num = pdi.po_thread_num[player_name];
		if (ai.m_po_thread_num < 1) {
			ai.m_po_thread_num = 1;
		}
		ai.dump_flag = false;
		mov = ai.ComputerAI_ab(player_name,pdi.uw_enable[player_name]);
		ai.dump_flag = true;
		pdo.elapsed_time[player_name] += ai.dResult;
		pdo.TE_count[player_name]++;
		pdo.leaf_count[player_name] += ai.leaf;

		if (ai.check_put_TE(mov))
		{
			if (verbose_level > 1) {
				ai.print_TE(mov);
				ai.Print_Board(0);
				ai.print_koma_data_ext();
				fprintf(stderr, "next_player=%dP\n", ai.pn_to_disppn(ai.get_next_player(mov.get_player_name())));
			}

			if (mov.is_pass()) {
				pdo.pass_count[mov.get_player_name()]++;
			}

			//---------------勝敗判定表示----------------
			ai.check_game_end(2); // othello で通常の勝敗判定を行うために2を渡す

			int mov_count = 0;
			for (int pn = _1P; pn < ai.get_player_num(); pn++) {
				mov_count += pdo.TE_count[pn];
			}

			if (ai.ed.is_end()) //playgame
			{
				mtx.lock();
				//std::fprintf(stderr, "%d回戦 終局(%d) ", game_num*max_tnum+tid+1, ai.end_id);

				if (ai.ed.is_draw())
				{
					if (verbose_level > 0) {
						std::fprintf(stderr, "e");
						//ai.Print_Board(0);
					}
					pdso.count_draw[0]++;
				}
				else
				{
					if (verbose_level > 0)
						std::fprintf(stderr, "%d", ai.ed.get_win_player()+1);
					pdso.count_win[ai.ed.get_win_player()]++;
				}

				for (int p = _1P; p < ai.get_player_num(); p++) {
					pdso.all_pass_count[p] += pdo.pass_count[p];
					pdso.all_pass_count[p] += pdo.pass_count[p];
					pdso.TE_all_count[p] += pdo.TE_count[p];
					pdso.leaf_all_count[p] += pdo.leaf_count[p];
					pdso.all_elapsed_time[p] += pdo.elapsed_time[p];
				}
				mtx.unlock();

				if (verbose_level > 1) {
					std::fprintf(stderr, "パスした回数 1P：%d回　2P：%d回\n合計ターン数：%d回\n\n", pdo.pass_count[_1P], pdo.pass_count[_2P], pdo.TE_count[_1P] + pdo.TE_count[_2P]);
					std::fprintf(stderr, "平均思考時間 1P：%.2f秒　2P：%.2f秒\n合計思考平均時間：%.2f秒\n\n", pdo.elapsed_time[_1P] / (double)pdo.TE_count[_1P], pdo.elapsed_time[_2P] / (double)pdo.TE_count[_2P], (pdo.elapsed_time[_1P] + pdo.elapsed_time[_2P]) / (double)(pdo.TE_count[_1P] + pdo.TE_count[_2P]));
					std::fprintf(stderr, "平均評価数 1P：%.2f　2P：%.2f\n\n", pdo.leaf_count[_1P] / (double)pdo.TE_count[_1P], pdo.leaf_count[_2P] / (double)pdo.TE_count[_2P]);
				}
				player_name = first_move_player_name;

				for (int p = _1P; p < ai.get_player_num(); p++) {
					pdo.pass_count[p] = 0;
					pdo.leaf_count[p] = 0;
					pdo.TE_count[p] = 0;
					pdo.elapsed_time[p] = 0;
				}
				if(opt_flag)
					ai.reset_Board(ai.m_level, SD_OPT);
				else
					ai.reset_Board(ai.m_level);
				if (verbose_level > 1) {
					std::fprintf(stderr, "\nボードを初期化しました\n\n");
					ai.Print_Board(0);
					ai.print_koma_data_ext();
				}
				game_num ++;
				if(game_num >= max_game_num)
					return true;
			}
			else {
				if (mov_count > pdi.max_mov_count) { // 手数が多い場合は引き分けとして強制終了
					ai.ed.set_draw();
				}
				player_name = ai.get_next_player(player_name);
			}
		}
		else
		{
			if (mov.is_pass())
			{
				std::fprintf(stderr, "\nエラー(%d)：AIがパスできないのにパスを選択しました player=%d\n", ai.illegal_id, mov.get_player_name());
			}
			else if ( is_tm(mov.get_from_pos()) )
				std::fprintf(stderr, "\n player_number=%d\n koma_type = %d\n 着手座標 (手持ち)=>(%d, %d)\n\n", mov.get_player_name(), mov.get_koma_type(), mov.get_to_pos_x(), mov.get_to_pos_y());
			else
				std::fprintf(stderr, "\n player_number=%d\n koma_type = %d\n 着手座標 (%d, %d)=>(%d, %d)\n\n", mov.get_player_name(), mov.get_koma_type(), mov.get_from_pos_x(), mov.get_from_pos_y(), mov.get_to_pos_x(), mov.get_to_pos_y());
			std::fprintf(stderr, "\nエラー(%d)：置かれてはいけない場所に置かれましたErrorCodeを確認し修正してください\n", ai.illegal_id);
			ai.Print_Board(0);
			Print_illegal_mov(ai, mov);

			//koma_data_print();
			return false;
		}
	}

}


struct pg_result {
	int f1P_w, f1P_l, f1P_e; //1P視点での勝敗
	int f2P_w, f2P_l, f2P_e; //1P視点での勝敗
	double win_rate;
};

void clear_pgr(pg_result& pgr) {
	pgr.f1P_w = 0;
	pgr.f1P_l = 0;
	pgr.f1P_e = 0;
	pgr.f2P_w = 0;
	pgr.f2P_l = 0;
	pgr.f2P_e = 0;
	pgr.win_rate = 0.0;
}

void play_games(AI* pai, int max_tnum, const PD_in& pdi, PD_out* ppdo, PD_sout& pdso, int first_move_player_name, int game_count, int verbose_level, bool opt_flag = false)
{
// g++ の thread は別途コーディングする必要あり
#ifdef __GNUC__
	fprintf(stderr, "play_games() not suport g++ thread\n");
	exit(1);
#else
	std::vector<std::thread> threads;

	for (int pn = 0; pn < pai[0].get_player_num(); pn++) {
		pdso.leaf_all_count[pn] = 0;
		pdso.TE_all_count[pn] = 0;
		pdso.all_pass_count[pn] = 0;
		pdso.all_elapsed_time[pn] = 0.0;
		pdso.count_win[pn] = 0;
		pdso.count_draw[0] = 0; // このパラメータは配列ではない
	}

	for (int i = 0; i < max_tnum; i++) {
		threads.emplace_back(play_game, std::ref(pai[i]), i, max_tnum, std::ref(pdi), std::ref(ppdo[i]), std::ref(pdso), first_move_player_name, game_count, verbose_level, opt_flag);
	}
	for (std::thread& t : threads) {
		t.join();
	}
#endif
}

int put_data(char* buf, int data) {

	int count = 0;

	if (data < 0) {
		buf[count++] = '-';
		data = abs(data);
	}
	if (data > ('~' - '0')) {
		data -= ('~' - '0');
		int hw = 0;
		int data_tmp = data;
		while (true) {
			if (data_tmp != 0) {
				hw++;
				data_tmp >>= 3;
			}
			else {
				hw--;
				break;
			}
		}
		//fprintf(stderr, "EXTCODING(%d):", idx);
		for (; hw >= 0; hw--) {
			buf[count++] = '!' + ((data >> (hw * 3)) & 0x7); // '!'～'(' で 3bitずつ符号化
			//fprintf(stderr, "%c", buf[count-1]);
		}
		//fprintf(stderr, "\n");
		buf[count++] = '~';
	}
	else {
		buf[count++] = '0' + data;
	}
	return count;
}

//プロセス間通信用のボードデータを出力

int GTP::String_Board(char* buf, int size, int state, bool cand_flag, bool game_end_audio, TE* mov, int gtpcom, int leaf, double etime)
{
	int count = 0;

	for (int i = 0; i < size; i++)
	{
		buf[i] = '\0';
	}
	count = 0;

	// 拡張用の情報を入れる
	for (int i = 0; i < B_EXTEND_NUM; i++) {
		buf[count] = '.';
		count++;
	}
	buf[B_EXTEND_ST] = ' ' + B_EXTEND_NUM; //冒頭に拡張用データ数を入れて GUI で把握する

	if (state == SB_ILLEGAL) {
		buf[B_ILLEGAL_IDX] = '-'; //非合法手
	}
	else {
		buf[B_ILLEGAL_IDX] = '0' + state;
	}

	//check_game_end(m_level);
	check_game_end(2); // othello用に2を設定
	if (ed.is_end()) { //String_Board()
		if (ed.get_win_player() < get_player_num()) {
			buf[B_END_IDX] = '0'+ ed.get_win_player();
		}
		else if (ed.is_draw()) {
			buf[B_END_IDX] = 'e';
		}
	}

	buf[B_MAX_ROUND] = '0' + get_max_round();
	buf[B_ROUND] = '0' + get_round();
	buf[B_MAX_PHASE] = '0' + get_max_phase();
	buf[B_PHASE] = '0' + get_phase();

	if (game_select == GM_OTHELLO) // pass表示のためOTHELLOでのみ使用
	{
		buf[B_1P_CANMOV_IDX] = '0' + check_legal_exist(_1P, false); //パスは除く
		buf[B_2P_CANMOV_IDX] = '0' + check_legal_exist(_2P, false); //パスは除く
	}
	else {
		buf[B_1P_CANMOV_IDX] = '0';
		buf[B_2P_CANMOV_IDX] = '0';
	}

	if (mov != NULL) {
		buf[B_PLAYER_NAME] = '0'+ mov->get_player_name();
		buf[B_KOMA_TYPE] = mov->get_koma_type() + '@';

		if ( is_tm(mov->get_from_pos()) )
		{
			buf[B_FROM_X] = '*';
			buf[B_FROM_Y] = '*';
		}
		else
		{
			buf[B_FROM_X] = mov->get_from_pos_x() + '@';
			buf[B_FROM_Y] = mov->get_from_pos_y() + '@';
		}
		if (!cand_flag) { // cand の場合 last_mv を更新しないように
			if (mov->is_pass())
			{
				buf[B_TO_X] = '+';
				buf[B_TO_Y] = '+';
			}
			else {
				buf[B_TO_X] = mov->get_to_pos_x() + '@';
				buf[B_TO_Y] = mov->get_to_pos_y() + '@';
			}
		}
		//if (mov->get_additional_info() == NULL)
		//	buf[B_AINFO] = ' ';
		//else
			buf[B_AINFO] = mov->get_additional_info();
	}

	buf[B_GTPCOM] = '0' + gtpcom;
	buf[B_PLAYER_NUM] = '0' + get_player_num();
	if (mov != NULL) {
		if(cand_flag)
			buf[B_NEXT_PLAYER] = '0' + mov->get_player_name(); // cand コマンドの場合は未着手なので次プレイヤはそのまま
		else
			buf[B_NEXT_PLAYER] = '0' + get_next_player(mov->get_player_name());
		fprintf(stderr, "send next_player=%dP %c\n", pn_to_disppn(get_next_player(mov->get_player_name())), buf[B_NEXT_PLAYER]);
	}
	else {
		if(gtpcom == GC_CLBD)
			buf[B_NEXT_PLAYER] = '0' + first_move_player_name;
		else
			buf[B_NEXT_PLAYER] = '.';
		fprintf(stderr, "send next_player=%c\n", buf[B_NEXT_PLAYER]);
	}
	buf[B_NEXT_PLAYER + 1] = '/'; //区切り文字

	int max_num = 1;
	for (int i = 0; i < B_DIGITNUM; i++) {
		max_num *= 10;
	}
	max_num--; // 99999
	if (leaf > max_num)
		leaf = max_num;
	for (int i = B_DIGITNUM - 1; i >= 0; i--) {
		buf[B_NUMLEAF + i] = '0' + (leaf % 10);
		leaf /= 10;
	}

	buf[B_NUMLEAF + B_DIGITNUM] = '/'; //区切り文字

	int etime_i = (int)(etime * 1000.0);
	if (etime_i > max_num)
		etime_i = max_num;
	for (int i = B_DIGITNUM - 1; i >= 0; i--) {
		buf[B_ELASPTIME + i] = '0' + (etime_i % 10);
		etime_i /= 10;
	}

	buf[B_EXTEND_NUM - 1] = '/'; // 区切りの視覚化
	check_count(count, B_EXTEND_NUM);

	for (int pn = _1P; pn < get_player_num(); pn++) {
		count += put_data(&buf[count], get_tscore(pn));
	}

	for (int pn = _1P; pn < get_player_num(); pn++) {
		count += put_data(&buf[count], ed.get_info(pn));
	}
	buf[count++] = '/'; //区切りの視覚化

	//盤面の情報を入れる
	for (int y = 1; y <= height; y++)
	{
		for (int x = 1; x <= width; x++)
		{
			if (get_koma_type_from_board(xy_to_pos(x, y)) != EMPTY)
			{
				buf[count] = get_koma_type_from_board(xy_to_pos(x, y)) + '@';
			}
			else
			{
				buf[count] = '.';
			}
			count++;
		}
	}
	buf[count++] = '/'; //区切りの視覚化
	//check_count(count, B_EXTEND_NUM + (width * height + 1));

	//盤面の駒の持ち主の情報を入れる
	for (int y = 1; y <= height; y++)
	{
		for (int x = 1; x <= width; x++)
		{
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) != EMPTY)
			{
				buf[count] = get_player_name_from_pnboard(xy_to_pos(x, y)) + '1';
			}
			else
			{
				buf[count] = '.';
			}
			count++;
		}
	}
	buf[count++] = '/'; //区切りの視覚化
	//check_count(count, B_EXTEND_NUM + 2 * (width * height + 1));

	//駒を打てるマスの情報を入れる。candコマンド用
	reset_legal_board();
	if (cand_flag) {
		if (mov == NULL) {
			fprintf(stderr, "Error: cand mov is NULL\n");
			/*
			mov = new TE;
			mov->set_player_name(_1P);
			mov->set_from_pos(KOMA_TEMOCHI);
			mov->set_koma_type(1);
			*/
		}
		set_legal_board(*mov);
	}

	for (int y = 1; y <= height; y++)
	{
		for (int x = 1; x <= width; x++)
		{
			buf[count] = legal_board[xy_to_pos(x, y)];
			//if (legal_board[GET_POINT(x, y)] == '@') {
			//	fprintf(stderr, "(%d %d)", x,y);
			//}
			count++;
		}
	}
	buf[count++] = '/'; //区切りの視覚化
	//check_count(count, B_EXTEND_NUM + 3 * (width * height + 1));

	//手持ち情報をbuf[]に入れる (board_usage_flag == false なら koma_type)
	buf[count++] = '0' + get_max_player_num();
	for (int player_name = 0; player_name < get_max_player_num(); player_name++) {
		int max_num = 0;
		for (int pn = 0; pn < get_max_player_num(); pn++)
			max_num += get_koma_data_size(pn);


		// 全プレイヤーのデータサイズが0なら、このプレイヤーの処理はスキップ（あるいは空データ用の文字だけ書き込む）
		if (max_num == 0) {
			buf[count++] = '0'; // データの個数 0 を表す文字
			buf[count++] = '.'; // 空を表す終端文字
			continue;
		}

		int* km_data = new int[max_num];

		for (int i = 0; i < max_num; i++)
		{
			km_data[i] = EMPTY;
		}
		int max_i = 0;
		if (board_usage_flag) {
			if (player_name < get_player_num()) {
				for (int i = 0; i < get_koma_data_size(player_name); i++)
				{
					if ( is_tm(get_pos(i, player_name)) )
					{
						km_data[max_i] = get_koma_type(player_name, i);
						max_i++;
					}
				}
			}
			else {
				fprintf(stderr, "illegal koma_data access(%d %d)\n", player_name, get_player_num());
			}
		}
		else
		{
			if (player_name < get_max_player_num()) {
				if(game_select == GM_MAHJONG && player_name >= FURO_1P){
					for (int i = 0; i < get_koma_data_size(player_name); i++)
					{
						km_data[max_i] = get_koma_type(player_name, i) & 0x3f; // koma_type
						max_i++;
						km_data[max_i] = get_koma_type(player_name, i) >> 6; // status
						max_i++;
					}
				}
				else {
					for (int i = 0; i < get_koma_data_size(player_name); i++)
					{
						km_data[max_i] = get_koma_type(player_name, i) & 0x3f;
						max_i++;
					}
				}
			}
			else if (player_name < get_max_player_num()) {
				for (int i = 0; i < get_koma_data_size(player_name); i++)
				{
					km_data[max_i] = get_koma_type(player_name, i) & 0x3f; //麻雀でGUIが安定するまでの暫定措置
					max_i++;
				}
			}
			else {
				fprintf(stderr, "illegal koma_data access(%d %d)\n", player_name, get_max_player_num());
			}
		}

		int res_i = max_i;
		while (res_i > '~' - '0') { //=78
			buf[count++] = '+';
			res_i -= ('~' - '0');
		}
		buf[count++] = '0' + res_i;

		for (int i = 0; i < max_i; i++)
		{
			if (km_data[i] != EMPTY)
			{
				buf[count++] = km_data[i] + '@';
			}
			else
			{
				break;
			}
		}
		buf[count++] = '.';

		delete[] km_data;
	}
	buf[count++] = '/'; //区切りの視覚化

	// data_ext を buf[] に入れる
	buf[count++] = '0' + (char)get_koma_data_ext_size();
	for (int idx = 0; idx < (int)get_koma_data_ext_size(); idx++) {
		count += put_data(&buf[count], get_koma_data_ext(idx));
	}

	if(!tutorial_flag)
		buf[count++] = 'E'; // last char
	else if (tutorial_flag) {
		buf[count++] = 'T'; // tutorial message

		if (!tuto.tms.empty()) {
			// 末尾要素への参照を取得
			const auto& first_tms = tuto.tms.front();

			if (verbose_flag) {
#if defined(_WIN32) || defined(_WIN64)
				// Windowsの場合のみ、コードページをUTF-8（65001）に変える
				UINT old_cp = GetConsoleOutputCP();
				SetConsoleOutputCP(65001);
#endif
				fprintf(stderr, "tutorial message = %s\n", first_tms.msg.c_str());
#if defined(_WIN32) || defined(_WIN64)
				SetConsoleOutputCP(old_cp);         // 元の設定に戻す（推奨）
#endif
			}

			count += put_data(&buf[count], first_tms.fontsize);
			count += put_data(&buf[count], (first_tms.fontcolor >> 24) & 0xff);
			count += put_data(&buf[count], (first_tms.fontcolor >> 16) & 0xff);
			count += put_data(&buf[count], (first_tms.fontcolor >> 8) & 0xff);
			count += put_data(&buf[count], (first_tms.fontcolor >> 0) & 0xff);
			count += put_data(&buf[count], (first_tms.backcolor >> 24) & 0xff);
			count += put_data(&buf[count], (first_tms.backcolor >> 16) & 0xff);
			count += put_data(&buf[count], (first_tms.backcolor >> 8) & 0xff);
			count += put_data(&buf[count], (first_tms.backcolor >> 0) & 0xff);
			count += put_data(&buf[count], first_tms.pos_x);
			count += put_data(&buf[count], first_tms.pos_y);
			count += put_data(&buf[count], first_tms.width);
			count += put_data(&buf[count], first_tms.height);

			buf[count++] = 'M'; // message

			int msg_nbytes = (int)first_tms.msg.length();
			if (verbose_flag) {
				fprintf(stderr, "msg = %d\n", msg_nbytes);
			}

			// memcpy に差し替え
			std::memcpy(&buf[count], first_tms.msg.c_str(), msg_nbytes);
			count += msg_nbytes;

			buf[count++] = '\x03'; // 区切り文字
			tuto.tms.erase(tuto.tms.begin());

			//current_scenario++;
		}

		buf[count++] = 'E'; // last char
	}

	return count;
}

int additional_degit_num(int num)
{
	int shift_num = 0;
	while (num >= 10) {
		shift_num++;
		num /= 10;
	}
	return shift_num;
}

void skip_space(char*& str) {
	while (true) {
		if (*str == '\0' || *str == '\r' || *str == '\n')
			break;
		else if (*str == ' ' || *str == '\t')
			str++;
		else
			break;
	}
}

string get_word(char*& str) {
	string result;

	skip_space(str);
	while (true) {
		if (*str == '\0' || *str == '\r' || *str == '\n' || *str == ' ' || *str == '\t')
			break;
		else
			result += std::tolower(*(str++));
	}
	return result;
}


string get_word_sb_fc(char*& str, int num) { //固定文字数
	string result;

	skip_space(str);
	for(int i=0; i<num; i++) {
		if (*str == '\0' || *str == '\r' || *str == '\n' || *str == ' ' || *str == '\t')
			break;
		else
			result += *(str++);
	}
	return result;
}

string get_word_sb_km(char*& str) { //次が x_char なので A-Z で止める
	string result;

	skip_space(str);
	while (true) {
		if (*str == '\0' || *str == '\r' || *str == '\n' || *str == ' ' || *str == '\t')
			break;
		else if (*str >= 'A' && *str <= 'Z') // x_char
			break;
		else
			result += std::tolower(*(str++));
	}
	return result;
}

string get_word_sb_yc(char*& str, int game_select=0) { // 0-9以外は止める
	string result;

	skip_space(str);
	while (true) {
		if (*str == '\0' || *str == '\r' || *str == '\n' || *str == ' ' || *str == '\t')
			break;
		else if (*str >= '0' && *str <= '9') { // x_char
			result += *(str++);
			if (game_select == GM_NOCCA_NOCCA) // NOCCA_NOCCAは koma_type が数字始まりのため y は1桁に制限する
				break;
		}
		else if (*str == 'M') // TM
			result += *(str++);
		else
			break;
	}
	return result;
}

static bool check_number(const string& str) {

	if (str[0] >= '0' && str[0] <= '9')
		return true;
	else
		return false;
}


int get_player_name(char*& str) {
	int player_name;
	string cmd_pn = get_word(str);
	if (cmd_pn == "1p")
		player_name = _1P;
	else if (cmd_pn == "2p")
		player_name = _2P;
	else if (cmd_pn == "3p")
		player_name = _3P;
	else if (cmd_pn == "4p")
		player_name = _4P;
	else if (cmd_pn == "5p")
		player_name = _5P;
	else if (cmd_pn == "6p")
		player_name = _6P;
	else
		player_name = EMPTY;
	return player_name;
}

void get_gtp_file_name(char* fname, const GTP &gtp, int player_name) {
	fname[0] = '\0';
	strcat(fname, gtp.arena_dir);
	size_t len = strlen(fname);
	fname[len] = '/';
	fname[len + 1] = '\0'; // 忘れずにNULL終端する
	strcat(fname, "gtp_");
	char p = '1' + player_name;
	len = strlen(fname);
	fname[len] = p;
	fname[len + 1] = '\0'; // 忘れずにNULL終端する
	strcat(fname, "p.txt");
}

void GTP::Display_End() {
//	check_game_end(m_level);
	check_game_end(2); // othello 用に2を指定
	if (ed.is_end()) // Display_End()
	{
		change_tscore();
		inc_round(); // 現状は play と genmove の !arena 時
		std::fprintf(stderr, "End(");
		if(end_id.size()==0)
			std::fprintf(stderr, "%d", -1);
		else
		{
			bool first_flag = true;
			for (int id : end_id) {
				if (!first_flag) {
					std::fprintf(stderr, " ");
				}
				first_flag = false;
				std::fprintf(stderr, "%d", id);
			}
		}
		std::fprintf(stderr, ") ");
		if (ed.get_win_player() < get_player_num())
		{
			std::fprintf(stderr, "%s_Win!\n", players_name[ed.get_win_player()].c_str());
		}
		else if (ed.is_draw())
		{
			std::fprintf(stderr, "Draw!\n");
		}
#if DUMP_LOG
		FILE* fp;
		if ((fp = fopen("log.csv", "a")) == NULL) {
			std::fprintf(stderr, "log.csv can not open\n");
		}
		fprintf(fp, ",%d,%d\n", mov_num, ed.get_win_player());
		dl_finish_flag = true;
		fclose(fp);
#endif
	}
}

void GTP::Send_gui(const int& state, const bool& cand_flag, const bool& game_end_audio, TE* mov, const int& gtpcom, const int& leaf, const double& etime) {
	if (gui_flag) {
		int length;
		length = String_Board(sockp_buf, sizeof(sockp_buf), state, cand_flag, game_end_audio, mov, gtpcom, leaf, etime);

		if (verbose_flag) {
//			check_game_end(m_level);
			check_game_end(2);
			if (ed.is_end()) { // Send_gui()
				Output_Data("= 終局(");
				if (end_id.size() == 0)
					Output_Data("%d", -1);
				else
				{
					bool first_flag = true;
					if (!first_flag) {
						Output_Data(" ");
					}
					first_flag = false;
					for (int id : end_id) {
						Output_Data("%d", id);
					}
				}
				Output_Data(")\n\n");
			}
		}

		if (tcp_flag) {
			socket_send(sockp, sockp_buf, length);
		}
		else {
			Output_Data(sockp_buf);//forGUI
			Output_Data("\n");//forGUI
		}
	}
}

void GTP::Send_assist_gui() {
	if (gui_flag) {
		sockp_buf[0] = ' '; // string_board と区別するため先頭は space
		//for (int idx = 0; idx < B_ASSIST_NUM; idx++) {
		//	sockp_buf[B_ASSISTPARAM0 + idx] = assist_param[idx] + '!';
		//}

		int count = 0;

		for (int idx = 0; idx < B_ASSIST_NUM; idx++) {
			int data = assist_param[idx];
			//fprintf(stderr, "ap[%d]=%d\n", idx, data);
			if (data < 0) {
				sockp_buf[B_ASSISTPARAM0 + count++] = '-';
				data = abs(data);
			}
			if (data > ('~' - '0')) {
				data -= ('~' - '0');
				int hw = 0;
				int data_tmp = data;
				while (true) {
					if (data_tmp != 0) {
						hw++;
						data_tmp >>= 3;
					}
					else {
						hw--;
						break;
					}
				}
				//fprintf(stderr, "EXTCODING(%d):", idx);
				for (; hw >= 0; hw--) {
					sockp_buf[B_ASSISTPARAM0 + count++] = '!' + ((data >> (hw * 3)) & 0x7); // '!'～'(' で 3bitずつ符号化
					//fprintf(stderr, "%c", buf[count-1]);
				}
				//fprintf(stderr, "\n");
				sockp_buf[B_ASSISTPARAM0 + count++] = '~';
			}
			else {
				sockp_buf[B_ASSISTPARAM0 + count++] = '0' + data;
			}
		}
		sockp_buf[B_ASSISTPARAM0 + count++] = 'E'; // last char


		if (tcp_flag) {
			socket_send(sockp, sockp_buf, B_ASSISTPARAM0 + count);
		}
		else {
			Output_Data(sockp_buf);//forGUI
			Output_Data("\n");//forGUI
		}
	}
}

bool GTP::Reset_Gtp() {
	if (tcp_flag) {
#ifdef __GNUC__
		socket_close(sockp0, sockp);
		std::fprintf(stderr, "socket close\n");
#else
		socket_close(sockp);
#endif
	}
	return true;
}

bool GTP::Set_Gtp()
{
	setvbuf(stdout, NULL, _IONBF, 0);
	setvbuf(stderr, NULL, _IONBF, 0);// stderrに書くとGoGuiに表示される。

	num_invalid_comand = 0; // 10回不正なコマンドがあればLoop_GTP終了

	set_AI_parameter(DEF_AI_LEVEL, DEF_SEARCH_DEPTH, DEF_AI_SELECT, DEF_MOVE_ORDRING, DEF_MOVE_ORDRING_DEPTH);
	reset_Board(2);

	if (verbose_flag) {
		Print_Board(0);
		//Print_Board(1);
	}

	if (tcp_flag) {
		std::fprintf(stderr, "通信モード\n\n");
		std::fprintf(stderr, "please wait...\n");
	}
	else {

		if (verbose_flag) {
			std::fprintf(stderr, "STDIOモード\n\n");
		}

	}

	if (tcp_flag) {
#ifdef __GNUC__
		if (socket_init(port_id, sockp0, sockp) == 1) {
			socket_init(port_id, sockp0, sockp);
		}
#else
		socket_init(port_id, sockp0, sockp, sockp_buf, sizeof(sockp_buf));
#endif
	}

	return true;
}
bool GTP::Loop_Gtp()
{
	char* str;
	std::string watched_observation;
	// stdoutをバッファリングしないように。GTPで通信に失敗するので。
	// GTP以外ではできるだけ出力をしないこと　場合によってめっちゃ遅くなる

	if (verbose_flag) {
		std::fprintf(stderr, "ようこそ! \nコマンド入力で遊べます\n\n");
	}

	/*
	char gtp_buffer[100];
	strcpy(gtp_buffer, "clear_board gm 11 pn 4 fp 2");
	Move_Gtp(gtp_buffer);
	strcpy(gtp_buffer, "setboard");
	Move_Gtp(gtp_buffer);
	strcpy(gtp_buffer, "play 3p ty");
	Move_Gtp(gtp_buffer);
	strcpy(gtp_buffer, "play 1p pass");
	Move_Gtp(gtp_buffer);
	*/

	/*char gtp_buffer[100];
	strcpy(gtp_buffer, "clear_board 9");
	Move_Gtp(gtp_buffer);
	strcpy(gtp_buffer, "assist 1p 1");
	Move_Gtp(gtp_buffer);*/


	/*
	char gtp_buffer[100];
	strcpy(gtp_buffer, "clear_board gm 9 pn 4");
	Move_Gtp(gtp_buffer);
	strcpy(gtp_buffer, "debug_ai 1p 1 ai 2 2 lv 2 2 dp 20 20 mo 0 0 t 1");
	Move_Gtp(gtp_buffer);
	*/

	while (true)
	{
		//データを待つ
		if (tcp_flag) {
			for (int i = 0; i < (int)sizeof(sockr_buf); i++) {
				sockr_buf[i] = '\0';
			}
			socket_recv(sockp, sockr_buf, sizeof(sockr_buf));
			str = sockr_buf;
		}
		else {
			str = Input_Data();
		}
		if (gui_flag && !tcp_flag) {
			if (str != NULL)
			{
				Move_Gtp(str);
			}
			else {
/*
#ifdef __GNUC__
				usleep(30 * 1000);
#else
				Sleep(30);
#endif
*/
				std::this_thread::sleep_for(std::chrono::milliseconds(30));
			}
		}
		else {
			if (str == NULL)
			{
				break;
			}
			//置くらっれたGTPコマンドを処理
			if (!Move_Gtp(str))
			{
				break;
			}
			if (mahjong_watch_observer >= 0) {
				const std::string observation = mahjong_public_observation(mahjong_watch_observer);
				if (observation != watched_observation) {
					watched_observation = observation;
					if (!observation.empty()) {
						Output_Data("%s\n", observation.c_str());
						std::fflush(stdout);
					}
				}
			}
		}
	}
	return true;
}

int get_max_mov_count(GTP& gtp)
{
	int total_koma_count = 0;
	int result;
	for (int player = _1P; player < gtp.get_max_player_num(); player++) {
		total_koma_count += gtp.get_koma_data_size((PlayerName)player);
	}
	result = (gtp.board_usage_flag ? (gtp.width * gtp.height * 2) : total_koma_count * 2);
	if (gtp.game_select == GM_Millionaire)
		result = total_koma_count * 10;
	return result;
}

bool GTP::Move_Gtp(char* str)
{

	//static TE last_mov;
	/*
	実装できたコマンド
	(注意:よく使われるコマンドは一番上にすること、やらないとたぶん処理が遅くなる)
	(注意:文字数が多いものを上にする、やらないとたぶん同じような名前のコマンドでバグる まあstrstrを使わなければいいだけだけど面倒)
	Cで文字列処理とかめんどくさすぎる
	play
	genmove (中身は仮　GO_MONTE_CARLOを変更されたし)
	clear_board
	showboard
	quit
	name
	protocol_version
	version
	boardsize
	komi
	time_settings
	final_score
	*/
	std::string data;
	//	char board_string[MAX_BOARD_SIZE*MAX_BOARD_SIZE + 1];
	char main_time_c[FRAME], byo_yomi_time_c[FRAME], byo_yomi_stones_c[FRAME];
	char additional_information;
	int s_num;
	int x, y, from_x = -1, from_y = -1, player_name = EMPTY, koma_type = EMPTY;

	char cmd_buf[FRAME]; // arena 用

	if (!tcp_flag) {
		if (str[0] == '=' || str[0] == 0xa || str[0] == 0xd)
		{
			return true;
		}
	}

	if (verbose_flag) {
		Error_Data("Input:");
		Error_Data(str);
		Error_Data("\n");
	}

	string cmd = get_word(str);

	if (cmd.empty())
	{
		std::fprintf(stderr, "input errer\n");
		Output_Data("?Do not input null");
		num_invalid_comand++;
		if (num_invalid_comand > MAX_IC)
			return false;
	}
	else if (cmd == "help")
	{
		string hcmd = get_word(str);

		if (hcmd == "all")
		{
			Output_Data("\n");
			Output_Data("--------------コマンド一覧-------------\n");
			Output_Data("help：コマンド一覧を表示\n");
			Output_Data("gamemode：ゲームモードの変更\n");	//gamemode変更用。まだ動かない
			Output_Data("play：駒の着手\n");
			Output_Data("genmove：AIの着手\n");
			Output_Data("clear_board：盤面をリセット。盤面サイズやAIの強さなどの設定\n");
			Output_Data("showboard：現在の盤面を表示\n");
			Output_Data("debug_AI：AIどうしで対戦\n");
			Output_Data("status：盤面上の駒のステータスを表示\n");
			Output_Data("cand：着手可能なマスを表示\n");
			Output_Data("pop_board：盤面を戻す\n");
			Output_Data("assist：支援情報を生成\n");
			Output_Data("-------------------------------------\n\n");
			Output_Data("\"help コマンド名\"でそのコマンドの詳しい説明を表示\n");

			Output_Data("\n\n動作不明コマンド一覧(正常に動作するかもわからない)\n");
			Output_Data("quit\n");
			Output_Data("name\n");
			Output_Data("protocol_version\n");
			Output_Data("version\n");
			Output_Data("boardsize\n");
			Output_Data("komi\n");
			Output_Data("time_settings\n");
			Output_Data("final_score\n");
			Output_Data("gogui-analyze_commands\n");
			Output_Data("criticality_values\n");
			Output_Data("zi_values\n");

			Output_Data("\n");
		}
		else if (hcmd == "gamemode") //未実装のゲームモードを変更する関数
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「gamemode」\n\n");
			Output_Data("説明\n");
			Output_Data("・ゲームモードを変更するコマンド\n");
			Output_Data("・ゲーム変更時に変更前のボードはリセットされる\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　gamemode 何のゲームに変更するかの数字(必ず二桁で指定)\n");
			Output_Data("　01:オセロ, 02:囲碁, 03:将棋, 04:NoccaNocca, 05:ConnectFour ...など\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　gamemode 01　　：ゲームモードをオセロに変更し、ボードを初期化する\n");
			Output_Data("\n");

			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "play")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「play」\n\n");

			Output_Data("説明\n");
			Output_Data("・駒の着手を行うコマンド\n");
			Output_Data("・主にプレイヤーの着手に使用する\n");
			Output_Data("・STDIOモードを切った場合、着手後の盤面をGUIに送信する\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　play プレイヤー名 駒の種類 現在の座標 着手したい座標\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　play 1P b TM A1　　：1Pが駒bを手持ちからA1に着手\n");
			Output_Data("　play 2P w A1 B2　　：2Pが駒wをA1からB2に移動\n");
			Output_Data("　play 1P b C3 TM　　：1Pが駒bをC3から手持ちに移動\n");
			Output_Data("　play 2P pass　	　：2Pがパス\n");
			Output_Data("\n");
			Output_Data("※playコマンドで可能な着手の種類はOVERALL.hのモード設定によって変わるので注意!\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "genmove")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「genmove」\n\n");

			Output_Data("説明\n");
			Output_Data("・AIに着手を行わせるコマンド\n");
			Output_Data("・STDIOモードを切った場合、着手後の盤面をGUIに送信する\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　genmove プレイヤー名\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　genmove 1P　　：AIが1Pとして着手する\n");
			Output_Data("　genmove 2P　　：AIが2Pとして着手する\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "clear_board")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「clear_board」\n\n");

			Output_Data("説明\n");
			Output_Data("・盤面を初期盤面に戻すコマンド\n");
			Output_Data("・主に対戦を最初からやり直したい時に使う\n");
			Output_Data("・AIの強さや探索の深さ、盤面サイズなどもこのコマンドで設定する\n");
			Output_Data("・STDIOモードを切った場合、初期化後の盤面をGUIに送信する\n");
			Output_Data("・ゲームモードの種類はOVERALL.hの gamemode 参照\n");
			Output_Data("\n");
			Output_Data("使用方法(推奨 設定したもののみ更新)\n");
			Output_Data("　clear_board gm ゲームモード pn プレイヤ数 fp 先手プレイヤ bs 盤面サイズ(横) 盤面サイズ(縦) [dx デバッグ用初期化] ai AIの種類 lv AIのレベル dp AIの探索の深さ mo オーダリングの種類 md オーダリングの深さ\n");
			Output_Data("使用例\n");
			Output_Data("　clear_board　　　　      ：初期盤面に戻す。それ以外のパラメータはその時点の値が継続される\n");
			Output_Data("　clear_board gm 2 bs 6 6　：初期盤面に戻す。ゲームモードは「2」、盤面サイズは6×6、AIはそのままに設定される\n");
			Output_Data("　clear_board gm 3 d1    　：デバッグ用盤面1 にする。ゲームモードは「3」\n");
			Output_Data("使用方法(legacy)\n");
			Output_Data("　clear_board ゲームモード 盤面サイズ(横) 盤面サイズ(縦) AIの種類 AIのレベル AIの探索の深さ オーダリングの種類 オーダリングの深さ\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　clear_board　　　　      ：初期盤面に戻す。ゲームモード、盤面サイズ、AIはそのままに設定される\n");
			Output_Data("　clear_board 2 6 6　　    ：初期盤面に戻す。ゲームモードは「2」、盤面サイズは6×6、AIはそのままに設定される\n");
			Output_Data("　clear_board 3 5 5 2　    ：初期盤面に戻す。ゲームモードは「3」、盤面サイズは5×5、AIのモードは「2」に設定される\n");
			Output_Data("　clear_board 4 5 8 1 2 5　：初期盤面に戻す。ゲームモードは「4」、盤面サイズは5×8、AIのモードは「1」、AIのレベルは「2」、AIの探索の深さは5に設定される\n");
			Output_Data("\n");
			Output_Data("※AIのレベルは0が「最弱」、1が「強い」、2が「最強」を表す\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "showboard")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「showboard」\n\n");

			Output_Data("説明\n");
			Output_Data("・現在の盤面を表示するコマンド\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　showboard\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　showboard　　：現在の盤面が表示される\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "debug_ai")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「debug_AI」\n\n");

			Output_Data("説明\n");
			Output_Data("・AIどうしで対戦させるコマンド\n");
			Output_Data("・探索の深さやレベルなどの違うAIどうしで対戦できる\n");
			Output_Data("・主にAIのデバックなどで使用する\n");
			Output_Data("・「AIの種類」はOVERALL.hの aimode 参照\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　debug_AI\n");
			Output_Data("　debug_AI プレイヤー名\n");
			Output_Data("　debug_AI プレイヤー名 対戦回数\n");
			Output_Data("　debug_AI プレイヤー名 対戦回数 lv 1PのAIレベル 2PのAIレベル\n");
			Output_Data("　debug_AI プレイヤー名 対戦回数 lv 1PのAIレベル 2PのAIレベル dp 1Pの探索の深さ 2Pの探索の深さ\n");
			Output_Data("　debug_AI プレイヤー名 対戦回数 lv 1PのAIレベル 2PのAIレベル ai 1PのAIの種類 2PのAIの種類\n");
			Output_Data("　debug_AI プレイヤー名 対戦回数 lv 1PのAIレベル 2PのAIレベル dp 1Pの探索の深さ 2Pの探索の深さ ai 1PのAIの種類 2PのAIの種類　mo 1Pオーダリングの種類 2Pオーダリングの種類 md 1Pオーダリングの種類 2Pオーダリングの種類\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　debug_AI				　　     ：AIどうしで1回対戦。何も指定しない場合は1Pが先手になる\n");
			Output_Data("　debug_AI 2P			　　     ：2Pを先手に1回対戦\n");
			Output_Data("　debug_AI 1P 5			     ：1Pを先手に5回対戦\n");
			Output_Data("　debug_AI 2P 5 lv 1 2 　　	 ：2Pを先手に1Pは「強い」、2Pは「最強」で5回対戦する。\n");
			Output_Data("　debug_AI 2P 5 lv 1 2 dp 5 8 　：2Pを先手に1Pはレベル「強い」の深さ5で、2Pはレベル「最強」の深さ8で5回対戦する。\n");
			Output_Data("\n");
			Output_Data("AIのレベルは0が「最弱」、1が「強い」、2が「最強」を表す\n");
			Output_Data("※一度に対戦できる回数は最大で9999回まで\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "status")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「status」\n\n");

			Output_Data("説明\n");
			Output_Data("・盤面上の特定の駒の現在のステータスを確認できるコマンド\n");
			Output_Data("・表示される情報は所有しているプレイヤー名、駒の種類、ユーザーが設定したステータスの情報\n");
			Output_Data("・主にデバッグなどで使う\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　status 確認したい駒の座標\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　status B3　　：座標B3(2,3)にある駒のステータスを表示\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "cand")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「cand」\n\n");

			Output_Data("説明\n");
			Output_Data("・特定の駒の着手可能なマスを表示するコマンド\n");
			Output_Data("・主にGUIへの送信、または合法主判定のデバッグに使う\n");
			Output_Data("・STDIOモードを切った場合、着手可能なマスをGUIに送信する\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　cand プレイヤー名 駒の種類 現在の座標\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　cand 1P b TM　　：1Pが駒bを手持ちからどこに着手できるかを表示する\n");
			Output_Data("　cand 2P w A1　　：2Pが駒wをA1からどこに移動できるかを表示する\n");
			Output_Data("\n");
			Output_Data("数字は駒番号、@は着手できるマスを表す\n");
			Output_Data("※@と駒番号が同じマスで被った場合は@が優先的に表示されるようになっている\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "pop_board")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「pop_board」\n\n");

			Output_Data("説明\n");
			Output_Data("・盤面を(手持ちも含めて)数手前に戻すコマンド\n");
			Output_Data("・主に将棋などの「待った」などに使用\n");
			Output_Data("・STDIOモードを切った場合、処理後の盤面をGUIに送信する\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　pop_board 何手前に戻すかの数字\n");
			Output_Data("\n");
			Output_Data("使用例\n");
			Output_Data("　pop_board 2　　：2手前の状態に戻す\n");
			Output_Data("\n");
			Output_Data("※パスなども1手としてカウントされているため注意！\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else if (hcmd == "assist")
		{
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("コマンド名:「assist」\n\n");

			Output_Data("説明\n");
			Output_Data("・支援情報を生成してGUIに送信\n");
			Output_Data("・将棋では「王手」を表示\n");
			Output_Data("\n");
			Output_Data("使用方法\n");
			Output_Data("　assist 1P :1Pに対する支援情報\n");
			Output_Data("　assist 1P 1 2 :1Pに対する支援情報 + 2つの付加情報(付加情報の数や意味はゲーム毎に設定)\n");
			Output_Data("\n");
			Output_Data("-----------------------------------------------------------------------------\n");
			Output_Data("\n");
		}
		else
		{
			Output_Data("\n");
			Output_Data("---コマンド一覧---\n");
			Output_Data("help\n");
			Output_Data("gamemode\n");	//gamemode変更用。まだ動かない
			Output_Data("play\n");
			Output_Data("genmove\n");
			Output_Data("clear_board\n");
			Output_Data("showboard\n");
			Output_Data("debug_AI\n");
			Output_Data("status\n");
			Output_Data("cand\n");
			Output_Data("pop_board\n");
			Output_Data("------------------\n\n");

			Output_Data("\"help all\"でコマンドの説明も含めて表示\n");
			Output_Data("\"help コマンド名\"でそのコマンドの詳しい説明を表示\n");

			Output_Data("\n");
		}
	}
	else if (cmd == "play")
	{
		player_name = get_player_name(str);
		string cmd_type = get_word(str);
		bool uw_test = false;

		int error = 0;

		if (cmd_type != "resign")
		{
			TE mov;

			if (cmd_type == "pass" || cmd_type == "tumo" || cmd_type == "ron")
			{
				if (player_name == EMPTY) {
					Output_Data("引数が足りません \n\n");
				}
				else {
					mov.set_PASS(player_name);
				}
			}
			else
			{

				koma_type = play_koma_type_char_int(cmd_type);

				string cmd_fpos = get_word(str);
				string cmd_tpos = get_word(str);
				string cmd_ainfo = get_word(str);

				if (cmd_ainfo == "uw")
					uw_test = true;

				if (cmd_fpos == "tm")
				{
					x = X_char_int(cmd_tpos[0]);
					y = atoi(&cmd_tpos[1]);
					additional_information = cmd_ainfo[0];

					if (tm_put_te_all_permission_flag || tm_put_te_pert_of_permission_flag)
						mov.TM_set(player_name, koma_type, x, y, additional_information);
					else
						error = GTP_PUT_TE_ERROR;

				}
				else
				{
					if (cmd_fpos.size() < 2) {
						from_x = 0;
						from_y = 0;
					}
					else
					{
						from_x = X_char_int(cmd_fpos[0]);
						from_y = atoi(&cmd_fpos[1]);
					}

					if (from_y == 0) { //座標指定しない play
						from_x = 0;
						x = 0;
						y = 0;
						additional_information = cmd_fpos[0];
					}
					else {
						x = X_char_int(cmd_tpos[0]);
						y = atoi(&cmd_tpos[1]);
						additional_information = cmd_ainfo[0];
					}

#if defined(MOVE_TO_TM_TE_PERMISSION)
					move_set_TE(&mov, from_x, from_y, x, y, koma_type, player_name, additional_information);
#else
					if (move_te_permission_flag)
						mov.set(player_name, koma_type, from_x, from_y, x, y, additional_information);
					else
						error = GTP_MOVE_TE_ERROR;
#endif
					if (verbose_flag) {
						print_TE(mov);
					}

					if (x == -1 || y == -1 || koma_type == EMPTY || koma_type == KD_ERROR)
					{
						std::fprintf(stderr, "\nエラー：着手できません。コマンドを確認してください\n\n");
						return false;
					}
					else if (error == GTP_PUT_TE_ERROR)
					{
						std::fprintf(stderr, "\nエラー：現在のモードでは手持ちからの着手が出来ません。TM_PUT_TE_ALL_PERMISSIONまたはTM_PUT_TE_PERT_OF_PERMISSIONをオンにしてください\n\n");
						return false;
					}
					else if (error == GTP_MOVE_TE_ERROR)
					{
						std::fprintf(stderr, "\nエラー：現在のモードでは駒の移動による着手が出来ません。MOVE_TE_PERMISSIONをオンにしてください\n\n");
						return false;
					}
					else if (error == GTP_MOVE_TO_TM_TE_ERROR)
					{
						std::fprintf(stderr, "\nエラー：現在のモードでは駒の手持ちへの移動による着手が出来ません。MOVE_TO_TM_TE_PERMISSIONをオンにしてください\n\n");
						return false;
					}
				}
			}

			if (check_put_TE(mov, uw_test))
			{
#ifdef INHERITANCE_TREE
				Set_Toptree(x, y, col);
#endif
				// play normal
				Send_gui(0, false, false, &mov, GC_PLAY, 0, 0);

				if (!mov.is_pass())
					mov_num++;
				if (arena_flag) {
#if ARENA_DEBUG
					if (mov.is_pass())
						fprintf(fpd, " player = %d, pass\n", mov.get_player_name());
					else
						fprintf(fpd, " player = %d, koma_type = %d\n", mov.get_player_name(), mov.get_koma_type());
					Print_Board(0, fpd);
					fflush(fpd);
#endif
					check_game_end(2); // othello で通常の勝敗判定を実施するため 2 を渡す

					if (ed.is_end() || (mov_num > get_max_mov_count(*this) )) { // play command(ar)
						if (ed.is_end() && !ed.is_draw()) {
							snprintf(cmd_buf, sizeof(cmd_buf), "END %dP Win %d %f \n", ed.get_win_player() + 1, total_leaf / genmov_num, total_dResult / genmov_num);
							Arena_Output_Data(cmd_buf, arena_player_name);
						}
						else { // 引き分けもしくは手数が多い
							snprintf(cmd_buf, sizeof(cmd_buf), "END Both Win %d %f \n", total_leaf / genmov_num, total_dResult / genmov_num);
							Arena_Output_Data(cmd_buf, arena_player_name);
						}
						std::exit(1);
					}
#if DUMP_LOG
					if (ed.is_end()) // play command(ar)
					{
						FILE* fp;
						if ((fp = fopen("log.csv", "a")) == NULL) {
							std::fprintf(stderr, "log.csv can not open\n");
						}
						fprintf(fp, ",%d,%d\n", mov_num, ed.get_win_player());
						dl_finish_flag = true;
						fclose(fp);

					}
#endif
				}
				else {

					if (verbose_flag) {
						Print_Board(0);
						print_koma_data_ext();
						std::fprintf(stderr, "\nNextPlayer: %s\n", players_name[get_next_player(mov.get_player_name())].c_str());
					}
					Display_End();

				}
			}
			else
			{
				if (verbose_flag) {
#if PRINT_ILlegal
					Error_Data("Warning:a 非合法手です IL(%d) %d %d\n\n", illegal_id, player_name, koma_type);
#else
					Errort_Data("Warinig: 非合法手です\n\n");
#endif

				}
				else
				{
					Error_Data("Warning: Illegal mov IL(%d) %d %d\n\n", illegal_id, player_name, koma_type);
				}

				if (arena_flag) {
					for (int pn = _1P; pn < get_player_num(); pn++) {
						//std::fprintf(stderr, "%d (%d)\n", pn, arena_player_name);
						if (pn != arena_player_name) {
							snprintf(cmd_buf, sizeof(cmd_buf), "illegal_mov\n");
							Arena_Output_Data(cmd_buf,pn);
						}
					} // for (int pn)
					Print_illegal_mov(*this, mov, arena_player_name);
				}

				Print_illegal_mov(*this, mov);

#if ARENA_DEBUG
				if (mov.is_pass())
					fprintf(fpd, " illegal_id = %d, player = %d, pass\n", illegal_id, mov.get_player_name());
				else
					fprintf(fpd, " illegal_id = %d, player = %d, koma_type = %d\n", illegal_id, mov.get_player_name(), mov.get_koma_type());
				Print_Board(0, fpd);
				fflush(fpd);
#endif

				// play illegal
				Send_gui(SB_ILLEGAL, false, false, NULL, GC_PLAY, 0, 0);

			}
		}
		else // resign
		{
			mov_num++;
			if (arena_flag) { // ここはマルチプレイヤー非対応　マルチプレイヤで　resign をどうするかは要検討
				//Print_Board();
				if (player_name == _1P) {
					snprintf(cmd_buf, sizeof(cmd_buf), "END 2P Win %d %f RESIGN\n", total_leaf / genmov_num, total_dResult / genmov_num);
					Arena_Output_Data(cmd_buf, arena_player_name);
				}
				else {//if (player_name == _2P) {
					snprintf(cmd_buf, sizeof(cmd_buf), "END 1P Win %d %f RESIGN\n", total_leaf / genmov_num, total_dResult / genmov_num);
					Arena_Output_Data(cmd_buf, arena_player_name);
				}
				std::exit(1);
			}
			else {
				if (verbose_flag) {
					Output_Data("resign\n");
				}
			}
		}
		if (verbose_flag) {
			Output_Data("=\n");
		}
	}
	else if (cmd == "genmove")
	{

		TE mov;

		player_name = get_player_name(str);

		if (verbose_flag) {
			std::fprintf(stderr, "AIの種類=%d\n", m_AI_select);
			std::fprintf(stderr, "AIレベル=%d\n", m_level);
			std::fprintf(stderr, "探索の深さ=%d\n", m_search_depth);
		}

		//マクロでする
		if (player_name < get_player_num())
		{
			if (verbose_flag) {
				std::fprintf(stderr, "AI思考中...");
			}

			mov = ComputerAI_ab(player_name);

			if (mov.get_player_name() != player_name) {
				fprintf(stderr, "Error:%d %d\n", mov.get_player_name(), player_name);
				exit(1);
			}

			if (verbose_flag) {
				std::fprintf(stderr, "\n\n AI思考時間: %3.3f 秒　評価数:%d 評価値：%d\n", dResult, leaf, result_value);
			}

			//思考時間が短すぎて・GUIの受信や gtp.txt の書き込みが間に合わないケースへの対策
			int wait_time = int(20 - (dResult / 1000.0));
			if (wait_time > 0) {
/*
#ifdef __GNUC__
				usleep(wait_time * 1000);
#else
				Sleep(wait_time);
#endif
*/
				std::this_thread::sleep_for(std::chrono::milliseconds(wait_time));
			}			

			Timeevaf.DumpAll();
			ed.init(get_player_num());
			check_game_end(2); // othello 用に2を設定
			if (ed.is_end()) // gen move command(本来不要)
			{
				//genmove end 不要な処理のはず
				Send_gui(SB_NPLAYER, false, true, &mov, GC_GENMOV, leaf, dResult);
				std::fprintf(stderr, "\nエラー：既に勝敗が決まっています\n");
			}
			else if (mov.is_resign())
			{
				Output_Data("= resign\n\n");
				fprintf(stderr, " resign ");
			}
			else
			{
				if (check_put_TE(mov))
				{
					if (verbose_flag) {
						print_TE(mov);
						Print_Board(0);
						print_koma_data_ext();
						std::fprintf(stderr, "\n次のプレイヤ: %s\n", players_name[get_next_player(mov.get_player_name())].c_str());
					}

					// genmove normal
					if (tutorial_flag) {
						std::ostringstream oss;
						koma_data_dumpf(oss);
						tuto.koma_data_string = oss.str();
						if (verbose_flag) {
							cerr << tuto.koma_data_string;
						}
						tuto.check_scenario(*this);
					}

					Send_gui(SB_NPLAYER, false, true, &mov, GC_GENMOV, leaf, dResult);

					if (!mov.is_pass())
						mov_num++;
					if (arena_flag) {
#if ARENA_DEBUG
						if (mov.is_pass())
							fprintf(fpd, " player = %d, pass\n", mov.get_player_name());
						else
							fprintf(fpd, " player = %d, koma_type = %d\n", mov.get_player_name(), mov.get_koma_type());
						Print_Board(0, fpd);
						fflush(fpd);
#endif
						bool close_flag = false;
						genmov_num++;
						total_leaf += leaf;
						total_dResult += dResult;

						//Print_Board();


						check_game_end(2); // othello で通常の勝敗判定を実施するため2を渡す

						// 1. まず全員のファイルに「play」コマンドを確実に送信する
						for (int pn = _1P; pn < get_player_num(); pn++) {
							if (pn != arena_player_name) {
								if (mov.is_pass()) {
									snprintf(cmd_buf, sizeof(cmd_buf), "play %s pass\n", players_name[mov.get_player_name()].c_str());
									Arena_Output_Data(cmd_buf, pn);
								}
								else {
									char from_buf[16], to_buf[16];
									Y_int_char(from_buf, pos_to_y(mov.get_from_pos()));
									Y_int_char(to_buf, pos_to_y(mov.get_to_pos()));
									if (!board_usage_flag) {
										snprintf(cmd_buf, sizeof(cmd_buf), "play %s %s %c\n", players_name[mov.get_player_name()].c_str(),
											koma_command_name[get_object_idx(mov.get_koma_type())].c_str(), mov.get_additional_info());
										Arena_Output_Data(cmd_buf, pn);
									}
									else {
										snprintf(cmd_buf, sizeof(cmd_buf), "play %s %s %c%s %c%s %c\n", players_name[mov.get_player_name()].c_str(),
											koma_command_name[get_object_idx(mov.get_koma_type())].c_str(),
											(is_tm(mov.get_from_pos())) ? 'T' : X_int_char(pos_to_x(mov.get_from_pos())), (is_tm(mov.get_from_pos())) ? "M" : from_buf,
											X_int_char(pos_to_x(mov.get_to_pos())), to_buf, mov.get_additional_info());
										Arena_Output_Data(cmd_buf, pn);
									}
								}
							}
						}

						// 2. 全員に play を送り終わった後で、終了判定 または 次のプレイヤーへの genmove を行う
						if (ed.is_end() || (mov_num > get_max_mov_count(*this))) { // genmove command(ar)
							close_flag = true;
						}
						else {
							int next_player = get_next_player(mov.get_player_name());
							snprintf(cmd_buf, sizeof(cmd_buf), "genmove %s\n", players_name[next_player].c_str());
							Arena_Output_Data(cmd_buf, next_player);
						}

						if (close_flag) {
							if (ed.is_end() && !ed.is_draw()) { // genmove command(ar)
								snprintf(cmd_buf, sizeof(cmd_buf), "END %dP Win %d %f \n", ed.get_win_player() + 1, total_leaf / genmov_num, total_dResult / genmov_num);
								Arena_Output_Data(cmd_buf, arena_player_name);
							}
							else { // 引き分けもしくは手数が多い
								snprintf(cmd_buf, sizeof(cmd_buf), "END Both Win %d %f \n", total_leaf / genmov_num, total_dResult / genmov_num);
								Arena_Output_Data(cmd_buf, arena_player_name);
							}
							std::exit(1);
						}
					}
					else {
						Display_End();
					}

				}
				else
				{
					Print_illegal_mov(*this, mov);

					if ( is_tm(mov.get_from_pos()) )
						std::fprintf(stderr, "\n player_number=%d\n koma_type = %d\n 着手座標 (手持ち)=>(%d, %d)\n\n", mov.get_player_name(), mov.get_koma_type(), mov.get_to_pos_x(), mov.get_to_pos_y());
					else
						std::fprintf(stderr, "\n player_number=%d\n koma_type = %d\n 着手座標 (%d, %d)=>(%d, %d)\n\n", mov.get_player_name(), mov.get_koma_type(), from_x, from_y, mov.get_to_pos_x(), mov.get_to_pos_y());
					std::fprintf(stderr, "\nエラー(%d)：置かれてはいけない場所に置かれましたErrorCodeを確認し修正してください\n", illegal_id);
					return false;
				}
								
			}
		}
		else
		{
			std::fprintf(stderr, "\nエラー：引数が必要です\n");
		}

		if (verbose_flag) {
			Output_Data("= \n");
		}
		Timeevaf.DumpAll();
	}
	else if (cmd == "debug_ai")
	{
		Timeevaf.SetFrequency();
		Timeevaf.start(ALL);

		int max_threads = 8;

		TE mov;

		int d_error = 0;
		int game_count = 1;

		PD_in pdi;

		bool uw_test = false;

		pdi.AI_select = (int*)calloc(get_player_num(), sizeof(int));
		pdi.level = (int*)calloc(get_player_num(), sizeof(int));
		pdi.depth = (int*)calloc(get_player_num(), sizeof(int));
		pdi.ordering = (int*)calloc(get_player_num(), sizeof(int));
		pdi.ordering_depth = (int*)calloc(get_player_num(), sizeof(int));
		pdi.po_thread_num = (int*)calloc(get_player_num(), sizeof(int));
		pdi.uw_enable = (bool*)calloc(get_player_num(), sizeof(bool));

		for (int p = _1P; p < get_player_num(); p++) {
			pdi.AI_select[p] = m_AI_select;
			pdi.level[p] = m_level;
			pdi.depth[p] = m_search_depth;
			pdi.ordering[p] = m_ordering;
			pdi.ordering_depth[p] = m_ordering_depth;
			pdi.po_thread_num[p] = m_po_thread_num;
			pdi.uw_enable[p] = true;
		}

		//extern int leaf;
		int save_game_count = 0;
		first_move_player_name = get_player_name(str);

		if (first_move_player_name != EMPTY)
		{
			string cmd_game_count = get_word(str);

			game_count = atoi(&cmd_game_count[0]);
			if (game_count == 0)
				game_count++;

			string cmd_type = get_word(str);

			while (!cmd_type.empty()) {

				int* update = NULL;

				if (cmd_type == "lv")
					update = pdi.level;
				else if (cmd_type == "dp")
					update = pdi.depth;
				else if (cmd_type == "ai")
					update = pdi.AI_select;
				else if (cmd_type == "mo")
					update = pdi.ordering;
				else if (cmd_type == "md")
					update = pdi.ordering_depth;
				else if (cmd_type == "pt")
					update = pdi.po_thread_num;
				else if (cmd_type == "t") {
					cmd_type = get_word(str);
					max_threads = atoi(&cmd_type[0]);
					cmd_type = get_word(str);
					if (!cmd_type.empty())
						continue;
					else
						break;
				}
				else if (cmd_type == "uw_test") {
					uw_test = true;
					//fprintf(stderr, "uw_test\n");
					cmd_type = get_word(str);
					if (!cmd_type.empty())
						continue;
					else
						break;
				}
				else {
					d_error = 1;
				}
				if (update != NULL) {
					int p = 0;
					cmd_type = get_word(str);
					while (p < get_player_num()) {
						if (check_number(cmd_type))
						{
							update[p] = atoi(&cmd_type[0]);
						}
						else
						{
							for (;p < get_player_num();p++) { //指定されなかったプレイヤは直前をコピー
								update[p] = update[p - 1];
							}
							break;
						}
						p++;
						cmd_type = get_word(str);
					}
				}
			}
			
		}
		else
		{
			d_error = 1;
		}

		/*
		for (int p = _1P; p < get_player_num(); p++) {
			fprintf(stderr, "%d %d %d %d %d\n",
				pdi.AI_select[p],
				pdi.level[p],
				pdi.depth[p],
				pdi.ordering[p],
				pdi.ordering_depth[p]);
		}
		*/
#if IIG_MODE
		if (max_threads != 1) {
			fprintf(stderr, "Error: IIG_MODE not support multi thred (%d)\n", max_threads);
			exit(1);
		}
#endif


		if (uw_test) {
			for (int player = _2P; player < get_max_player_num(); player++) {
				pdi.uw_enable[player] = false; // uw_testでは1P 以外 uw ルールを使わない
			}
		}

		save_game_count = game_count;

		if (d_error != 0) {
			Output_Data("引数が間違っています\n\n");
			return false;
		}

		pdi.max_mov_count = get_max_mov_count(*this);

		std::vector<std::thread> threads;
		AI *pai = new AI[max_threads];
		PD_out* ppdo = new PD_out[max_threads];
		PD_sout pdso;
		for (int i = 0; i < max_threads; i++) {
			pai[i] = *this;
			ppdo[i].leaf_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].TE_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].pass_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].elapsed_time = (double*)calloc(get_player_num(), sizeof(double));
		}

		pdso.leaf_all_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.TE_all_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.all_pass_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.all_elapsed_time = (double*)calloc(get_player_num(), sizeof(double));
		pdso.count_win = (int*)calloc(get_player_num(), sizeof(int));
		pdso.count_draw = (int *)calloc(1, sizeof(int));

		play_games(pai, max_threads, pdi, ppdo, pdso, first_move_player_name, game_count, (verbose_flag) ? 2 : 1);

		std::fprintf(stderr, "\ngm：%d[%s] %d gemes(先手=%dP)\n",
			game_select, game_list[game_select].c_str(), save_game_count, first_move_player_name + 1);

		std::fprintf(stderr, "              ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%dP   ", pn+1);
		}
		std::fprintf(stderr, "平均/引き分け\n");
		std::fprintf(stderr, "ai:           ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%s  ", ai_list[pdi.AI_select[pn]].c_str());
		}
		std::fprintf(stderr, " -\n");
		std::fprintf(stderr, "level:      ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdi.level[pn]);
		}
		std::fprintf(stderr, "   -\n");
		std::fprintf(stderr, "dp/ms:      ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdi.depth[pn]);
		}
		std::fprintf(stderr, "   -\n");
		std::fprintf(stderr, "mv_odr:     ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdi.ordering[pn]);
		}
		std::fprintf(stderr, "   -\n");
		std::fprintf(stderr, "mo_dp:      ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdi.ordering_depth[pn]);
		}
		std::fprintf(stderr, "   -\n");
		std::fprintf(stderr, "po_thread:  ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdi.po_thread_num[pn]);
		}
		std::fprintf(stderr, "   -\n");
		double mv_time = 0.0;
		int mv_count = 0;
		std::fprintf(stderr, "思考時間(s):");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%.2f ", pdso.all_elapsed_time[pn] / (double)pdso.TE_all_count[pn]);
			mv_time += pdso.all_elapsed_time[pn];
			mv_count += pdso.TE_all_count[pn];
		}
		std::fprintf(stderr, "%.2f\n", mv_time / (double)mv_count);
		int pass_num = 0;
		std::fprintf(stderr, "パス数(回): ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%.1f ", (double)pdso.all_pass_count[pn] / (double)save_game_count);
			pass_num += pdso.all_pass_count[pn];
		}
		std::fprintf(stderr, "%.1f\n", (double)pass_num / (double)save_game_count / get_player_num());
		int leaf_count = 0;
		std::fprintf(stderr, "評価数(回): ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", (pdso.leaf_all_count[pn] / pdso.TE_all_count[pn]));
			leaf_count += pdso.leaf_all_count[pn];
		}
		std::fprintf(stderr, "%4d\n", leaf_count / mv_count);
		std::fprintf(stderr, "勝利数:     ");
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(stderr, "%4d ", pdso.count_win[pn]);
		}
		std::fprintf(stderr, "%4d\n", pdso.count_draw[0]);
		Output_Data("\n=\n");

		FILE* fp;
		char fname[] = "debug_ai.csv";
		bool first_open = false;
		if ((fp = fopen(fname, "r")) == NULL) {
			first_open = true;
		} 
		else {
			fclose(fp);
		}

		if ((fp = fopen(fname, "a")) == NULL) {
			std::fprintf(stderr, "%s can not open\n", fname);
		} 
		else if (first_open) { //ファイルの先頭なら
			fprintf(fp, "game_mode,");
			for (int pn = 0; pn < get_player_num(); pn++) {
				fprintf(fp, "ai[%dP],lv[%dP],dp[%dP],mo[%dP],md[%dP],pt[%dP],",pn+1,pn+1,pn+1,pn+1,pn+1,pn+1);
			}
			fprintf(fp, "first,");
			for (int pn = 0; pn < get_player_num(); pn++) {
				fprintf(fp, "win[%dP],", pn+1);
			}
			fprintf(fp, "draw,turn_avg,");
			for (int pn = 0; pn < get_player_num(); pn++) {
				fprintf(fp, "time_avg(s)[%dP],", pn + 1);
			}
			for (int pn = 0; pn < get_player_num(); pn++) {
				fprintf(fp, "leafavg(s)[%dP],", pn + 1);
			}
			fprintf(fp, "total_time(s)\n");
		}


		std::fprintf(fp, "%s,",
			game_list[game_select].c_str());
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(fp, "%s,%d,%d,%d,%d,%d,",
				ai_list[pdi.AI_select[pn]].c_str(), pdi.level[pn], pdi.depth[pn], pdi.ordering[pn], pdi.ordering_depth[pn], pdi.po_thread_num[pn]);
		}
		std::fprintf(fp, "%dP, ",first_move_player_name + 1);
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(fp, "%d, ",pdso.count_win[pn]);
		}
		std::fprintf(fp, "%d,", pdso.count_draw[0]);
		double all_count = 0.0f;
		double all_time = 0.0f;
		for (int pn = 0; pn < get_player_num(); pn++) {
			all_count += pdso.TE_all_count[pn];
			all_time += pdso.all_elapsed_time[pn];
		}
		std::fprintf(fp, "%.2f, ", all_count / (double)save_game_count);
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(fp, "%.2f, ", pdso.all_elapsed_time[pn] / (double)pdso.TE_all_count[pn]);
		}
		for (int pn = 0; pn < get_player_num(); pn++) {
			std::fprintf(fp, "%.2f, ", pdso.leaf_all_count[pn] / (double)pdso.TE_all_count[pn]);
		}
		std::fprintf(fp, "%.2f\n", all_time);

		delete[] pai;
		delete[] ppdo;

		std::fclose(fp);
		free(pdi.AI_select);
		free(pdi.level);
		free(pdi.depth);
		free(pdi.ordering);
		free(pdi.ordering_depth);
		free(pdi.po_thread_num);
		free(pdi.uw_enable);

		free(pdso.count_win);
		free(pdso.leaf_all_count);
		free(pdso.TE_all_count);
		free(pdso.all_pass_count);
		free(pdso.all_elapsed_time);

		Timeevaf.end(ALL);
		Timeevaf.DumpAll();
	}
	else if (cmd == "opt")
	{

		Timeevaf.SetFrequency();
		Timeevaf.start(ALL);

		int max_threads = 16;

		TE mov;

		int d_error = 0;
		int game_count = 1;

		PD_in pdi;

		pdi.AI_select = (int*)calloc(get_player_num(), sizeof(int));
		pdi.level = (int*)calloc(get_player_num(), sizeof(int));
		pdi.depth = (int*)calloc(get_player_num(), sizeof(int));
		pdi.ordering = (int*)calloc(get_player_num(), sizeof(int));
		pdi.ordering_depth = (int*)calloc(get_player_num(), sizeof(int));
		pdi.po_thread_num = (int*)calloc(get_player_num(), sizeof(int));
		pdi.uw_enable = (bool*)calloc(get_player_num(), sizeof(bool));

		for (int p = _1P; p < get_player_num(); p++) {
			pdi.AI_select[p] = m_AI_select;
			pdi.level[p] = m_level;
			pdi.depth[p] = m_search_depth;
			pdi.ordering[p] = m_ordering;
			pdi.ordering_depth[p] = m_ordering_depth;
			pdi.po_thread_num[p] = m_po_thread_num;
			pdi.uw_enable[p] = true;
		}

		first_move_player_name = get_player_name(str);
		bool both_flag = false;

		if (first_move_player_name != EMPTY)
		{
			string cmd_game_count = get_word(str);

			game_count = atoi(&cmd_game_count[0]);
			if (game_count == 0)
				game_count++;

			string cmd_type = get_word(str);

			while (!cmd_type.empty()) {

				string cmd_num;

				if (cmd_type == "lv") {
					cmd_num = get_word(str);
					pdi.level[_1P] = atoi(&cmd_num[0]);
					cmd_num = get_word(str);
					pdi.level[_2P] = atoi(&cmd_num[0]);
				}
				else if (cmd_type == "dp") {
					cmd_num = get_word(str);
					pdi.depth[_1P] = atoi(&cmd_num[0]);
					cmd_num = get_word(str);
					pdi.depth[_2P] = atoi(&cmd_num[0]);
				}
				else if (cmd_type == "ai") {
					cmd_num = get_word(str);
					pdi.AI_select[_1P] = atoi(&cmd_num[0]);
					cmd_num = get_word(str);
					pdi.AI_select[_2P] = atoi(&cmd_num[0]);
				}
				else if (cmd_type == "mo") {
					cmd_num = get_word(str);
					pdi.ordering[_1P] = atoi(&cmd_num[0]);
					cmd_num = get_word(str);
					pdi.ordering[_2P] = atoi(&cmd_num[0]);
				}
				else if (cmd_type == "md") {
					cmd_num = get_word(str);
					pdi.ordering_depth[_1P] = atoi(&cmd_num[0]);
					cmd_num = get_word(str);
					pdi.ordering_depth[_2P] = atoi(&cmd_num[0]);
				}
				else if (cmd_type == "both") {
					both_flag = true;
				}
				else {
					d_error = 1;
				}
				cmd_type = get_word(str);
			}

		}
		else
		{
			d_error = 1;
		}

		if (d_error != 0) {
			Output_Data("引数が間違っています\n\n");
			return false;
		}

		pdi.max_mov_count = get_max_mov_count(*this);

		AI* pai = new AI[max_threads];
		PD_out* ppdo = new PD_out[max_threads];
		PD_sout pdso;
		for (int i = 0; i < max_threads; i++) {
			pai[i] = *this;
			ppdo[i].leaf_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].TE_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].pass_count = (int*)calloc(get_player_num(), sizeof(int));
			ppdo[i].elapsed_time = (double*)calloc(get_player_num(), sizeof(double));
		}

		pdso.leaf_all_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.TE_all_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.all_pass_count = (int*)calloc(get_player_num(), sizeof(int));
		pdso.all_elapsed_time = (double*)calloc(get_player_num(), sizeof(double));
		pdso.count_win = (int*)calloc(get_player_num(), sizeof(int));
		pdso.count_draw = (int*)calloc(1, sizeof(int));

		value_masu_seed_1P.clear();
		value_masu_seed_1P.resize(1);
		value_masu_seed_2P.clear();
		value_masu_seed_2P.resize(1);

		int seed_size = 0;
		for (int i = 1; i <= width / 2; i++)
			seed_size += i;

		value_masu_seed_1P[0].resize(seed_size);
		value_masu_seed_2P[0].resize(seed_size);
		for (int i = 0; i < (int)value_masu_seed_1P[0].size(); i++) {
			if (pdi.level[_1P] == 0) {
				value_masu_seed_1P[0][i] = -20; //初期値
				value_masu_seed_2P[0][i] = -20; //初期値
			}
			else {
				value_masu_seed_1P[0][i] = 20; //初期値
				value_masu_seed_2P[0][i] = 20; //初期値
			}
		}

		//value_masu_seed.push_back(value_masu_seed[value_masu_seed.size() - 1]); // 最新のデータをコピーして追加 [0]は初期値のまま用いる
		/*
		value_masu_seed[value_masu_seed.size() - 1][0] = 45;
		value_masu_seed[value_masu_seed.size() - 1][1] = -16;
		value_masu_seed[value_masu_seed.size() - 1][2] = 0;
		value_masu_seed[value_masu_seed.size() - 1][3] = -11;
		value_masu_seed[value_masu_seed.size() - 1][4] = 1;
		value_masu_seed[value_masu_seed.size() - 1][5] = 4;
		*/
		/*
		if (pdi.level[_1P] == 0) {
			value_masu_seed_1P.push_back({ -20, -12, -20, -24, -20, -20 });
			value_masu_seed_1P.push_back({ -20, -12, -20, -24, -19, -21 });
			value_masu_seed_2P.push_back({ -20, -12, -20, -24, -20, -20 });
			value_masu_seed_2P.push_back({ -20, -12, -20, -24, -19, -21 });
		}
		else {
			value_masu_seed_1P.push_back({ 31, -20, 2, 1, -8, 9 });
			value_masu_seed_1P.push_back({ 37, -20, 2, 3, -8, 4 });
			value_masu_seed_1P.push_back({ 41,-22,4,1,-8,4 });
			value_masu_seed_2P.push_back({ 31, -20, 2, 1, -8, 9 });
			value_masu_seed_2P.push_back({ 37, -20, 2, 3, -8, 4 });
			value_masu_seed_2P.push_back({ 41,-22,4,1,-8,4 });
		}
		*/

		pg_result pgr, pgr2;
		int dnum = 0;

		int opt_phase = first_move_player_name; 
		first_move_player_name = _1P; // opt では先手は 1P 固定(value_masu_seed_1Pが先手用・2Pが後手用, both は value_masu_seed_1P が両方を兼用)

		//fprintf(stderr, "opt_phase=%dP both = %s\n", opt_phase+1, (both_flag)? "true" : "false");

		while (true)
		{
			vector<int> target_seed;
			vector<int> best_target_seed;
			double best_abs_rate = 0.0;


			if (opt_phase == _1P) { //現時点では探索中の先手・後手は同じ value_masu を使う。使い分ける方が強くなるかは今後検証する。
				target_seed = random_change(width, value_masu_seed_1P);
				pai[0].m_masu_idx = _1P;
				pai[0].set_value_masu(target_seed); // target
				pai[0].m_masu_idx = _2P;
				if(both_flag)
					pai[0].set_value_masu(value_masu_seed_1P[value_masu_seed_1P.size() - 1]); // both は anchor も value_seed_1P固定
				else
					pai[0].set_value_masu(value_masu_seed_2P[value_masu_seed_2P.size() - 1]); // anchor
			}
			else {
				if (both_flag)
					target_seed = random_change(width, value_masu_seed_1P);
				else
					target_seed = random_change(width, value_masu_seed_2P);
				pai[0].m_masu_idx = _2P;
				pai[0].set_value_masu(target_seed); // target
				pai[0].m_masu_idx = _1P;
				pai[0].set_value_masu(value_masu_seed_1P[value_masu_seed_1P.size() - 1]); // anchor
			}

			clear_pgr(pgr);
			play_games(pai, max_threads, pdi, ppdo, pdso, first_move_player_name, game_count, (verbose_flag) ? 1 : 0, true);
			pgr.f1P_w += pdso.count_win[_1P];
			pgr.f1P_l += pdso.count_win[_2P];
			pgr.f1P_e += pdso.count_draw[0];

			if (both_flag) {
				play_games(pai, max_threads, pdi, ppdo, pdso, (first_move_player_name == _1P)?_2P:_1P, game_count, (verbose_flag) ? 1 : 0, true);
				pgr.f2P_w += pdso.count_win[_1P];
				pgr.f2P_l += pdso.count_win[_2P];
				pgr.f2P_e += pdso.count_draw[0];
			}
			pgr.win_rate = ((pgr.f1P_w + pgr.f2P_w) * 1.0 + (pgr.f1P_e + pgr.f2P_e) * 0.5) / (pgr.f1P_w + pgr.f2P_w + pgr.f1P_l + pgr.f2P_l + pgr.f1P_e + pgr.f2P_e);
			double abs_rate = ((pdi.level[0] == 0 && opt_phase == _2P) ||
				(pdi.level[0] == 2 && opt_phase == _1P)) ? pgr.win_rate : 1.0f - pgr.win_rate;
			/*
			std::fprintf(stderr, "\n%d, (%d %d),%d, (%d %d), %d, (%d %d), %f\n", 
				pgr.f1P_w + pgr.f2P_w, pgr.f1P_w, pgr.f2P_w, pgr.f1P_l + pgr.f2P_l, pgr.f1P_l, pgr.f2P_l, pgr.f1P_e + pgr.f2P_e, pgr.f1P_e, pgr.f2P_e, pgr.win_rate);
			std::fprintf(fp, "%d, (%d %d),%d, (%d %d), %d, (%d %d), %f\n", 
				pgr.f1P_w + pgr.f2P_w, pgr.f1P_w, pgr.f2P_w, pgr.f1P_l + pgr.f2P_l, pgr.f1P_l, pgr.f2P_l, pgr.f1P_e + pgr.f2P_e, pgr.f1P_e, pgr.f2P_e, pgr.win_rate);
			*/

			vector<vector<int>> value_masu_seed_tmp;

			if (both_flag)
			{
				value_masu_seed_tmp = value_masu_seed_1P; // anchor
			}
			else if (opt_phase == _1P)
				value_masu_seed_tmp = value_masu_seed_2P; // anchor
			else
				value_masu_seed_tmp = value_masu_seed_1P; // anchor

			if (abs_rate > 0.6) {
				std::cerr << "c";

				bool update_flag = true;

				clear_pgr(pgr2);

				for (int anchor_idx = 0; anchor_idx < (int)value_masu_seed_tmp.size(); anchor_idx++) {
					pai[0].m_masu_idx = (opt_phase == _1P)? _2P : _1P;
					pai[0].set_value_masu(value_masu_seed_tmp[anchor_idx]); // anchor

					clear_pgr(pgr2);
					play_games(pai, max_threads, pdi, ppdo, pdso, first_move_player_name, (game_count + (int)value_masu_seed_tmp.size() - 1) / (int)value_masu_seed_tmp.size(), (verbose_flag) ? 1 : 0, true);
					pgr2.f1P_w += pdso.count_win[_1P];
					pgr2.f1P_l += pdso.count_win[_2P];
					pgr2.f1P_e += pdso.count_draw[0];
					if (both_flag) {
						play_games(pai, max_threads, pdi, ppdo, pdso, (first_move_player_name == _1P) ? _2P : _1P, (game_count + (int)value_masu_seed_tmp.size() - 1) / (int)value_masu_seed_tmp.size(), (verbose_flag) ? 1 : 0, true);
						pgr2.f2P_w += pdso.count_win[_1P];
						pgr2.f2P_l += pdso.count_win[_2P];
						pgr2.f2P_e += pdso.count_draw[0];
					}
					pgr2.win_rate = ((pgr2.f1P_w + pgr2.f2P_w) * 1.0 + (pgr2.f1P_e + pgr2.f2P_e) * 0.5) / (pgr2.f1P_w + pgr2.f2P_w + pgr2.f1P_l + pgr2.f2P_l + pgr2.f1P_e + pgr2.f2P_e);
					double abs_rate2 = ((pdi.level[0] == 0 && opt_phase == _2P) ||
						(pdi.level[0] == 2 && opt_phase == _1P)) ? pgr2.win_rate : 1.0f - pgr2.win_rate;
					/*
					fprintf(stderr, "\n (%d)%f", anchor_idx, abs_rate2);
					std::cerr << " vs ";
					for (int v : value_masu_seed_tmp[anchor_idx]) {
						std::cerr << v << " ";
					}
					*/
					if (abs_rate2 <= 0.51) {
						update_flag = false;
						break;
					}
				}
				if (update_flag) {
					FILE* fp;
					bool first_open = false;
					char fname[10];
					if (opt_phase == _1P)
						strcpy(fname, "opt1.csv");
					else
						strcpy(fname, "opt2.csv");

					if ((fp = fopen(fname, "r")) == NULL) {
						first_open = true;
					}
					if (!first_open)
						fclose(fp);

					if ((fp = fopen(fname, "a")) == NULL) {
						std::fprintf(stderr, "%s can not open in write mode\n", fname);
					}
					

					if (first_open) { //ファイルの先頭
						for(int p = 1; p <= seed_size; p++)
							std::fprintf(fp, "p%d, ", p);
						std::fprintf(fp, "lv, dp, seed_size, dnum, win, lose, draw, win_rate, win_detail, lose_detail, draw_detail\n");
					}

					if (both_flag)
						value_masu_seed_1P.push_back(target_seed);
					else if (opt_phase == _1P)
						value_masu_seed_1P.push_back(target_seed);
					else
						value_masu_seed_2P.push_back(target_seed);
					
					std::cerr << "\n new: ";
					for (int v : target_seed) {
						std::cerr << v << " ";
					}

					int vms_size = (both_flag)? (int)value_masu_seed_1P.size() :
									(opt_phase == _1P) ? (int)value_masu_seed_1P.size() : (int)value_masu_seed_2P.size();

					std::cerr << "(" << vms_size << ")\n";

					for (int v : target_seed) {
						std::fprintf(fp, "%d,", v);
					}
					std::fprintf(fp, " %d,%d,%d,%d,", pdi.level[_1P], pdi.depth[_1P], vms_size, dnum);
					std::fprintf(fp, " %d, %d, %d, %f, (%d %d), (%d %d), (%d %d) opt=%d level=%d\n",
						pgr.f1P_w + pgr.f2P_w, pgr.f1P_l + pgr.f2P_l, pgr.f1P_e + pgr.f2P_e, abs_rate, pgr.f1P_w, pgr.f2P_w, pgr.f1P_l, pgr.f2P_l, pgr.f1P_e, pgr.f2P_e, opt_phase, pdi.level[0]);

					fclose(fp);
					if (!both_flag) // 先手・後手を交互に update
						opt_phase = (opt_phase == _1P) ? _2P : _1P;
					dnum = 0;
				}
			}
			else {
				std::cerr << "r";
				/*
				std::cerr << " (";
				std::cerr << opt_phase;
				std::cerr << ")";
				for (int v : target_seed) {
					std::cerr << v << " ";
				}
				std::cerr << " vs ";
				for (int v : value_masu_seed_tmp[value_masu_seed_tmp.size()-1]) {
					std::cerr << v << " ";
				}
				std::cerr << abs_rate;
				double rate1 = ((pgr.f1P_w ) * 1.0 + (pgr.f1P_e) * 0.5) / (pgr.f1P_w+ pgr.f1P_l + pgr.f1P_e);
				std::cerr << "  " << rate1 << " ("  << pgr.f1P_w  << " " << pgr.f1P_l << " " << pgr.f1P_e << " " << pgr.f2P_w << " " << pgr.f2P_l << " " << pgr.f2P_e << ")";
				double rate2 = ((pgr.f2P_w) * 1.0 + (pgr.f2P_e) * 0.5) / (pgr.f2P_w + pgr.f2P_l + pgr.f2P_e);
				std::cerr << "  " << rate2 << " ("  << pgr.f1P_w  << " " << pgr.f1P_l << " " << pgr.f1P_e << " " << pgr.f2P_w << " " << pgr.f2P_l << " " << pgr.f2P_e << ")";
				std::cerr << "\n";
				*/
				if (best_abs_rate < abs_rate) {
					best_abs_rate = abs_rate;
					best_target_seed = target_seed;
				}

				dnum++;
				if (dnum > 100) {
					//break;
					FILE* fp;
					bool first_open = false;
					char fname[10];
					if (opt_phase == _1P)
						strcpy(fname, "opt1.csv");
					else
						strcpy(fname, "opt2.csv");

					if ((fp = fopen(fname, "r")) == NULL) {
						first_open = true;
					}
					if (!first_open)
						fclose(fp);

					if ((fp = fopen(fname, "a")) == NULL) {
						std::fprintf(stderr, "%s can not open in write mode\n", fname);
					}


					if (first_open) { //ファイルの先頭
						for (int p = 1; p <= seed_size; p++)
							std::fprintf(fp, "p%d, ", p);
						std::fprintf(fp, "lv, dp, seed_size, dnum, win, lose, draw, win_rate, win_detail, lose_detail, draw_detail\n");
					}

					if (both_flag)
						value_masu_seed_1P.push_back(target_seed);
					else if (opt_phase == _1P)
						value_masu_seed_1P.push_back(target_seed);
					else
						value_masu_seed_2P.push_back(target_seed);

					std::cerr << "\n best: ";
					for (int v : target_seed) {
						std::cerr << v << " ";
					}

					int vms_size = (opt_phase == _1P) ? (int)value_masu_seed_1P.size() : (int)value_masu_seed_2P.size();

					std::cerr << "(" << vms_size << ")\n";

					for (int v : target_seed) {
						std::fprintf(fp, "%d,", v);
					}
					std::fprintf(fp, " %d,%d,%d,%d,", pdi.level[_1P], pdi.depth[_1P], vms_size, dnum);
					std::fprintf(fp, " %d, %d, %d, %f, (%d %d), (%d %d), (%d %d) opt=%d level=%d\n",
						pgr.f1P_w + pgr.f2P_w, pgr.f1P_l + pgr.f2P_l, pgr.f1P_e + pgr.f2P_e, abs_rate, pgr.f1P_w, pgr.f2P_w, pgr.f1P_l, pgr.f2P_l, pgr.f1P_e, pgr.f2P_e, opt_phase, pdi.level[0]);

					fclose(fp);
					if (!both_flag) // 先手・後手を交互に update
						opt_phase = (opt_phase == _1P) ? _2P : _1P;
					else
						break;
					dnum = 0;

				}
			}

		}

		delete[] pai;
		delete[] ppdo;

		free(pdi.AI_select);
		free(pdi.level);
		free(pdi.depth);
		free(pdi.ordering);
		free(pdi.ordering_depth);
		free(pdi.po_thread_num);
		free(pdi.uw_enable);

		free(pdso.count_win);
		free(pdso.leaf_all_count);
		free(pdso.TE_all_count);
		free(pdso.all_pass_count);
		free(pdso.all_elapsed_time);

		Timeevaf.end(ALL);
		Timeevaf.DumpAll();
	}
	else if (cmd == "clear_board")
	{

		bool legacy_flag = false;

		string cmd_pn, cmd_gm, cmd_bw, cmd_bh;
		string cmd_ai, cmd_level, cmd_depth, cmd_mo, cmd_mo_depth;
		string cmd_pt;
		string cmd_first_mp;
		string cmd_type = get_word(str);
		int sb_debug = 0;

		staff_mode_flag = false;
		tutorial_flag = false;
		tutorial_reset_flag = false;
		next_round_flag = false;

		//set_round(-1);

		while (!cmd_type.empty()) {

			string cmd_num;

			if (cmd_type == "gm")
				cmd_gm = get_word(str);
			else if (cmd_type == "bs") {
				cmd_bw = get_word(str);
				cmd_bh = get_word(str);
			}
			else if (cmd_type == "pn") {
				cmd_pn = get_word(str);
			}
			else if (cmd_type == "fp") {
				cmd_first_mp = get_word(str);
			}
			else if (cmd_type == "lv") {
				cmd_level = get_word(str);
			}
			else if (cmd_type == "dp") {
				cmd_depth = get_word(str);
			}
			else if (cmd_type == "ai") {
				cmd_ai = get_word(str);
			}
			else if (cmd_type == "mo") {
				cmd_mo = get_word(str);
			}
			else if (cmd_type == "md") {
				cmd_mo_depth = get_word(str);
			}
			else if (cmd_type == "tu") {
				tutorial_flag = true;
				tutorial_reset_flag = true;
			}
			else if (cmd_type == "tn") {
				tutorial_flag = true;
				tutorial_reset_flag = false;
			}
			else if (cmd_type == "nr") {
				next_round_flag = true;
			}
			else if (cmd_type == "pt") {
				cmd_pt = get_word(str);
			}
			else if (cmd_type[0] == 'd') { // dp より下に記述する
				sb_debug = atoi(&cmd_type[1]);
			}
			else if (cmd_type == "staff") {
				staff_mode_flag = true;
			}
			else {
				legacy_flag = true;
				break;
			}
			cmd_type = get_word(str);
		}

		if (legacy_flag) {

			cmd_gm = cmd_type;
			cmd_bw = get_word(str);
			cmd_bh = get_word(str);

			if (cmd_bw[0] == 'd') {
				sb_debug = atoi(&cmd_bw[1]);
				cmd_bw = "";
			}

			cmd_ai = get_word(str);
			cmd_level = get_word(str);
			cmd_depth = get_word(str);
			cmd_mo = get_word(str);
			cmd_mo_depth = get_word(str);
			cmd_first_mp = get_word(str);
		}

		int AI_select = m_AI_select;
		int level = m_level;
		int depth = m_search_depth;
		int ordering = m_ordering;
		int ordering_depth = m_ordering_depth;
		int po_thread_num = m_po_thread_num;

		if (!cmd_pn.empty()) set_player_num(atoi(&cmd_pn[0]));
		if (!cmd_gm.empty()) game_select = atoi(&cmd_gm[0]);
		if (!cmd_bw.empty()) width = atoi(&cmd_bw[0]);
		if (!cmd_bh.empty()) height = atoi(&cmd_bh[0]);
		if (!cmd_ai.empty()) AI_select = atoi(&cmd_ai[0]);
		if (!cmd_level.empty()) level = atoi(&cmd_level[0]);
		if (!cmd_depth.empty()) depth = atoi(&cmd_depth[0]);
		if (!cmd_mo.empty()) ordering = atoi(&cmd_mo[0]);
		if (!cmd_mo_depth.empty()) ordering_depth = atoi(&cmd_mo_depth[0]);
		if (!cmd_pt.empty()) po_thread_num = atoi(&cmd_pt[0]);
		if (po_thread_num < 1) po_thread_num = 1;
		if (!cmd_first_mp.empty()) first_move_player_name = atoi(&cmd_first_mp[0]);

		g_ewidth = width + 2;
		if (g_ewidth <= 8)
			g_ewidth_bit = 3;
		else if (g_ewidth <= 16)
			g_ewidth_bit = 4;
		else if (g_ewidth <= 32)
			g_ewidth_bit = 5;
		else {
			fprintf(stderr, "Error: width = %d not support\n", width);
			exit(1);
		}
		g_ewidth_mask = (1 << g_ewidth_bit) - 1;

		int adj_xy[8][2] =
		{
			{ 1,0 },{-1,0 },{ 0,1 },{ 0,-1 },
			{ 1,1 },{-1,1 },{ 1,-1 },{-1,-1 }
		};

		for (int i = 0; i < 8; i++) {
			adj_pos[i] = (adj_xy[i][1] << g_ewidth_bit) + adj_xy[i][0];
		}

		set_AI_parameter(level, depth, AI_select, ordering, ordering_depth);
		m_po_thread_num = po_thread_num;
		
		if (!next_round_flag) {
			set_round(-1);
		}
		
		reset_Board(level, sb_debug);

		if (tutorial_reset_flag) {
			int scnt = tuto.set_gm(game_select);
			std::fprintf(stderr, "set %d scenarios\n", scnt);
		}
		if (tutorial_flag){
			std::ostringstream oss;
			koma_data_dumpf(oss);
			tuto.koma_data_string = oss.str();
			if (verbose_flag) {
				cerr << tuto.koma_data_string;
			}
			if (verbose_flag) {
				tuto.print_exclusive();
				tuto.print_no_view();
			}
			tuto.check_scenario(*this);
			if (verbose_flag) {
				tuto.print_no_view();
			}
		}
		if (!next_round_flag) {
			init_tscore();
		}

#if IIG_MODE
		if (nn_data_in != NULL)
			free(nn_data_in);
		nn_data_in = (float*)malloc(sizeof(float) * 1 * 54 * (RM_IIG_NN_INPUT_HALF * get_player_num() + RM_IIG_1P_VIEW_FLAG));
#endif

		if (verbose_flag) {
			std::fprintf(stderr, "ゲームモード=%d[%s] %s\n", game_select, game_list[game_select].c_str(), koma_command_name[0].c_str());
			std::fprintf(stderr, "プレイヤ数 %d\n", get_player_num());
			std::fprintf(stderr, "先手プレイヤ %dP\n", first_move_player_name + 1);
			std::fprintf(stderr, "盤面サイズ=%d×%d\n", width, height);
			std::fprintf(stderr, "AIの種類=%d[%s]\n", m_AI_select, ai_list[m_AI_select].c_str());
			std::fprintf(stderr, "AIレベル=%d\n", m_level);
			std::fprintf(stderr, "AIの探索の深さ=%d\n", m_search_depth);
			std::fprintf(stderr, "ムーブオーダリングの種類=%d\n", m_ordering);
			std::fprintf(stderr, "ムーブオーダリングの深さ=%d\n", m_ordering_depth);
			std::fprintf(stderr, "プレイアウトスレッド数=%d\n", m_po_thread_num);
			std::fprintf(stderr, "\nボードを初期化しました\n　　　↓\n\n");
			Print_Board(0);
			print_koma_data_ext();
			Output_Data("=\n");
		}

#if DUMP_LOG
		FILE* fp;
		char staff[] = "staff";
		if ((fp = fopen("log.csv", "a")) == NULL) {
			std::fprintf(stderr, "log.csv can not open\n");
		}
		if (!dl_finish_flag)
			fprintf(fp, ",%d,\n", mov_num);
		if (!staff_mode_flag) {
			staff[0] = '\0';
		}

		fprintf(fp, "%s,%s,%d,%dx%d, %s, %d, %d", staff, game_list[game_select].c_str(), get_player_num(), width, height, ai_list[m_AI_select].c_str(), m_level, m_search_depth);
		dl_finish_flag = false;
		fclose(fp);
#endif
		mov_num = 0;
		if (arena_flag) {
			genmov_num = 0;
			total_leaf = 0;
			total_dResult = 0.0;
		}
		// clear board
		Send_gui(SB_NBOTH, false, false, NULL, GC_CLBD, 0, 0);

#if ARENA_DEBUG
		fprintf(fpd, " clear_board\n");
		Print_Board(0, fpd);
		fflush(fpd);
#endif
	}
	else if (cmd == "mahjong_public_observation" || cmd == "mahjong_watch")
	{
		// Offline validation only. Do not expose observer selection over GUI/TCP.
		if (tcp_flag || gui_flag || arena_flag) {
			Output_Data("?This command is only available in the offline console (-c)\n");
		}
		else {
			const int observer = get_player_name(str);
			if (observer < 0 || observer >= 4) {
				Output_Data("?Select an observer from 1P to 4P\n");
			}
			else if (cmd == "mahjong_watch") {
				mahjong_watch_observer = observer;
			}
			else {
				const std::string observation = mahjong_public_observation(observer);
				if (observation.empty()) {
					Output_Data("?No active four-player mahjong round\n");
				}
				else {
					Output_Data("%s\n", observation.c_str());
					std::fflush(stdout);
				}
			}
		}
	}
	else if (cmd == "cand")
	{
		TE cand_mov;

		cand_mov.set_player_name(get_player_name(str));
		string cmd_type = get_word(str);
		cand_mov.set_koma_type(play_koma_type_char_int(cmd_type));
		string cmd_fpos = get_word(str);
		string cmd_tpos = get_word(str);
		string cmd_ainfo = get_word(str);

		if (cmd_fpos == "tm")
		{
			cand_mov.set_from_pos(KOMA_TEMOCHI);
		}
		else
		{
			cand_mov.set_from_pos(X_char_int(cmd_fpos[0]), atoi(&cmd_fpos[1]));
		}

		reset_legal_board();
		set_legal_board(cand_mov);

		if (verbose_flag) {
			std::fprintf(stderr, "数字は駒番号、@は着手できる場所\n");
			Print_legal_board();
			Output_Data("=\n");
		}

		//csv読み込み
		
		
		// cnad
		Send_gui(SB_NPLAYER, true, false, &cand_mov, GC_CAND, 0, 0);

	}
	else if (cmd == "assist")
	{

		assist_in.clear();
		assist_in.push_back(get_player_name(str));

		while (1)
		{
			string cmd = get_word(str);
			if (cmd.size() == 0)
				break;
			assist_in.push_back(atoi(&cmd[0]));
		}

		set_assist_param(assist_in);
		Send_assist_gui();

		if (verbose_flag) {
			for(int id = 0; id < B_ASSIST_NUM; id++){
				std::fprintf(stderr, "%d ", assist_param[id]);
			}
			Output_Data("=\n");
		}
	}
	else if (cmd == "showboard") // setboard にあわせて　koma_type を cmd形式で出力する仕様に変更する必要あり
	{
		if (arena_flag) {
			char fname[16];
			for (int pn = _1P; pn < get_player_num(); pn++) {
				if (pn != arena_player_name) {
					get_gtp_file_name(fname, *this, pn);
					if ((fpo = fopen(fname, "a")) == NULL) { // ここは fopen_s は使えない(file ロックするため)
						fprintf(stderr, "Error: %s can not oepn\n", fname);
						exit(-1);
					}
					fprintf(fpo, "setboard ");
					koma_data_dumpf(fpo);
					fclose(fpo);
				}
			}
		}
		else {
			//デバッグ用
			//Out_Board();
			//----------
			if (verbose_flag) {
				Print_Board(0);
				Output_Data("= \n\n");
			}
#ifdef __GNUC__
			if ((fpo = fopen("koma_data.txt", "w")) == NULL) {
#else				
			if ((fopen_s(&fpo, "koma_data.txt", "w")) != 0) {
#endif
				fprintf(stderr, "Error: %s can not oepn\n", "koma_data.txt");
				exit(-1);
			}
			koma_data_dumpf(fpo);
			fclose(fpo);
		}
	}
	else if (cmd == "setboard") // 不完全情報ゲームの arena 用
	{
		char str_kd[FRAME];
		char* pstr_kd;
		if (!arena_flag) {
#ifdef __GNUC__
			if ((fpi = fopen("koma_data.txt", "r")) == NULL) {
#else				
			if ((fopen_s(&fpi, "koma_data.txt", "r")) != 0) {
#endif
				fprintf(stderr, "Error: %s can not oepn\n", "koma_data.txt");
				exit(-1);
			}
			if (fgets(str_kd, FRAME, fpi) == NULL) {
				fprintf(stderr, "Error: %s can not oepn\n", "koma_data.txt");
				exit(-1);
			}
			if (verbose_flag) {
				fprintf(stderr, "%s\n", str_kd);
			}
			pstr_kd = &str_kd[0];
		}
		else
		{
			pstr_kd = &str[0];
		}

		if (board_usage_flag) {
			Clear_board();
		}

		bool eof_flag = false;
		skip_space(pstr_kd);
		for (int pn = 0; pn < get_max_player_num(); pn++) {
			Clear_player(pn);
			while (true) {
				if (*(pstr_kd) < ' ') {
					eof_flag = true;
					break;
				}
				if (*(pstr_kd) == ' ') {
					//fprintf(stderr, "next(%d)\n", pn);
					pstr_kd++;
					break;
				}
				else {
					if (board_usage_flag) {
						string cmd_type = get_word_sb_km(pstr_kd);
						//fprintf(stderr, "(%s)", cmd_type.c_str());
						int koma_type = play_koma_type_char_int(cmd_type);
						if (koma_type == KD_ERROR) {
							fprintf(stderr, "Error: Undefined koma_command %s Used(pn=%d)\n", cmd_type.c_str(),pn);
							exit(1);
						}
						//fprintf(stderr, "cmd_type=%s\n", cmd_type.c_str());
						char xc = *(pstr_kd++);
						cmd_type = get_word_sb_yc(pstr_kd, game_select);
						//fprintf(stderr, "ychar=%s\n", cmd_type.c_str());
						int y = atoi(cmd_type.c_str());
						//fprintf(stderr, "koma_data_add %d %d %d\n", xc - '@', y, koma_type);
						if(xc=='T' && cmd_type=="M")
							add_koma_data(KOMA_TEMOCHI, koma_type, pn);
						else {
							add_koma_data(xy_to_pos(xc - '@', y), koma_type, pn);
						}
					}
					else
					{
						string cmd_type = get_word_sb_fc(pstr_kd,2);
						int koma_type = play_koma_type_char_int(cmd_type);
						//fprintf(stderr, "cmd_type=%s\n", cmd_type.c_str());
						if (koma_type == KD_ERROR) { //max_playerの前に koma_data_ext 数がくるパターン
							if (verbose_flag) {
								fprintf(stderr, "Warinig: Undefined koma_command %s Used(pn=%d)\n", cmd_type.c_str(), pn);
							}
							pstr_kd -= cmd_type.length();
							break;
						}
						add_koma_data(koma_type, pn);
					}
				}
			}
			if (eof_flag)
				break;
		}
		skip_space(pstr_kd);
		clear_koma_data_ext();
		int koma_data_ext_size = *(pstr_kd++) - '0';
		//fprintf(stderr, "size=%d\n", koma_data_ext_size);
		for (int j = 0; j < koma_data_ext_size; j++)
		{
			if (*(pstr_kd) == '\r' || *(pstr_kd) == '\n') {
				break;
			}
			else if (*(pstr_kd) >= '0') {
				set_koma_data_ext(*(pstr_kd++) - '0');
				//fprintf(stderr, "%d(%d) ", get_koma_data_ext(get_koma_data_ext_size() - 1), j);
			}
			else
			{
				bool sign_flag = false;
				int data = 0;
				while (true) {
					if (*(pstr_kd) == '-') {
						sign_flag = true;
						pstr_kd++;
					}
					else if (*(pstr_kd) >= '0')
					{
						data += (*(pstr_kd++) - '0'); //最後は必ず '0'～'~'が入る
						break;
					}
					else
					{
						data <<= 3;
						data += (*(pstr_kd++) - '!');
					}
				}
				if (sign_flag)
					data = -data;
				set_koma_data_ext(data);
			}
		}
#if ARENA_DEBUG
		fprintf(fpd, " setboard\n");
		Print_Board(0, fpd);
		fflush(fpd);
#endif
		state_board(m_level, SD_SETBD);

		//koma_data_print();
		//print_koma_data_ext();
		if (!arena_flag) {
			if (verbose_flag) {
				Print_Board(0);
				print_koma_data_ext();
			}
		}
	}
	else if (cmd == "illegal_mov")
	{
		FILE* fp;
		char fn[64];
#ifdef __GNUC__
		if ((fp = fopen(fn, "a")) == NULL) {
#else				
		if ((fopen_s(&fp, fn, "a")) != 0) {
#endif
			fprintf(stderr, "Error: %s can not oepn\n", fn);
			exit(-1);
		}
		//std::wstring w_player_name = convert_to_wstring(players_name[mov.get_player_name()]);
		Past_Print_Board(10, fp);
	}
	else if (cmd == "status")
	{
		x = X_char_int(str[7]);
		y = atoi(&str[8]);

	}
	else if (cmd == "pop_board")
	{
		int count;

		count = atoi(&str[9]);
		while (0 < count) {
			if (pop_koma_data())
			{
				count--;
			}
			else
			{
				Output_Data("警告：これ以上戻れません\n\n");
				break;
			}
		}

		// showboard
		Send_gui(SB_NPLAYER, false, false, NULL, GC_SHBD, 0, 0);

		if (verbose_flag) {
			Print_Board(0);
		}

	}

	//ここから下のコマンドはよく分からんので放置
	else if (cmd == "quit")
	{
		if (verbose_flag) {
			Output_Data("= \n\n");
		}
		return false;
	}
	else if (cmd == "protocol_version")
	{
		Output_Data("= %s\n\n", PROTOCOL_VERSION);
	}
	else if (cmd == "version")
	{
		Output_Data("= %s\n\n", VERSION);
	}
	else if (cmd == "boardsize")
	{
		//		set_size = atoi(&str[10]);
		//		Set_Size(set_size);
		//		Clear_Rules();
		//		Clear_AI();
		//		std::fprintf(stderr, "size;%d\n", Get_Size());
		Output_Data("= \n\n");

	}
	//	else if (cmd == "komi"))
	//	{
	//		set_komi = (double)atof(&str[5]);
	//		*P_Komi() = set_komi;
	//		std::fprintf(stderr, "komi;%f\n", *P_Komi());
	//		Output_Data("= \n\n");
	//	}
	else if (cmd == "time_settings")
	{
		int i;
		if (str[13] == '\0')
		{
			Output_Data("?command need one argument\n\n");
		}
		else
		{
			s_num = 14;
			for (i = s_num; str[i] != '\0'; i++)
			{
				if (str[i] == ' ')
				{
					strncpy(main_time_c, str + s_num, (size_t)i - s_num);
					main_time_c[i - s_num] = '\0';
					s_num = i + 1;
					break;
				}
			}
			if (str[i] == '\0')
			{
				Output_Data("?command need one argument\n\n");
			}
			else
			{

				for (i = s_num; str[i] != '\0'; i++)
				{
					if (str[i] == ' ')
					{
						strncpy(byo_yomi_time_c, str + s_num, (size_t)i - s_num);
						byo_yomi_time_c[i - s_num] = '\0';
						s_num = i + 1;
						break;
					}
				}
				if (str[i] == '\0')
				{
					Output_Data("?command need one argument\n\n");
				}
				else
				{
					for (i = s_num; i < FRAME; i++)
					{
						if (str[i] == ' ' || str[i] == '\0' || str[i] == '\n')
						{
							if (i - s_num == 0)
							{
								Output_Data("?command need one argument\n\n");
								break;
							}
							else
							{
								strncpy(byo_yomi_stones_c, str + s_num, (size_t)i - s_num);
								byo_yomi_stones_c[i - s_num] = '\0';
								s_num = i + 1;
								//								*P_Main_Time() = atoi(main_time_c) * CLOCKS_PER_SEC;
								//								*P_Byo_Yomi_Time() = atoi(byo_yomi_time_c) * CLOCKS_PER_SEC;
								//								*P_Byo_Yomi_Stones() = atoi(byo_yomi_stones_c);
								//								Set_Have_Time(*P_Main_Time());
								//								std::fprintf(stderr, "main_time;%d\nbyo_yomi_time;%d\nbyo_yomi_stones;%d\nhave_time:%d\n\n", *P_Main_Time(), *P_Byo_Yomi_Time(), *P_Byo_Yomi_Stones(),Get_Have_Time());
								Output_Data("= \n\n");
								break;
							}
						}
					}
					if (i == FRAME)
					{
						Output_Data("?ErrorCode:20233\n\n");
						return false;
					}
				}
			}
		}
	}
	//else if (cmd == "final_score"))
	//{
	//	double score = 0.0;
	//}
	else if (cmd == "gogui-analyze_commands")
	{
		Output_Data("= \n");
		Output_Data("sboard/Criticality Values/criticality_values\n");
		Output_Data("gfx/Zi_Values/zi_values\n");

		Output_Data("\n");
	}
	else if (cmd == "criticality_values")
	{
		Output_Data("= \n");
		/*		for (i = 1; i <= Get_Size(); i++)
				{
					for (j = Get_Size(); j >= 1; j--)
					{
						Output_Data("%.2lf ",Get_Criticality(i,j));
					}
					Output_Data("\n");
				}
				Output_Data("\n");*/
	}
	else if (cmd == "zi_values")
	{
		Output_Data("= INFLUENCE ");
		/*		for (i = 1; i <= Get_Size(); i++)
				{
					for (j = Get_Size(); j >= 1; j--)
					{
						Output_Data("%c%s %.2lf ",X_CODE[j], Y_CODE[i],(Get_Zi(j,i,BLACK)-0.5) * 2.0);
					}
				}
				Output_Data("\n\n");*/
	}
	else
	{
		//コマンドがないときの処理
		if (!tcp_flag) {

			if (verbose_flag) {
				printf("\"");
				for (int i = 0; str[i] != '\n'; i++)
				{
					printf("%c", str[i]);
				}
				printf("\"");
			}

			std::fprintf(stderr, "というコマンドは存在しません\n存在するコマンドが見たい場合は\"help\"を入力してください\n\n");
		}
		else {
			Output_Data("コマンドが存在しません\n\n");
		}
		num_invalid_comand++;
		if (num_invalid_comand > MAX_IC)
			return false;
	}
	return true;


}
bool GTP::Out_Board()
{

	//	int i;
	//	std::fprintf(stderr, "baord size:%d\n", Get_Size());
	std::fprintf(stderr, "   ");
	//	for (i = 1; i <= Get_Size(); i++)
	//	{
	//		std::fprintf(stderr, "%3c", X_CODE[i]);
	//	}
	std::fprintf(stderr, "\n");
	//	for (i = Get_Size(); i >0; i--)
	{
		//		std::fprintf(stderr, "%3d", i);
		//		for (j = 1; j <= Get_Size(); j++)
		{
			//			if (Get_Storn(j, i) == WHITE)
			{
				std::fprintf(stderr, "  O");
			}
			//			else if (Get_Storn(j, i) == BLACK)
			{
				std::fprintf(stderr, "  X");
			}
			//			else
			{
				std::fprintf(stderr, "  .");
			}
		}

		std::fprintf(stderr, "\n");
	}
	std::fprintf(stderr, "\nwhite:O\nblack:X\n\n");
	return true;
}
char* GTP::Input_Data()
{
	if (arena_flag) {
		char fname[16];
		get_gtp_file_name(fname, *this, arena_player_name);

		static long read_offset = 0; // 前回読み終わった正確なバイト位置

		while (true) {
			// ロックなし・バイナリモードで開く
			FILE* fp = fopen(fname, "rb");
			if (fp != NULL) {
				fseek(fp, read_offset, SEEK_SET);

				if (fgets(in_str, FRAME, fp) != NULL) {
					size_t len = strlen(in_str);

					// 末尾が改行（\n）で終わっている＝相手の書き込みが完了している
					if (len > 0 && in_str[len - 1] == '\n') {

						// 【修正ポイント】空行でも必ず次回位置を更新し、無限ループを防ぐ
						read_offset = ftell(fp);

						// 改行コード（\r や \n）を取り除く
						while (len > 0 && (in_str[len - 1] == '\n' || in_str[len - 1] == '\r')) {
							in_str[len - 1] = '\0';
							len--;
						}

						// 文字が入っている有効なコマンドならループを抜ける
						if (len > 0) {
							fclose(fp);
							break;
						}
						// もし空行だった場合は、抜けない（fpを閉じて次の行を読みに行く）
					}
				}
				fclose(fp);
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
	}
	else {
		if (fgets(in_str, FRAME, stdin) == NULL) {
			return NULL;
		}
	}

	return in_str;
}

void GTP::Arena_Output_Data(const char* cmd, int target_player)
{
	char fname[16];
	// arena_player_name ではなく、渡された target_player を使う
	get_gtp_file_name(fname, *this, target_player);

	while (true) {
		FILE* fp = fopen(fname, "a");
		if (fp != NULL) {
			if (lock_file(fp) == 0) {
				fprintf(fp, "%s", cmd);
				fflush(fp);
				unlock_file(fp);
				fclose(fp);
				break;
			}
			fclose(fp);
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
}
int GTP::X_char_int(char c)
{
	return c - '`';
}
char GTP::X_int_char(int i)
{
	return i + '@';
}

void GTP::Y_int_char(char* buffer, int i)
{
	sprintf(buffer, "%d", i);
}

int GTP::play_koma_type_char_int(string koma_name_str)
{
	for (int i = 0; i < koma_type_quantity; i++)
	{
		if (koma_name_str == koma_command_name[i])
			return koma_board_object_number[i];
		else if ((game_select == GM_OTHELLO || game_select == GM_IGO || game_select == GM_GOMOKU || game_select == GM_CONNECT_FOUR) &&
			(koma_name_str == "b" || koma_name_str == "w")) //過去バージョンとの対戦のため
			return koma_board_object_number[0];
	}
	return KD_ERROR;
}


bool GTP::Output_Data(const char* fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	std::vfprintf(stdout, fmt, ap);  // 標準出力に書き出す
	va_end(ap);
	return true;
}

bool GTP::Error_Data(const char* fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	std::vfprintf(stderr, fmt, ap);  // 標準エラー出力に書き出す
	va_end(ap);
	return true;
}

void GTP::reset_legal_board()
{
	legal_board.clear();
	legal_board.resize(board_max_size());
	for (int y = 1; y <= height; y++)
		//for (int y = 1; y <= this->height; y++)
	{
		for (int x = 1; x <= width; x++)
			//for (int x = 1; x <= this->width; x++)
		{
			legal_board[xy_to_pos(x, y)] = '.';
		}
	}
}

void GTP::set_legal_board(TE cand_mov)
{
	for (int x = 1; x <= width; x++)
	{
		for (int y = 1; y <= height; y++)
		{
			if ( is_tm(cand_mov.get_from_pos()) )
			{
				for (int a = 0; a < play_comand_additional_information_quantity; a++) {
					cand_mov.TM_set(cand_mov.get_player_name(), cand_mov.get_koma_type(), x, y, play_comand_additional_information[a]);
					if (legal(cand_mov, false))
					{
						legal_board[xy_to_pos(x, y)] = '@';
						break;
					}
					else
					{
						legal_board[xy_to_pos(x, y)] = '.';
					}
				}
			}
			else
			{
				for (int a = 0; a < play_comand_additional_information_quantity; a++) {
					cand_mov.set(cand_mov.get_player_name(), cand_mov.get_koma_type(), cand_mov.get_from_pos_x(), cand_mov.get_from_pos_y(), x, y, play_comand_additional_information[a]);
					if (legal(cand_mov,false))
					{
						legal_board[xy_to_pos(x, y)] = '@';
						break;
					}
					/*
					else if (special_not_legal != NULL) {
						legal_board[GET_POINT(x, y)] = '@';
						special_not_legal = NULL;
						break;
					}
					*/
					else
					{
						/*
						if (illegal_id == 14) {
							fprintf(stderr, "(%d)\n", (int)play_comand_additional_information.size());
							fprintf(stderr,"pcai(%d)=%c\n",a,play_comand_additional_information[a]);
						}
						*/
						legal_board[xy_to_pos(x, y)] = '.';
					}
				}
			}
		}
	}
	//fprintf(stderr, "exit\n");
}

void GTP::Print_legal_board()
{
	bool can_take_corner = false;

	for (int y = 1; y <= height; y++)
	{
		for (int x = 1; x <= width; x++)
		{
			if (legal_board[xy_to_pos(x, y)] == '@')
			{
				printf("%c ", legal_board[xy_to_pos(x, y)]);
				printf(" ");

				if ((x == 1 || x == width) && (y == 1 || y == height))
				{
					can_take_corner = true;
				}
			}
			else if (get_koma_type_from_board(xy_to_pos(x, y)) != EMPTY)
			{
				printf("%d ", get_koma_type_from_board(xy_to_pos(x, y)));
				if (get_koma_type_from_board(xy_to_pos(x, y)) < 10)
					printf(" ");
			}
			else
			{
				printf(". ");
				printf(" ");
			}
		}
		printf("\n");
	}
	printf("\n");

	if (can_take_corner)
	{
		std::fprintf(stderr, "\n★村上村上村上 角が取れます！\n\n");
	}
}
