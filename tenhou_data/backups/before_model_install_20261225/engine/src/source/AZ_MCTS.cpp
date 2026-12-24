#include"AZ_MCTS.h"

#if TF_MODE

using namespace std;

#define DEBUG_AZ 0
#define DEBUGLOW_AZ 0

#if DEBUG_AZ
bool pass_flag = false;
#endif

#if DEBUGLOW_AZ
#define MAX_LOOP 100
#endif

int AZ_MCTS::MLPredict(int lv, int player_name, TE* pmov, int& leaf)
{

	TE cond_mov;

	leaf++;

	vector <TE> legal_te;


	cond_mov.set_PASS(player_name);
	if (legal(cond_mov, false)) {
		legal_te.push_back(cond_mov);
	}

	if (tm_put_te_all_permission_flag) {
		//手持ちからの着手に関する着手可能手を列挙(持ち駒の制限なし)
		for (int koma_type = 1; koma_type <= koma_type_quantity; koma_type++) {
			for (int x = 1; x <= width; x++) {
				for (int y = 1; y <= height; y++) {
					for (int i = 0; i < play_comand_additional_information_quantity; i++) {
						//TM_set_TE(&cond_mov, x, y, koma_type, player_name, play_comand_additional_information[i]);
						cond_mov.TM_set(player_name, koma_type, x, y, play_comand_additional_information[i]);
						if (legal(cond_mov, false)) {
							legal_te.push_back(cond_mov);
						}
					}
				}
			}
		}
	}

	std::unique_ptr<float[]> data_in(new float[width * height]); // スマートポインタ
	//float* data = new float[1 * width * height];
	//float *output = new float[get_action_size() + 1]; // psss + v
	vector<float> data_out;
	data_out.resize(get_action_size() + 1); // p + v

	set_nn_input(player_name, data_in.get());
	run_model(tfp_model, data_in.get(), data_out, width, height, get_action_size());

	int idx = 0;
	int bx = 0;
	int by = 0;
	float bcost = -1.0;
	for (int y = 1; y <= height; y++) {
		for (int x = 1; x <= width; x++) {
			if (data_out[idx] > bcost) {
				bx = x;
				by = y;
				bcost = data_out[idx];
				//fprintf(stderr, "(%d %d)=%f\n", bx, by,bcost);
			}
			idx++;
		}
	}

	//delete[] data;
	//delete[] output;

	int koma_type = 1; // DISC オセロ限定

	if (data_out[width * height] > bcost) { // pass
		cond_mov.set_PASS(player_name);
	}	else {
		cond_mov.TM_set(player_name, koma_type, bx, by, play_comand_additional_information[0]); // 将棋は additional information をちゃんと渡す必要あり
	}
	if (legal(cond_mov, false)) {
		*pmov = cond_mov;
#if DEBUGLOW_AZ
		fprintf(stderr, "%d(%d %d)\n", pmov->get_player_name(), pmov->get_to_pos_x(), pmov->get_to_pos_y());
#endif
		return 0;
	}

	static thread_local mt19937_64 get_rand_mt(random_device{}());
	shuffle(legal_te.begin(), legal_te.end(), get_rand_mt);

	*pmov = legal_te[0];
#if DEBUGLOW_AZ
	fprintf(stderr, "RNDOM %d(%d %d)\n", pmov->get_player_name(), pmov->get_to_pos_x(), pmov->get_to_pos_y());
#endif
	return 1;
}

int AZ_MCTS::getActionProb(AZ_HASH& azh, int player_name, TE* pmov, int depth, int level, int ordering, int ordering_depth)
{

	for (int i = 0; i < depth; i++) {
#if DEBUG_AZ
		std::fprintf(stderr, "search %d\n", i);
#endif
#if DEBUGLOW_AZ
		std::fprintf(stderr, "%d ", i);
#endif
		if (ordering == 2) {
			AZ_MCTS tmp_bd = *this;
			tmp_bd.search_no_recursive(azh, player_name, level); //再帰呼び出しなしの場合は要初期盤面リセット
		}
		else if (ordering == 1) {
			search_nr_parallel(azh, player_name, level, ordering_depth); //盤面リセットは関数内で実施
		}
		else if (ordering == 0) {
			search_nrp_bulk(azh, player_name, level, ordering_depth); //盤面リセットは関数内で実施
		}
		else {
			search(azh, player_name, level);
		}
	}
#if DEBUG_AZ
	std::fprintf(stderr, "search end\n");
#endif

	string s = get_board_string(player_name);

	vector<int> counts;
	counts.resize(get_action_size());

	int sum = 0;
	int maxn = 0;

	for (int a = 0; a < get_action_size(); a++) {
		auto itr = azh.Nsa.find(add_action_string(s,a));
		if (itr != azh.Nsa.end() ) {
			counts[a] = itr->second; // first が key, second が値
			if (maxn < counts[a]) {
				maxn = counts[a];
			}
		}
		else {
			counts[a] = 0;
		}
#if DEBUG_AZ
		std::fprintf(stderr, "%d", counts[a]);
#endif;
		sum += counts[a];
	}
#if DEBUG_AZ
	std::fprintf(stderr, "\n");
#endif;

	int best_a = -1;
	/*  デバッグ用ダミーコード
	for (int a = 0; a < get_action_size(); a++) {
		if (counts[a] != 0) {
			best_a = a;
			break;
		}
	}
*/

#if DEBUG_AZ
	std::fprintf(stderr, "start sel\n");
#endif
	vector<int> cond_pos;

	if (azh.num_episode < tempThreshold) {
		for (int a = 0; a < get_action_size(); a++) {
			if (counts[a] == maxn) {
#if DEBUG_AZ
				std::fprintf(stderr, "%d ",a);
#endif
				cond_pos.push_back(a);
			}
		}
#if DEBUG_AZ
		std::fprintf(stderr, "cnum");
		std::fprintf(stderr, "cnum=%d", (int)cond_pos.size());
#endif
		std::mt19937 mt{ std::random_device{}() };
		std::uniform_int_distribution<int> dist(0, (int)cond_pos.size()-1);
		int dice = dist(mt);
		if (dice < 0 || dice >= cond_pos.size()) {
			std::fprintf(stderr, "NG\n");
			exit(0);
		}
		best_a = cond_pos[dice];
	}
	else {
		std::mt19937 mt{ std::random_device{}() };
		std::uniform_int_distribution<int> dist(1, sum);
		int sel = dist(mt);
		if (sel >= sum) {
			std::fprintf(stderr, "NG\n");
			exit(0);
		}
		for (int a = 0; a < get_action_size(); a++) {
			sel -= counts[a];
			if (sel <= 0) {
				best_a = a;
				break;
			}
		}
	}

#if DEBUG_AZ
	std::fprintf(stderr, "end sel\n");
#endif

	if (best_a == -1) {
		std::fprintf(stderr, " Error: best=%d\n", best_a);
		exit(0);
	}
#if DEBUG_AZ || DEBUGLOW_AZ
	std::fprintf(stderr, " best=%d\n", best_a);
#endif

	if (best_a == width * height) {
		pmov->set_PASS(player_name);
	}
	else {
		int x = (best_a % width) + 1;
		int y = (best_a / width) + 1;
		int koma_type = 1; // DISC オセロ限定
		pmov->TM_set(player_name, koma_type, x, y, '\0');
	}

	return 0;

}

float AZ_MCTS::search(AZ_HASH& azh, int player_name, int level)
{

	string s = get_board_string(player_name);

	auto itr_es = azh.Es.find(s);
	if (itr_es == azh.Es.end()) {
		int eval;
		check_game_end(level);
		if (ed.is_end()) {
			if (ed.get_win_player() == _1P)
				eval = -1;
			else
				eval = 1;
			eval = (player_name == value_player) ? eval : -eval;
			eval = (azh.weak_flag) ? -eval : eval;
		}
		else {
			eval = 0;
		}
		azh.Es[s] = eval; /*要最弱時の反転*/
	}
		
	if (azh.Es[s] != 0)
		return (float)-azh.Es[s];

#if DEBUG_AZ
	std::fprintf(stderr, "valids(%d) =%d %d\n", player_name, get_legal_num(_1P), get_legal_num(_2P));
#endif

	vector<float> valids;

	auto itr_ps = azh.Ps.find(s);
	if (itr_ps == azh.Ps.end()) 
	{
#if DEBUG_AZ
		std::fprintf(stderr, "run");
#endif
		std::unique_ptr<float[]> data_in(new float[width * height]); // スマートポインタ
		//float* data_in  = new float[width * height];
		//float* data_out = new float[get_action_size() + 1];
		vector<float> data_out;
		data_out.resize(get_action_size()+1); // p + v
		valids.resize(get_action_size());
		set_nn_input(player_name, data_in.get());
		run_model(tfp_model, data_in.get(), data_out, width, height, get_action_size());
		//azh.Ps[s] = data_out; // ps は python コードより1つ大きい

		azh.Ps[s] = data_out;
		//delete[] data_in;

		TE cond_mov;
		int koma_type = 1; // DISC オセロ限定
		int idx = 0;

		for (int y = 1; y <= height; y++) {
			for (int x = 1; x <= width; x++) {
				cond_mov.TM_set(player_name, koma_type, x, y, play_comand_additional_information[0]);
				if (legal(cond_mov, false)) {
					valids[idx] = 1.0;
				}
				else {
					valids[idx] = 0.0;
				}
				idx++;
			}
		}
		cond_mov.set_PASS(player_name);
		if (legal(cond_mov, false)) {
			valids[width*height] = 1.0;
		}
		else {
			valids[width * height] = 0.0;
		}

		float sum = 0;
		for (int a = 0; a < get_action_size(); a++) {
			azh.Ps[s][a] = azh.Ps[s][a] * valids[a];
			sum += azh.Ps[s][a];
		}

		if (sum > 0.0) {
			for (int a = 0; a < get_action_size(); a++) {
				azh.Ps[s][a] /= sum; // renormalize
			}
		}
		else { // 合法手の可能性が 0, 学習ミス以外ではあまり起きない事象
			fprintf(stderr, "All valid moves were masked, doing a workaround.\n");
			sum = 0.0;
			for (int a = 0; a < get_action_size(); a++) {
				azh.Ps[s][a] = azh.Ps[s][a] + valids[a];
				sum += azh.Ps[s][a];
			}
			for (int a = 0; a < get_action_size(); a++) {
				azh.Ps[s][a] /= sum;
			}
		}

#if DEBUG_AZ
		for (int a = 0; a < get_action_size(); a++) {
			fprintf(stderr, "%f ", valids[a]);
		}
		fprintf(stderr, " valids\n");
		for (int a = 0; a < get_action_size(); a++) {
			fprintf(stderr, "%f ", azh.Ps[s][a]);
		}
		fprintf(stderr, " ps\n");
#endif

		azh.Vs[s] = valids;
		azh.Ns[s] = 0;

#if DEBUG_AZ
		fprintf(stderr, "return v=%f\n", -azh.Ps[s][width * height + 1]);
#endif

		return -azh.Ps[s][width * height + 1]; // MCTS.py では-vをreturn

	}

	valids = azh.Vs[s];
	float cur_best = -FLT_MAX; // floatの最小値
	int best_act = -1;

	for (int a = 0; a < get_action_size(); a++) {
		if (valids[a] > 0.0) {
			float u;
			auto itr_qsa = azh.Qsa.find(add_action_string(s,a));
			if (itr_qsa != azh.Qsa.end()) {
				u = itr_qsa->second + (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] / (float)(1 + azh.Nsa[add_action_string(s, a)]));
			}
			else {
				u = (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] + EPS);
			}
#if DEBUG_AZ
			fprintf(stderr, "%f ",u);
#endif
			if (u > cur_best) {
				cur_best = u;
				best_act = a;
			}
		}
	}

#if DEBUG_AZ
	fprintf(stderr, "best_act = %d\n", best_act);
#endif

	int a = best_act;

	AZ_MCTS tmp_bd = *this;
	TE mov;
	int koma_type = 1; // DISC オセロ限定
	if (best_act != width * height) { // pass じゃない場合
		mov.TM_set(player_name, koma_type, (best_act%width)+1, (best_act/width)+1, play_comand_additional_information[0]); // 将棋は additional information をちゃんと渡す必要あり
		tmp_bd.put_TE(mov);
	}

#if DEBUG_AZ
	//tmp_bd.Print_Board();
#endif

	float v = tmp_bd.search(azh, OPPONENT_PLAYER(player_name), level); // 再帰呼び出し(初ノードまで)

	string sa = add_action_string(s, a);

	auto itr_qsa = azh.Qsa.find(sa);
	if (itr_qsa != azh.Qsa.end()) {
		azh.Qsa[sa] = ((float)azh.Nsa[sa] * azh.Qsa[sa] + v) / (float)(azh.Nsa[sa] + 1);
		azh.Nsa[sa] += 1;
	}
	else {
		azh.Qsa[sa] = v;
		azh.Nsa[sa] = 1;
	}

	azh.Ns[s] += 1;

#if DEBUG_AZ
	fprintf(stderr, "return2 v=%f\n", -v);
#endif

	return -v;
}

void AZ_MCTS::search_no_recursive(AZ_HASH& azh, int player_name, int level)
{
	vector<int> a_list;
	vector<string> s_list;

	float v = 0.0f;

	while (1) {

		string s = get_board_string(player_name);

		auto itr_es = azh.Es.find(s);

#if DEBUG_AZ
		check_game_end(level);
		fprintf(stderr, "end = %d\n", ed.is_end());
		fprintf(stderr, "      %d %d\n", check_legal_exist(_1P, false), check_legal_exist(_2P, false));
		if (itr_es == azh.Es.end()) {
			fprintf(stderr, "itr_es is end\n");
		}
#endif

		if (itr_es == azh.Es.end()) {
			int eval;
			check_game_end(level);
			if (ed.is_end()) {
				if (ed.get_win_player() == _1P)
					eval = -1;
				else
					eval = 1;
				eval = (player_name == value_player) ? eval : -eval;
				eval = (azh.weak_flag) ? -eval : eval;
			}
			else {
				eval = 0;
			}
			azh.Es[s] = eval; /*要最弱時の反転*/
		}

		//if (azh.Es[s] != 0)
		//	return (float)-azh.Es[s];
		if (azh.Es[s] != 0) {
			v = (float)-azh.Es[s];
			break;
		}

#if DEBUG_AZ
		std::fprintf(stderr, "valids(%d) =%d %d\n", player_name, get_legal_num(_1P), get_legal_num(_2P));
#endif

		vector<float> valids;

		auto itr_ps = azh.Ps.find(s);
		if (itr_ps == azh.Ps.end())
		{
#if DEBUG_AZ
			std::fprintf(stderr, "run");
#endif
			std::unique_ptr<float[]> data_in(new float[width * height]); // スマートポインタ
			//float* data_in  = new float[width * height];
			//float* data_out = new float[get_action_size() + 1];
			vector<float> data_out;
			data_out.resize(get_action_size() + 1); // p + v
			valids.resize(get_action_size());
			set_nn_input(player_name, data_in.get());
			run_model(tfp_model, data_in.get(), data_out, width, height, get_action_size());
			//azh.Ps[s] = data_out; // ps は python コードより1つ大きい

			azh.Ps[s] = data_out;
			//delete[] data_in;

			TE cond_mov;
			int koma_type = 1; // DISC オセロ限定
			int idx = 0;

			for (int y = 1; y <= height; y++) {
				for (int x = 1; x <= width; x++) {
					cond_mov.TM_set(player_name, koma_type, x, y, play_comand_additional_information[0]);
					if (legal(cond_mov, false)) {
						valids[idx] = 1.0;
					}
					else {
						valids[idx] = 0.0;
					}
					idx++;
				}
			}
			cond_mov.set_PASS(player_name);
			if (legal(cond_mov, false)) {
				valids[width * height] = 1.0;
			}
			else {
				valids[width * height] = 0.0;
			}

			float sum = 0;
			for (int a = 0; a < get_action_size(); a++) {
				azh.Ps[s][a] = azh.Ps[s][a] * valids[a];
				sum += azh.Ps[s][a];
			}

			if (sum > 0.0) {
				for (int a = 0; a < get_action_size(); a++) {
					azh.Ps[s][a] /= sum; // renormalize
				}
			}
			else { // 合法手の可能性が 0, 学習ミス以外ではあまり起きない事象
				fprintf(stderr, "All valid moves were masked, doing a workaround.\n");
				sum = 0.0;
				for (int a = 0; a < get_action_size(); a++) {
					azh.Ps[s][a] = azh.Ps[s][a] + valids[a];
					sum += azh.Ps[s][a];
				}
				for (int a = 0; a < get_action_size(); a++) {
					azh.Ps[s][a] /= sum;
				}
			}

			azh.Vs[s] = valids;
			azh.Ns[s] = 0;

#if DEBUG_AZ
			fprintf(stderr, "return v=%f\n", -azh.Ps[s][width * height + 1]);
#endif

			//return -azh.Ps[s][width * height + 1]; // MCTS.py では-vをreturn
			v = -azh.Ps[s][width * height + 1];
			break;

		}

		valids = azh.Vs[s];
		float cur_best = -FLT_MAX; // floatの最小値
		int best_act = -1;

		for (int a = 0; a < get_action_size(); a++) {
			if (valids[a] > 0.0) {
				float u;
				auto itr_qsa = azh.Qsa.find(add_action_string(s, a));
				if (itr_qsa != azh.Qsa.end()) {
					u = itr_qsa->second + (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] / (float)(1 + azh.Nsa[add_action_string(s, a)]));
				}
				else {
					u = (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] + EPS);
				}
#if DEBUG_AZ
				fprintf(stderr, "%f ", u);
#endif
				if (u > cur_best) {
					cur_best = u;
					best_act = a;
				}
			}
		}

#if DEBUG_AZ
		fprintf(stderr, "best_act = %d\n", best_act);
#endif

		int a = best_act;

		//AZ_MCTS tmp_bd = *this;
		TE mov;
		int koma_type = 1; // DISC オセロ限定
		if (best_act != width * height) { // pass じゃない場合
			mov.TM_set(player_name, koma_type, (best_act % width) + 1, (best_act / width) + 1, play_comand_additional_information[0]); // 将棋は additional information をちゃんと渡す必要あり
			put_TE(mov);
#if DEBUG_AZ
			pass_flag = false;
#endif
		}
#if DEBUG_AZ
		else {
			pass_flag = true;
			Print_Board(0, *this);
		}
#endif

		a_list.push_back(a);
		s_list.push_back(s);

		//float v = tmp_bd.search(azh, OPPONENT_PLAYER(player_name), level); // 再帰呼び出し(初ノードまで)
		player_name = get_next_player(player_name);
	}

	while (a_list.size() > 0) {

		int a = a_list.back();
		a_list.pop_back();

		string s = s_list.back();
		s_list.pop_back();

		string sa = add_action_string(s, a);

		auto itr_qsa = azh.Qsa.find(sa);
		if (itr_qsa != azh.Qsa.end()) {
			azh.Qsa[sa] = ((float)azh.Nsa[sa] * azh.Qsa[sa] + v) / (float)(azh.Nsa[sa] + 1);
			azh.Nsa[sa] += 1;
		}
		else {
			azh.Qsa[sa] = v;
			azh.Nsa[sa] = 1;
		}

		azh.Ns[s] += 1;

#if DEBUG_AZ
		fprintf(stderr, "return2 v=%f\n", -v);
#endif

		//return -v;
		v = -v;
	}
}

void AZ_MCTS::search_nr_parallel(AZ_HASH& azh, int player_name, int level, int pnum)
{
	vector<RULES_and_MAKE_MOVE> cb_pal;
	vector<int> pn_pal;

	for (int num = 0; num < pnum; num++) {
		cb_pal.push_back(*this); // 並列数だけ盤面コピー
		pn_pal.push_back(player_name); // 並列数だけ player_nameコピー
	}

	//vector<int> a_list;
	//vector<string> s_list;

	vector<vector<int>> ap_list;
	vector<vector<string>> sp_list;

	ap_list.resize(pnum);
	sp_list.resize(pnum);

	vector<bool> b_flag(pnum, FALSE);
	int bnum = 0;

	//float v = 0.0f;
	vector<float> vp(pnum, 0.0f);

#if DEBUGLOW_AZ
	int loop_num = 0;
#endif

	while (1) {

		vector<string> sp;

#if DEBUGLOW_AZ
		fprintf(stderr, "1");
		loop_num++;
#endif
		for (int pidx = 0; pidx < pnum; pidx++) { //終局判定に関わる部分を複数局面分処理（ループ１）

			string s = cb_pal[pidx].get_board_string(pn_pal[pidx]);
			sp.push_back(s);

			if (b_flag[pidx])
				continue;

			auto itr_es = azh.Es.find(s);

			if (itr_es == azh.Es.end()) {
				int eval;
				cb_pal[pidx].check_game_end(level);
				if (cb_pal[pidx].ed.is_end()) {
					if (cb_pal[pidx].ed.get_win_player() == _1P)
						eval = -1;
					else
						eval = 1;
					eval = (pn_pal[pidx] == value_player) ? eval : -eval; // value_playerは実行中不変
					eval = (azh.weak_flag) ? -eval : eval;
				}
				else {
					eval = 0;
				}
				azh.Es[s] = eval;
			}

			//if (azh.Es[s] != 0)
			//	return (float)-azh.Es[s];
			if (azh.Es[s] != 0) {
				//v = (float)-azh.Es[s];
				vp[pidx] = (float)-azh.Es[s];
				//break;
				b_flag[pidx] = TRUE;
				bnum += 1;
			}

		}

		if (bnum >= pnum) //全ての局面が終局あるいは leafノードなら終了
			break;

		bool predict_flag = FALSE; //今回のループで predict を実行しているかどうか
		vector<vector<float>> data_out;

#if DEBUGLOW_AZ
		fprintf(stderr, "2");
		if (loop_num > MAX_LOOP) {
			for (int pidx = 0; pidx < pnum; pidx++) {
				Print_Board(0, cb_pal[pidx]);
			}
			for (int pidx = 0; pidx < pnum; pidx++) {
				fprintf(stderr,"%d ", pn_pal[pidx]);
			}
			fprintf(stderr, "\n");
			for (int pidx = 0; pidx < pnum; pidx++) {
				fprintf(stderr, "%d ", (int)b_flag[pidx]);
			}
			fprintf(stderr, "(%d)\n", bnum);
			for (int pidx = 0; pidx < pnum; pidx++) {
				string s = sp[pidx];
				fprintf(stderr, "%s\n", s.c_str());
				auto itr_ps = azh.Ps.find(s);
				if (itr_ps != azh.Ps.end())
				{
					vector<float> valids;
					valids = azh.Vs[s];
					for (int a = 0; a < get_action_size(); a++) {
						fprintf(stderr, "%1.0f ", valids[a]);
					}
					fprintf(stderr, "\n");
				}
				else
				{
					fprintf(stderr, "(%d)No map\n", pidx);
				}
			}
		}
		if (loop_num > MAX_LOOP + 2) {
			exit(1);
		}
#endif

		for (int pidx = 0; pidx < pnum; pidx++) { //終局判定以外を複数局面分処理（ループ２）

			if (b_flag[pidx]) //終局もしくはleaf_node なら次へ
				continue;

			string s = sp[pidx];

			vector<float> valids;
			valids.resize(get_action_size());

			auto itr_ps = azh.Ps.find(s);
			if (itr_ps == azh.Ps.end())
			{

				if (!predict_flag) {

					std::unique_ptr<float[]> data_in(new float[pnum * width * height]); // スマートポインタ
					data_out.resize(pnum);
					for (int tmp_idx = 0; tmp_idx < pnum; tmp_idx++) {
						data_out[tmp_idx].resize(get_action_size() + 1); // p + v
					}
					for (int tmp_idx = 0; tmp_idx < pnum; tmp_idx++) {
						cb_pal[tmp_idx].set_nn_input(pn_pal[tmp_idx], data_in.get() + (tmp_idx * width * height));
					}
					run_model(tfp_model, data_in.get(), data_out, width, height, get_action_size(), pnum);
					predict_flag = TRUE;
				}
				azh.Ps[s] = data_out[pidx];

				TE cond_mov;
				int koma_type = 1; // DISC オセロ限定
				int idx = 0;

				for (int y = 1; y <= height; y++) {
					for (int x = 1; x <= width; x++) {
						cond_mov.TM_set(pn_pal[pidx], koma_type, x, y, play_comand_additional_information[0]);
						if (cb_pal[pidx].legal(cond_mov, false)) {
							valids[idx] = 1.0;
						}
						else {
							valids[idx] = 0.0;
						}
						idx++;
					}
				}
				cond_mov.set_PASS(pn_pal[pidx]);
				if (cb_pal[pidx].legal(cond_mov, false)) {
					valids[width * height] = 1.0;
#if DEBUGLOW_AZ
					for (int a = 0; a < width * height; a++) {
						if (valids[a] >= 0.5) {
							fprintf(stderr, "Error: %f(%d) pidx=%d pl=%d\n", valids[a], a, pidx, pn_pal[pidx]);
							Print_Board(0, cb_pal[pidx]);
							exit(1);
						}
					}
#endif
				}
				else {
					valids[width * height] = 0.0;
				}

				float sum = 0;
				for (int a = 0; a < get_action_size(); a++) {
					azh.Ps[s][a] = azh.Ps[s][a] * valids[a];
					sum += azh.Ps[s][a];
				}

				if (sum > 0.0) {
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] /= sum; // renormalize
					}
				}
				else { // 合法手の可能性が 0, 学習ミス以外ではあまり起きない事象
					fprintf(stderr, "All valid moves were masked, doing a workaround.\n");
					sum = 0.0;
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] = azh.Ps[s][a] + valids[a];
						sum += azh.Ps[s][a];
					}
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] /= sum;
					}
				}

				azh.Vs[s] = valids;
				azh.Ns[s] = 0;
				//return -azh.Ps[s][width * height + 1]; // MCTS.py では-vをreturn
				vp[pidx] = -azh.Ps[s][width * height + 1];
				//break;
				b_flag[pidx] = TRUE;
				bnum += 1;
				if (bnum >= pnum) //2重ループを抜ける(元のコードだと while に対する breakなので for文はもちろんwhile文も抜ける必要がある)
					break;
				else
					continue;
			}

			valids = azh.Vs[s];

#if DEBUGLOW_AZ
			if (loop_num > MAX_LOOP) {
				fprintf(stderr, "%d ", pidx);
				for (int a = 0; a < get_action_size(); a++) {
					fprintf(stderr, "%1.0f ", valids[a]);
				}
				fprintf(stderr, "\n");
			}
#endif
\

			float cur_best = -FLT_MAX; // floatの最小値
			int best_act = -1;

			for (int a = 0; a < get_action_size(); a++) {
				if (valids[a] > 0.0) {
					float u;
					auto itr_qsa = azh.Qsa.find(add_action_string(s, a));
					if (itr_qsa != azh.Qsa.end()) {
						u = itr_qsa->second + (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] / (float)(1 + azh.Nsa[add_action_string(s, a)]));
					}
					else {
						u = (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] + EPS);
				}
#if DEBUG_AZ
					fprintf(stderr, "%f ", u);
#endif
					if (u > cur_best) {
						cur_best = u;
						best_act = a;
					}
				}
			}

#if DEBUG_AZ
			fprintf(stderr, "best_act = %d p = %d\n", best_act, pn_pal[pidx]);
#endif

			int a = best_act;

			//AZ_MCTS tmp_bd = *this;
			TE mov;
			int koma_type = 1; // DISC オセロ限定
			if (best_act != width * height) { // pass じゃない場合
				mov.TM_set(pn_pal[pidx], koma_type, (best_act % width) + 1, (best_act / width) + 1, play_comand_additional_information[0]); // 将棋は additional information をちゃんと渡す必要あり
				cb_pal[pidx].put_TE(mov);
#if DEBUG_AZ
				pass_flag = false;
				fprintf(stderr, " pidx = %d\n", pidx);
				Print_Board(0, cb_pal[pidx]);
#endif
			}
#if DEBUG_AZ
			else {
				pass_flag = true;
				fprintf(stderr, " pidx = %d\n", pidx);
				Print_Board(0, cb_pal[pidx]);
			}
#endif

			ap_list[pidx].push_back(a);
			sp_list[pidx].push_back(s);

			//float v = tmp_bd.search(azh, OPPONENT_PLAYER(player_name), level); // 再帰呼び出し(初ノードまで)
			pn_pal[pidx] = get_next_player(pn_pal[pidx]);
		}
		if (bnum >= pnum)
			break;

	}

	for (int pidx = 0; pidx < pnum; pidx++) {

		float v = vp[pidx];

		while (ap_list[pidx].size() > 0) {

			int a = ap_list[pidx].back();
			ap_list[pidx].pop_back();

			string s = sp_list[pidx].back();
			sp_list[pidx].pop_back();

			string sa = add_action_string(s, a);

			auto itr_qsa = azh.Qsa.find(sa);
			if (itr_qsa != azh.Qsa.end()) {
				azh.Qsa[sa] = ((float)azh.Nsa[sa] * azh.Qsa[sa] + v) / (float)(azh.Nsa[sa] + 1);
				azh.Nsa[sa] += 1;
			}
			else {
				azh.Qsa[sa] = v;
				azh.Nsa[sa] = 1;
			}

			azh.Ns[s] += 1;

#if DEBUG_AZ
			fprintf(stderr, "return2 v=%f\n", -v);
#endif

			//return -v;
			v = -v;
		}
	}
}

void AZ_MCTS::search_nrp_bulk(AZ_HASH& azh, int player_name, int level, int pnum)
{
	vector<RULES_and_MAKE_MOVE> cb_pal;
	vector<int> pn_pal;

	for (int num = 0; num < pnum; num++) {
		cb_pal.push_back(*this); // 並列数だけ盤面コピー
		pn_pal.push_back(player_name); // 並列数だけ player_nameコピー
	}

	//vector<int> a_list;
	//vector<string> s_list;

	vector<vector<int>> ap_list;
	vector<vector<string>> sp_list;

	ap_list.resize(pnum);
	sp_list.resize(pnum);

	vector<bool> e_flag(pnum, FALSE); //idx番目の盤面が 終局 していれば True まだなら False
	vector<bool> l_flag(pnum, FALSE); //idx番目の盤面が leaf なら True まだなら False
	int e_num = 0;
	int l_num = 0;

	//float v = 0.0f;
	vector<float> vp(pnum, 0.0f);

#if DEBUGLOW_AZ
	int loop_num = 0;
#endif

	while (1) {

		vector<string> sp;

#if DEBUGLOW_AZ
		fprintf(stderr, "1");
		loop_num++;
#endif
		for (int pidx = 0; pidx < pnum; pidx++) { //終局判定に関わる部分を複数局面分処理（ループ１）

			string s = cb_pal[pidx].get_board_string(pn_pal[pidx]);
			sp.push_back(s);

			if (e_flag[pidx])
				continue;

			auto itr_es = azh.Es.find(s);

			if (itr_es == azh.Es.end()) {
				int eval;
				cb_pal[pidx].check_game_end(level);
				if (cb_pal[pidx].ed.is_end()) {
					if (cb_pal[pidx].ed.get_win_player() == _1P)
						eval = -1;
					else
						eval = 1;
					eval = (pn_pal[pidx] == value_player) ? eval : -eval; // value_playerは実行中不変
					eval = (azh.weak_flag) ? -eval : eval;
				}
				else {
					eval = 0;
				}
				azh.Es[s] = eval;
			}

			//if (azh.Es[s] != 0)
			//	return (float)-azh.Es[s];
			if (azh.Es[s] != 0) {
				//v = (float)-azh.Es[s];
				vp[pidx] = (float)-azh.Es[s];
				//break;
				e_flag[pidx] = TRUE;
				e_num += 1;
			}

		}

		if ((e_num+l_num) >= pnum) //全ての局面が終局あるいは leafノードなら終了
			break;

		bool predict_flag = FALSE; //今回のループで predict を実行しているかどうか
		vector<vector<float>> data_out;

#if DEBUGLOW_AZ
		fprintf(stderr, "2");
		if (loop_num > MAX_LOOP) {
			for (int pidx = 0; pidx < pnum; pidx++) {
				Print_Board(0, cb_pal[pidx]);
			}
			for (int pidx = 0; pidx < pnum; pidx++) {
				fprintf(stderr, "%d ", pn_pal[pidx]);
			}
			fprintf(stderr, "\n");
			for (int pidx = 0; pidx < pnum; pidx++) {
				fprintf(stderr, "%d ", (int)e_flag[pidx]);
			}
			fprintf(stderr, "(%d)\n", bnum);
			for (int pidx = 0; pidx < pnum; pidx++) {
				fprintf(stderr, "%d ", (int)l_flag[pidx]);
			}
			fprintf(stderr, "(%d)\n", bnum);
			for (int pidx = 0; pidx < pnum; pidx++) {
				string s = sp[pidx];
				fprintf(stderr, "%s\n", s.c_str());
				auto itr_ps = azh.Ps.find(s);
				if (itr_ps != azh.Ps.end())
				{
					vector<float> valids;
					valids = azh.Vs[s];
					for (int a = 0; a < get_action_size(); a++) {
						fprintf(stderr, "%1.0f ", valids[a]);
					}
					fprintf(stderr, "\n");
				}
				else
				{
					fprintf(stderr, "(%d)No map\n", pidx);
				}
			}
		}
		if (loop_num > MAX_LOOP + 2) {
			exit(1);
		}
#endif

		for (int pidx = 0; pidx < pnum; pidx++) { //終局判定以外を複数局面分処理（ループ２）

			if ((e_num + l_num) >= pnum) //全ての局面が終局あるいはleafなら終了
				break;
			else if (e_flag[pidx]) //終局なら次へ
				continue;
			else if (l_flag[pidx] && (!predict_flag)) // leafかつ参照前なら次へ
				continue;

			string s = sp[pidx];

			vector<float> valids;
			valids.resize(get_action_size());

			auto itr_ps = azh.Ps.find(s);
			if (itr_ps == azh.Ps.end())
			{
				l_flag[pidx] = TRUE;
				l_num += 1;
				if ((e_num + l_num) < pnum) // 一括参照できるまでは待機
					continue;

				if (!predict_flag) {

					std::unique_ptr<float[]> data_in(new float[pnum * width * height]); // スマートポインタ
					data_out.resize(pnum);
					for (int tmp_idx = 0; tmp_idx < pnum; tmp_idx++) {
						data_out[tmp_idx].resize(get_action_size() + 1); // p + v
					}
					for (int tmp_idx = 0; tmp_idx < pnum; tmp_idx++) {
						cb_pal[tmp_idx].set_nn_input(pn_pal[tmp_idx], data_in.get() + (tmp_idx * width * height));
					}
					run_model(tfp_model, data_in.get(), data_out, width, height, get_action_size(), pnum);
					predict_flag = TRUE;
				}
				azh.Ps[s] = data_out[pidx];

				TE cond_mov;
				int koma_type = 1; // DISC オセロ限定
				int idx = 0;

				for (int y = 1; y <= height; y++) {
					for (int x = 1; x <= width; x++) {
						cond_mov.TM_set(pn_pal[pidx], koma_type, x, y, play_comand_additional_information[0]);
						if (cb_pal[pidx].legal(cond_mov, false)) {
							valids[idx] = 1.0;
						}
						else {
							valids[idx] = 0.0;
						}
						idx++;
					}
				}
				cond_mov.set_PASS(pn_pal[pidx]);
				if (cb_pal[pidx].legal(cond_mov, false)) {
					valids[width * height] = 1.0;
#if DEBUGLOW_AZ
					for (int a = 0; a < width * height; a++) {
						if (valids[a] >= 0.5) {
							fprintf(stderr, "Error: %f(%d) pidx=%d pl=%d\n", valids[a], a, pidx, pn_pal[pidx]);
							Print_Board(0, cb_pal[pidx]);
							exit(1);
						}
					}
#endif
				}
				else {
					valids[width * height] = 0.0;
				}

				float sum = 0;
				for (int a = 0; a < get_action_size(); a++) {
					azh.Ps[s][a] = azh.Ps[s][a] * valids[a];
					sum += azh.Ps[s][a];
				}

				if (sum > 0.0) {
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] /= sum; // renormalize
					}
				}
				else { // 合法手の可能性が 0, 学習ミス以外ではあまり起きない事象
					fprintf(stderr, "All valid moves were masked, doing a workaround.\n");
					sum = 0.0;
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] = azh.Ps[s][a] + valids[a];
						sum += azh.Ps[s][a];
					}
					for (int a = 0; a < get_action_size(); a++) {
						azh.Ps[s][a] /= sum;
					}
				}

				azh.Vs[s] = valids;
				azh.Ns[s] = 0;
				//return -azh.Ps[s][width * height + 1]; // MCTS.py では-vをreturn
				vp[pidx] = -azh.Ps[s][width * height + 1];
				//break;

				if ( (e_num + l_num) >= pnum) //2重ループを抜ける(元のコードだと while に対する breakなので for文はもちろんwhile文も抜ける必要がある)
					break;
				else
					continue;
			}

			valids = azh.Vs[s];

#if DEBUGLOW_AZ
			if (loop_num > MAX_LOOP) {
				fprintf(stderr, "%d ", pidx);
				for (int a = 0; a < get_action_size(); a++) {
					fprintf(stderr, "%1.0f ", valids[a]);
				}
				fprintf(stderr, "\n");
			}
#endif
			\

				float cur_best = -FLT_MAX; // floatの最小値
			int best_act = -1;

			for (int a = 0; a < get_action_size(); a++) {
				if (valids[a] > 0.0) {
					float u;
					auto itr_qsa = azh.Qsa.find(add_action_string(s, a));
					if (itr_qsa != azh.Qsa.end()) {
						u = itr_qsa->second + (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] / (float)(1 + azh.Nsa[add_action_string(s, a)]));
					}
					else {
						u = (CPUCT)*azh.Ps[s][a] * (float)sqrt((double)azh.Ns[s] + EPS);
					}
#if DEBUG_AZ
					fprintf(stderr, "%f ", u);
#endif
					if (u > cur_best) {
						cur_best = u;
						best_act = a;
					}
				}
			}

#if DEBUG_AZ
			fprintf(stderr, "best_act = %d p = %d\n", best_act, pn_pal[pidx]);
#endif

			int a = best_act;

			//AZ_MCTS tmp_bd = *this;
			TE mov;
			int koma_type = 1; // DISC オセロ限定
			if (best_act != width * height) { // pass じゃない場合
				mov.TM_set(pn_pal[pidx], koma_type, (best_act % width) + 1, (best_act / width) + 1, play_comand_additional_information[0]); // 将棋は additional information をちゃんと渡す必要あり
				cb_pal[pidx].put_TE(mov);
#if DEBUG_AZ
				pass_flag = false;
				fprintf(stderr, " pidx = %d\n", pidx);
				Print_Board(0, cb_pal[pidx]);
#endif
			}
#if DEBUG_AZ
			else {
				pass_flag = true;
				fprintf(stderr, " pidx = %d\n", pidx);
				Print_Board(0, cb_pal[pidx]);
			}
#endif

			ap_list[pidx].push_back(a);
			sp_list[pidx].push_back(s);

			//float v = tmp_bd.search(azh, OPPONENT_PLAYER(player_name), level); // 再帰呼び出し(初ノードまで)
			pn_pal[pidx] = get_next_player(pn_pal[pidx]);
		}
		if ( (e_num + l_num) >= pnum)
			break;

	}

	for (int pidx = 0; pidx < pnum; pidx++) {

		float v = vp[pidx];

		while (ap_list[pidx].size() > 0) {

			int a = ap_list[pidx].back();
			ap_list[pidx].pop_back();

			string s = sp_list[pidx].back();
			sp_list[pidx].pop_back();

			string sa = add_action_string(s, a);

			auto itr_qsa = azh.Qsa.find(sa);
			if (itr_qsa != azh.Qsa.end()) {
				azh.Qsa[sa] = ((float)azh.Nsa[sa] * azh.Qsa[sa] + v) / (float)(azh.Nsa[sa] + 1);
				azh.Nsa[sa] += 1;
			}
			else {
				azh.Qsa[sa] = v;
				azh.Nsa[sa] = 1;
			}

			azh.Ns[s] += 1;

#if DEBUG_AZ
			fprintf(stderr, "return2 v=%f\n", -v);
#endif

			//return -v;
			v = -v;
		}
	}
}

string AZ_MCTS::add_action_string(string s, int action)
{

	s += ('A' + action % width); // get_board_string で使用しない文字である必要がある
	s += ('A' + action / width);

	return s;
}

#if DEBUG_AZ || DEBUGLOW_AZ

void AZ_MCTS::Print_Board(int mode, RULES_and_MAKE_MOVE& rm, FILE* fp)
{
	if (board_usage_flag) {
		int x, y, e;
		int min_x, max_x, min_y, max_y;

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
					if (rm.get_koma_type_from_board(x, y) == rm.koma_board_object_number[i])
					{
						e = 1;
#if defined(KOMA_COLOR_PRINT)
						if (rm.get_player_name_from_pnboard(x, y) == _1P)
						{
							fprintf(fp, "\x1b[36m");
							fprintf(fp, "　%s", rm.koma_display_object[i].c_str());
							fprintf(fp, "\x1b[0m");
						}
						else if (rm.get_player_name_from_pnboard(x, y) == _2P)
						{
							fprintf(fp, "\x1b[31m");
							fprintf(fp, "　%s", rm.koma_display_object[i].c_str());
							fprintf(fp, "\x1b[0m");
						}
						else
						{
							fprintf(fp, "　%s", rm.koma_display_object[i].c_str());
						}
#else
						fprintf(fp, "　%s", rm.koma_display_object[i].c_str());
#endif

					}
				}
				if (e == 0) {
					if (rm.get_koma_type_from_board(x, y) == EMPTY && rm.get_player_name_from_pnboard(x, y) == EMPTY)
						fprintf(fp, "　・");
					else if (rm.get_koma_type_from_board(x, y) == BOUND && rm.get_player_name_from_pnboard(x, y) == BOUND) {
						fprintf(fp, "　■");
					}
					else {
						fprintf(fp, "　×");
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

		/*
		fprintf(fp, "\n");
		for (y = 1; y <= height; y++)
		{
			for (x = 1; x <= width; x++) {
				fprintf(fp, "%2d", get_player_name_from_pnboard(x, y));
			}
			fprintf(fp, "\n");
		}
		fprintf(fp, "\n");
		*/

	}
	else {
		//koma_data_print(fp);
	}
}
#endif

#endif