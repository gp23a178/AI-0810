#include"AI.h"
#include"TLibTimeEva.h"
#include <atomic>
#include <chrono>
#include <thread>

using namespace std;

//#include<Windows.h>

#if IIG_MODE
float* nn_data_in;
vector<float> nn_data_out;

// 比較関数 (降順)
int cmp(const void* a, const void* b) {
	Element* x = (Element*)a;
	Element* y = (Element*)b;
	return y->value - x->value;  // 降順なので、y - x とする
}

void get_dec_order(Element* elements, vector<float>& data, int max_idx)
{
	// 構造体に値とインデックスを格納
	for (int i = 0; i < max_idx; i++) {
		elements[i].value = data[i];
		elements[i].index = i;
	}

	// qsortで降順ソート
	qsort(elements, max_idx, sizeof(Element), cmp);
}

#endif

// debug & GTP用

void dump_informatoin(AI& ai, int player_name) { //想定外エラー発生時の状況を dump
	FILE* fp_dump;

#ifdef __GNUC__
	fp_dump = fopen("log.txt", "a");
#else
	fopen_s(&fp_dump, "log.txt", "a");
#endif

	fprintf(fp_dump, "current_player=%d\n", player_name);
	ai.print_koma_data_ext(fp_dump);

	TE cond_mov_r;
	TE* cond_mov = &cond_mov_r;

	for (int pn = 0; pn < ai.get_player_num(); pn++) {
		fprintf(fp_dump, "P%d %d\n", pn + 1, ai.check_legal_exist(pn)  );
		for (int koma_size = 0; koma_size < ai.get_koma_data_size(pn); koma_size++) {
			for (int i = 0; i < ai.play_comand_additional_information_quantity; i++) {
				if (ai.board_usage_flag) {
					for (int x = 1; x <= ai.width; x++) {
						for (int y = 1; y <= ai.height; y++) {
							cond_mov->setp(pn, ai.get_koma_type(pn, koma_size), ai.get_pos(koma_size, pn), xy_to_pos(x, y), ai.play_comand_additional_information[i]);
							ai.legal(*cond_mov,false);
							if (is_tm(ai.get_pos(koma_size, pn))) {
								fprintf(fp_dump, "P%d %d(TM)->(%d %d)%c id=%d\n", cond_mov->get_player_name()+1, cond_mov->get_koma_type(),
									cond_mov->get_to_pos_x(), cond_mov->get_to_pos_y(), ai.play_comand_additional_information[i], ai.illegal_id);
							}
							else
							{
								fprintf(fp_dump, "P%d %d(%d %d)->(%d %d)%c id=%d\n", cond_mov->get_player_name()+1, cond_mov->get_koma_type(), 
									cond_mov->get_from_pos_x(), cond_mov->get_from_pos_y(), cond_mov->get_to_pos_x(), cond_mov->get_to_pos_y(), ai.play_comand_additional_information[i], ai.illegal_id);
							}
						}
					}
				}
				else
				{
					cond_mov->set(pn, ai.get_koma_type(pn, koma_size), 0, 0, 0, 0, ai.play_comand_additional_information[i]);
					ai.legal(*cond_mov,false);
					fprintf(fp_dump, "P%d %d %c id=%d\n", cond_mov->get_player_name()+1, cond_mov->get_koma_type(), ai.play_comand_additional_information[i], ai.illegal_id);
				}
			}
		}
		cond_mov->set_PASS();
		ai.legal(*cond_mov,false);
		fprintf(fp_dump, "P%d pass id=%d\n", cond_mov->get_player_name()+1, ai.illegal_id);
	}
	fclose(fp_dump);
}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::NegaScout(int depth, int player_name, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		Timeevaf.start(NS_board_hyouka);

		ValueBoard(m_level);

		Timeevaf.end(NS_board_hyouka);

		//デバッグ
		//printf("評価値＝%d\nplayir =%d", eval, player_name);
		//Print_Board();

		//計算された評価値を返す
		return ed.get_value();
	}
	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	Timeevaf.start(NS_kouho_list);
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);
	Timeevaf.end(NS_kouho_list);

	//デバッグ
	//printf("評価値＝%d\nplayir =%d", eval, player_name);
	//Print_Board();

	Timeevaf.start(NS_shuffle);
	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}
	Timeevaf.end(NS_shuffle);
	
	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー
		Timeevaf.start(NS_kasou_copy);
		Timeevaf.end(NS_kasou_copy);

		//TE movに記録された手で仮想盤面に着手する
		Timeevaf.start(NS_put_TE);
		put_TE(mov, true);
		Timeevaf.end(NS_put_TE);
		//着手した仮想ボードが終局しているかを判定
		Timeevaf.start(NS_Game_end);
		check_game_end(m_level);
		Timeevaf.end(NS_Game_end);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			/* 旧バージョンそのうち削除
			//次のプレイヤーに合法手が存在すれば
			if (check_legal_exist(get_next_player(player_name))) {

				if (next_player != get_next_player(player_name))
					fprintf(stderr, "Error:next_player0\n");

				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a = max(alpha, best_values[player_name]);
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = NegaScout(depth - 1, get_next_player(player_name), -(a + 1), -a, NULL);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = NegaScout(depth - 1, get_next_player(player_name), -beta, -values[player_name], NULL);
				}
			}
			//次の次のプレイヤーに合法手が存在すれば(get_next_playerが正常に機能すればここには来ないはず)
			else if (check_legal_exist(player_name)) { //本当はこのチェック不要なはず
				if (next_player != player_name) {
					fprintf(stderr, "Error:next_player1(%d %d)\n", player_name, next_player);
					print_koma_data_ext();
					int np = get_next_player(player_name);
					for (int i = 0; i < get_player_num(); i++) {
						fprintf(stderr, "%dP %d\n", np + 1, check_legal_exist(np));
					}
					np = get_next_player(np);
				}
				values = NegaScout(depth - 1, player_name, max(alpha, beta), beta, NULL);
			}
			*/

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a = max(alpha, best_values[player_name]);
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = NegaScout(depth - 1, next_player, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = NegaScout(depth - 1, next_player, -beta, -values[player_name], NULL, uw_enable);
				}
			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");
				/*
				int next_player = get_next_player(player_name);
				for (int i = 0; i < get_player_num(); i++) {
					if (check_legal_exist(next_player)) {
						fprintf(stderr, "%dPOK,", next_player+1);
					}
					else
					{
						fprintf(stderr, "%dPNG,", next_player+1);
					}
					next_player = get_next_player(next_player);
				}
				koma_data_dumpf(stderr);
				Past_Print_Board(40);
				exit(1);
				*/
				values = NegaScout(depth - 1, player_name, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::MinMax(int depth, int player_name, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算

		ValueBoard(m_level);

		//デバッグ
		//printf("評価値＝%d\nplayir =%d", eval, player_name);
		//Print_Board();

		//計算された評価値を返す
		return ed.get_value();
	}
	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);

	//デバッグ
	//printf("評価値＝%d\nplayir =%d", eval, player_name);
	//Print_Board();

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				values = MinMax(depth - 1, next_player, NULL, uw_enable);
			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = MinMax(depth - 1, player_name, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::ParanoidSearch(int depth, int player_name, int primal_player, int prev_player, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//計算された評価値を返す
		vector <int> multi_values;
		vector <int> rt_values;

		multi_values = ed.get_value();

		for (int pn = 0; pn < get_player_num(); pn++) {
			if (pn == primal_player) {
				rt_values.push_back(multi_values[primal_player]);
			}
			else {
				rt_values.push_back(-multi_values[primal_player]);
			}
		}

		return rt_values;
	}

	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a;

				if (player_name == primal_player || prev_player == primal_player) {
					a = max(alpha, best_values[player_name]);
				}
				else {
					a = alpha;
				}

				if (player_name == primal_player || next_player == primal_player) {
					values = ParanoidSearch(depth - 1, next_player, primal_player, player_name, -beta, -a, NULL, uw_enable);
				}
				else {
					values = ParanoidSearch(depth - 1, next_player, primal_player, player_name, a, beta, NULL, uw_enable);
				}

				/*
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = ParanoidSearch(depth - 1, next_player, primal_player, player_name, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = ParanoidSearch(depth - 1, next_player, primal_player, player_name, -beta, -values[player_name], NULL, uw_enable);
				}
				*/

			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = ParanoidSearch(depth - 1, player_name, primal_player, prev_player, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::ParanoidScoutSearch(int depth, int player_name, int primal_player, int prev_player, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//計算された評価値を返す
		vector <int> multi_values;
		vector <int> rt_values;

		multi_values = ed.get_value();

		for (int pn = 0; pn < get_player_num(); pn++) {
			if (pn == primal_player) {
				rt_values.push_back(multi_values[primal_player]);
			}
			else {
				rt_values.push_back(-multi_values[primal_player]);
			}
		}

		return rt_values;
	}

	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a;

				if (player_name == primal_player || prev_player == primal_player) {
					a = max(alpha, best_values[player_name]);
				}
				else {
					a = alpha;
				}

				if (player_name == primal_player || next_player == primal_player) {
					//values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, -beta, -a, NULL, uw_enable);

					//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
					values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, -(a + 1), -a, NULL, uw_enable);

					//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
					//条件を満たさないノードは見込みなしとみなし切り捨てる
					if ((beta > values[player_name]) && (values[player_name] > a)) {
						values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, -beta, -values[player_name], NULL, uw_enable);
					}

				}
				else {
					//values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, a, beta, NULL, uw_enable);

					//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
					values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, a, a + 1, NULL, uw_enable);

					//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
					//条件を満たさないノードは見込みなしとみなし切り捨てる
					if ((beta > values[player_name]) && (values[player_name] > a)) {
						values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, values[player_name], beta, NULL, uw_enable);
					}

				}

				/*
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = ParanoidScoutSearch(depth - 1, next_player, primal_player, player_name, -beta, -values[player_name], NULL, uw_enable);
				}
				*/

			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = ParanoidScoutSearch(depth - 1, player_name, primal_player, prev_player, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::BestReply(int depth, int player_name, int primal_player, int prev_player, int target_player, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//計算された評価値を返す
		vector <int> multi_values;
		vector <int> rt_values;

		multi_values = ed.get_value();

		for (int pn = 0; pn < get_player_num(); pn++) {
			if (pn == primal_player) {
				rt_values.push_back(multi_values[primal_player]);
			}
			else {
				rt_values.push_back(-multi_values[primal_player]);
			}
		}

		return rt_values;
	}

	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te;

	if (player_name == primal_player || player_name == target_player) {
		legal_te = GetAllMoves(player_name, uw_enable);
	}
	else {
		legal_te = GetOneMoves(player_name, uw_enable);
	}

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a;

				if (player_name == primal_player || prev_player == primal_player) {
					a = max(alpha, best_values[player_name]);
				}
				else {
					a = alpha;
				}

				if (player_name == primal_player) {	//次のターンで枝分かれ
					if (next_player == player_name) {	//次プレイヤーも自プレイヤーの時
						values = BestReply(depth - 1, next_player, primal_player, player_name, NO_PLAYER, a, beta, NULL, uw_enable);
					}
					else {
						for (int pn = 0; pn < get_player_num(); pn++) {
							if (pn != primal_player) {	//自分以外のプレイヤーの時
								values = BestReply(depth - 1, next_player, primal_player, player_name, pn, -beta, -a, NULL, uw_enable);
							}
						}
					}
				}
				else {
					if (next_player == player_name) {
						values = BestReply(depth - 1, next_player, primal_player, player_name, target_player, a, beta, NULL, uw_enable);
					}
					else {
						if (next_player == primal_player) {
							values = BestReply(depth - 1, next_player, primal_player, player_name, target_player, -beta, -a, NULL, uw_enable);
						}
						else {
							values = BestReply(depth - 1, next_player, primal_player, player_name, target_player, a, beta, NULL, uw_enable);
						}
					}
				}

				/*
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = BestReply(depth - 1, next_player, primal_player, player_name, target_player, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = BestReply(depth - 1, next_player, primal_player, player_name, target_player, -beta, -values[player_name], NULL, uw_enable);
				}
				*/

			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = BestReply(depth - 1, player_name, primal_player, prev_player, target_player, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::BestReplyScout(int depth, int player_name, int primal_player, int prev_player, int target_player, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//計算された評価値を返す
		vector <int> multi_values;
		vector <int> rt_values;

		multi_values = ed.get_value();

		for (int pn = 0; pn < get_player_num(); pn++) {
			if (pn == primal_player) {
				rt_values.push_back(multi_values[primal_player]);
			}
			else {
				rt_values.push_back(-multi_values[primal_player]);
			}
		}

		return rt_values;
	}

	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te;

	if (player_name == primal_player || player_name == target_player) {
		legal_te = GetAllMoves(player_name, uw_enable);
	}
	else {
		legal_te = GetOneMoves(player_name, uw_enable);
	}

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a;

				if (player_name == primal_player || prev_player == primal_player) {
					a = max(alpha, best_values[player_name]);
				}
				else {
					a = alpha;
				}

				if (player_name == primal_player) {	//次のターンで枝分かれ
					if (next_player == player_name) {	//次プレイヤーも自プレイヤーの時
						//values = BestReplyScout(depth - 1, next_player, primal_player, player_name, NULL, a, beta, NULL, uw_enable);

						//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
						values = BestReplyScout(depth - 1, next_player, primal_player, player_name, NO_PLAYER, a, a + 1, NULL, uw_enable);

						//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
						//条件を満たさないノードは見込みなしとみなし切り捨てる
						if ((beta > values[player_name]) && (values[player_name] > a)) {
							values = BestReplyScout(depth - 1, next_player, primal_player, player_name, NO_PLAYER, values[player_name], beta, NULL, uw_enable);
						}
					}
					else {
						for (int pn = 0; pn < get_player_num(); pn++) {
							if (pn != primal_player) {	//自分以外のプレイヤーの時
								//values = BestReplyScout(depth - 1, next_player, primal_player, player_name, pn, -beta, -a, NULL, uw_enable);

									//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
								values = BestReplyScout(depth - 1, next_player, primal_player, player_name, pn, -(a + 1), -a, NULL, uw_enable);

								//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
								//条件を満たさないノードは見込みなしとみなし切り捨てる
								if ((beta > values[player_name]) && (values[player_name] > a)) {
									values = BestReplyScout(depth - 1, next_player, primal_player, player_name, pn, -beta, -values[player_name], NULL, uw_enable);
								}
							}
						}
					}
				}
				else {
					if (next_player == player_name) {
						//values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, a, beta, NULL, uw_enable);

						//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
						values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, a, a + 1, NULL, uw_enable);

						//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
						//条件を満たさないノードは見込みなしとみなし切り捨てる
						if ((beta > values[player_name]) && (values[player_name] > a)) {
							values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, values[player_name], beta, NULL, uw_enable);
						}
					}
					else {
						if (next_player == primal_player) {
							//values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, -beta, -a, NULL, uw_enable);

							//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
							values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, -(a + 1), -a, NULL, uw_enable);

							//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
							//条件を満たさないノードは見込みなしとみなし切り捨てる
							if ((beta > values[player_name]) && (values[player_name] > a)) {
								values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, -beta, -values[player_name], NULL, uw_enable);
							}
						}
						else {
							//values = BestReplyScout(depth -1, next_player, primal_player, player_name, target_player, a, beta, NULL, uw_enable);

							//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
							values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, a, a + 1, NULL, uw_enable);

							//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
							//条件を満たさないノードは見込みなしとみなし切り捨てる
							if ((beta > values[player_name]) && (values[player_name] > a)) {
								values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, values[player_name], beta, NULL, uw_enable);
							}
						}
					}
				}

				/*
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = BestReplyScout(depth - 1, next_player, primal_player, player_name, target_player, -beta, -values[player_name], NULL, uw_enable);
				}
				*/

			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = BestReplyScout(depth - 1, player_name, primal_player, prev_player, target_player, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
vector<int> AI::MaxBeta(int depth, int player_name, int alpha, int beta, TE* pmov, bool uw_enable)
{
	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//計算された評価値を返す
		vector <int> multi_values;

		multi_values = ed.get_value();

		//合計の評価値
		int culc = 0;

		for (int pn = 0; pn < get_player_num(); pn++) {
			culc += multi_values[pn];
		}

		int enemy_count = get_player_num() - 1;
		for (int pn = 0; pn < get_player_num(); pn++) {
			multi_values[pn] = multi_values[pn] - ((culc - multi_values[pn]) / enemy_count);
		}

		return multi_values;
	}

	//初期の評価値を設定
	vector<int> best_values;
	best_values.resize(get_player_num());
	best_values[player_name] = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	vector <int> values;
	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー

		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov, true);
		//着手した仮想ボードが終局しているかを判定
		check_game_end(m_level);
		//終了している場合は評価値を設定
		if (ed.is_end()) {
			values = ed.get_value();
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (!ed.is_draw()) {
				for (int pn = 0; pn < get_player_num(); pn++) {
					if (ed.get_win_player() == pn)
						values[pn] = WIN_VALUE + depth;
					else
						values[pn] = -WIN_VALUE - depth;
				}
			}
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			ed.set_unresolved();

			int next_player = search_can_mov_player(player_name);

			if (next_player >= 0) {
				// null widnow search
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価
				//alpha,valueを比べ大きい方をaとして設定
				int a;

				//a = max(alpha, best_values[player_name]);
				a = max(alpha, best_values[next_player]);
				//values = MaxBeta(depth - 1, next_player, -beta, -a, NULL, uw_enable);
				values = MaxBeta(depth - 1, next_player, -(WIN_VALUE * 10), a, NULL, uw_enable);

				/*
				//まずは非常に狭い範囲の探索を行い子ノードの最大評価を調べる
				values = MaxBeta(depth - 1, next_player, -(a + 1), -a, NULL, uw_enable);

				//子ノードの最大評価が条件を満たせば、有力な手が存在するとみなし、窓を拡張してより正確な評価値を求める(ミニマックス探索)
				//条件を満たさないノードは見込みなしとみなし切り捨てる
				if ((beta > values[player_name]) && (values[player_name] > a)) {
					values = MaxBeta(depth - 1, next_player, -beta, -values[player_name], NULL, uw_enable);
				}
				*/

				//values = MaxBeta(depth - 1, next_player, target_player, -beta, -a, NULL, uw_enable);

			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");

				values = MaxBeta(depth - 1, player_name, max(alpha, beta), beta, NULL, uw_enable);
			}
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法手判定に、どちらも着手不可能な場合どうするかを明示してください\n");
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}
		pop_koma_data();

		if (best_values[player_name] < values[player_name]) {	//より良い評価値が見つかったら*pmovに代入する
			best_values = values;
			if (pmov)
				*pmov = mov;
		}
		if (best_values[player_name] >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return best_values;

}

/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

//合法手判定後にランダム入れ替え
int AI::MTD(int depth, int player_name, int f, TE* pmov)
{
	int value, bound;
	bound = f;

	int upper = (WIN_VALUE * 10);
	int lower = -(WIN_VALUE * 10);

	while (lower < upper) {

		/* 置換表付き Null Window Search を行う(???)*/
		value = AlphaBeta(depth, player_name, bound - 1, bound, pmov);

		//printf("\n帰ってきた評価[%d]\n",value);

		if (value < bound)
			upper = value;
		else
			lower = value;

		if (lower == value)
			bound = value + 1;
		else
			bound = value;


		//printf("\nupper[%d]\n", upper);
		//printf("lower[%d]\n", lower);
		//printf("beta[%d]\n", bound);
	}

	return value;

}


/*========================================================================
機能  最善手を探索する
depth   : 先読みの手数
戻値  評価値
========================================================================*/

int AI::AlphaBeta(int depth, int player_name, int alpha, int beta, TE* pmov) {

	//木の最下層に到達した場合(最下層まで勝敗が決まらなかった場合)
	if (depth == 0) {
		//葉ノード+1
		leaf++;
		//ボードの評価値を計算
		ValueBoard(m_level);

		//デバッグ
		//printf("評価値＝%d\nplayir =%d", eval, player_name);
		//Print_Board();

		//計算された評価値を返す
		return ed.get_value(player_name);
	}
	//初期の評価値を設定
	int value = -(WIN_VALUE * 10);

	//着手候補手のリストを作る
	vector <TE> legal_te = GetAllMoves(player_name);

	if ((m_search_depth - m_ordering_depth) < depth) {
		ordering(legal_te, player_name, m_ordering);
	}

	//全候補手に対してゲームが終局しているかを調べる
	for (TE mov : legal_te) {
		//現在の盤面を仮想盤面にコピー
		AI tmp_bd = *this;

		//TE movに記録された手で仮想盤面に着手する
		tmp_bd.put_TE(mov, true);

		int eval;
		//着手した仮想ボードが終局しているかを判定
		tmp_bd.check_game_end(m_level);

		//終了している場合は評価値を設定
		if (tmp_bd.ed.is_end()) {
			//depth(現在の探索深度)を加えることで、勝ちの手を選ぶ場合により速く勝利できるように、負けの手を選ぶ場合にはより深い再帰に進むようになる
			if (tmp_bd.ed.get_win_player() == _2P)
				eval = WIN_VALUE + depth;
			else if (tmp_bd.ed.get_win_player() == _1P)
				eval = -WIN_VALUE - depth;
			else
				eval = 0;

			//value_player視点で評価する
			eval = (player_name == value_player) ? eval : -eval;
		}
		//ゲームが終了していない場合は、さらに再帰的に探索を行う
		else {
			//次のプレイヤーに合法手が存在すれば
			if (tmp_bd.check_legal_exist(OPPONENT_PLAYER(player_name))) {

				int a = max(alpha, value);	//多分これがアルファ
				// alpha: 最善の既知の評価を表す変数
				// beta : 相手プレイヤーが取るであろう最善の評価

				eval = -tmp_bd.AlphaBeta(depth - 1, OPPONENT_PLAYER(player_name), -beta, -a, NULL);
			}
			//次の次のプレイヤーに合法手が存在すれば
			else if (tmp_bd.check_legal_exist(player_name)) { //本当はこのチェック不要なはず
				eval = tmp_bd.AlphaBeta(depth - 1, player_name, max(alpha, beta), beta, NULL);
			}
			//両プレイヤーに合法手が存在せず、ゲームも終局していないので進攻できなくなった(エラー)
			else {
				fprintf(stderr, "どちらも着手不可なケースが発生しました。勝敗判定もしくは合法主判定に、にどちらも着手不可能な場合どうするかを明示してください\n");
				//tmp_bd.Print_Board();
				exit(1);
			}
		}
		//if (pmov) {
		//	fprintf(stderr, "(%d %d)%d\n", mov.get_to_pos_x(), mov.get_to_pos_y(), eval);
		//}

		if (value < eval) {	//より良い評価値が見つかったら*pmovに代入する
			value = eval;
			if (pmov)
				*pmov = mov;
		}
		if (value >= beta)
			break;
	}
	//printf("中間ノード\n評価値＝%d\nplayir=%d\n", value, player_name);
	//Print_Board();
	return value;
}

/*========================================================================
機能  最善手を探索する m_search_depth    探索時間 (m_level=1の場合はplayout数)
戻値  評価値(勝率)
========================================================================*/

int AI::PrimalMonteCarlo(int player_name, TE* pmov, bool uw_enable) {

	//実行時間管理変数定義、実行時間記録開始
	long lBefore = clock();
	double Time = 0;
	auto start_time = std::chrono::steady_clock::now();

	//評価関数初期化
	int value = -(WIN_VALUE * 10);

	//着手候補手リスト作成
	vector <TE> legal_te = GetAllMoves(player_name, uw_enable);

	ordering(legal_te, player_name, m_ordering);

	if (legal_te.size() == 0) {
		fprintf(stderr, "Error: can not find leagel move(%d)\n", (int)legal_te.size());
		Past_Print_Board(5);	//エラー時の盤面を表示
		dump_informatoin(*this, player_name);
		exit(1);
	}

	//勝率記録変数定義
	vector<int> score((legal_te.size()), -WIN_VALUE);
	vector<int> win_count((legal_te.size()), 0);
	vector<int> lose_count((legal_te.size()), 0);
	vector<int> draw_count((legal_te.size()), 0);

	//プレイアウト回数制限
	int maxPlayout = 400; // 1プレイアウトの最大着手制限

	// pt未指定または1以下の場合は、従来の単一スレッド処理をそのまま使う
	// （既存の挙動を変えないため、元のループ構造を残している）
	if (m_po_thread_num <= 1) {

		//プレイアウトを呼び出し続けて一定時間たったら止める
		//実行時間がn秒以上で探索終了
		while ((m_level != 1 && Time < m_search_depth) || (m_level == 1 && leaf < m_search_depth)) {

			//一手選ぶ
			int scope = GetRandomMovePointer(legal_te.size());
			TE mov = legal_te[scope];

			//TE movに記録された手で仮想盤面に着手する
			//現在の盤面を仮想盤面にコピー(代入演算ではなくコピーコンストラクタ)
			AI tmp_board = (*this);
			tmp_board.put_TE(mov, false);

			//プレイアウトを呼び出す
			//int eval = PlayOut(mov, player_name , maxPlayout);
			//int eval = PlayOut2(mov, player_name, maxPlayout);
			int eval = tmp_board.PlayOut(player_name, player_name, maxPlayout, uw_enable);

			//探索回数+1
			leaf++;

#if DEBUG_PMC
			fprintf(stderr, " %d %d(%d)\n",eval, leaf, legal_te.size());
#endif

			//勝率スコア記録
			if (eval == player_name) {
				win_count[scope]++;
			}
			else if (eval == ED_DRAW) {
				draw_count[scope]++;
			}
			else {
				lose_count[scope]++;
			}

			if (legal_te.size() == 1 && leaf >= 100) {
				break;
			}

			//lBefore定義時から何秒たったか算出
			Time = static_cast<double>(1000.0 * (clock() - lBefore) / CLOCKS_PER_SEC);
		}
	}
	else {
		int po_thread_num = m_po_thread_num;

		// 各スレッドが何回目のプレイアウトを担当するかを共有する
		// 勝敗カウント自体はスレッドごとに分け、細かいロックを避ける
		std::atomic<int> next_leaf(0);
		std::atomic<bool> stop(false);
		std::vector<std::vector<int>> win_count_thread(po_thread_num, std::vector<int>(legal_te.size(), 0));
		std::vector<std::vector<int>> lose_count_thread(po_thread_num, std::vector<int>(legal_te.size(), 0));
		std::vector<std::vector<int>> draw_count_thread(po_thread_num, std::vector<int>(legal_te.size(), 0));

		// m_level==1 の場合は m_search_depth を総プレイアウト数として全スレッドで分担する
		// 時間指定の場合は steady_clock の期限まで各スレッドが繰り返しプレイアウトする
		int playout_limit = m_search_depth;
		if (legal_te.size() == 1 && playout_limit > 100) {
			playout_limit = 100;
		}
		auto end_time = start_time + std::chrono::milliseconds(m_search_depth);

		auto worker = [&](int thread_id) {
			while (true) {
				// 時間指定モードでは wall-clock 時間で停止する
				// clock() はスレッド全体のCPU時間を合算する環境があるため、並列時は使わない
				if (m_level != 1 && std::chrono::steady_clock::now() >= end_time) {
					break;
				}
				if (stop.load()) {
					break;
				}

				// 固定回数モードでは、全スレッド合計で playout_limit 回を超えないようにする
				int current_leaf = next_leaf.fetch_add(1);
				if (m_level == 1) {
					if (current_leaf >= playout_limit) {
						break;
					}
				}
				// 合法手が1つしかない場合は従来と同じく早めに打ち切る
				else if (legal_te.size() == 1 && current_leaf >= 100) {
					stop.store(true);
					break;
				}

				//一手選ぶ
				int scope = GetRandomMovePointer(legal_te.size());
				TE mov = legal_te[scope];

				//TE movに記録された手で仮想盤面に着手する
				//現在の盤面を仮想盤面にコピー(代入演算ではなくコピーコンストラクタ)
				AI tmp_board = (*this);
				tmp_board.put_TE(mov, false);

				//プレイアウトを呼び出す
				//int eval = PlayOut(mov, player_name , maxPlayout);
				//int eval = PlayOut2(mov, player_name, maxPlayout);
				int eval = tmp_board.PlayOut(player_name, player_name, maxPlayout, uw_enable);

#if DEBUG_PMC
				fprintf(stderr, " %d %d(%d)\n", eval, current_leaf + 1, legal_te.size());
#endif

				//勝率スコア記録
				if (eval == player_name) {
					win_count_thread[thread_id][scope]++;
				}
				else if (eval == ED_DRAW) {
					draw_count_thread[thread_id][scope]++;
				}
				else {
					lose_count_thread[thread_id][scope]++;
				}
			}
		};

		std::vector<std::thread> threads;
		for (int i = 0; i < po_thread_num; i++) {
			threads.emplace_back(worker, i);
		}
		for (std::thread& t : threads) {
			t.join();
		}

		// 各スレッドのローカル勝敗カウントを、従来と同じ形式の配列に合算する
		for (int t = 0; t < po_thread_num; t++) {
			for (int i = 0; i < (int)legal_te.size(); i++) {
				win_count[i] += win_count_thread[t][i];
				lose_count[i] += lose_count_thread[t][i];
				draw_count[i] += draw_count_thread[t][i];
			}
		}

		// debug_ai等で使う評価数は、実際に完了したプレイアウト数として集計する
		leaf = 0;
		for (int i = 0; i < (int)legal_te.size(); i++) {
			leaf += win_count[i] + lose_count[i] + draw_count[i];
		}
	}

	//一番勝率の高い手を検索
	for (int i = 0; i < (int)legal_te.size(); i++) {

		//勝率算出
		int count = win_count[i] + lose_count[i] + draw_count[i];
		if (count == 0) {
			score[i] = -WIN_VALUE;
		}
		else {
			score[i] = (int)(((double)win_count[i] / (double)count) * 100.0);
		}

		//スコア表示(デバッグ)
		//printf("\nlegal_te[%d]のvalueは%dです。(良：%d 並：%d 悪：%d) \n", i, score[i], win_count[i], draw_count[i], lose_count[i]);

		//良い評価値を発見したときは*pmovに代入(一番良い手が保存される)
		if (value < score[i]) {
			value = score[i];
			if (pmov)
				*pmov = legal_te[i];
		}
	}

	return value;
}


/*========================================================================
機能  最善手を探索する m_search_depth    探索時間(ms) (m_level=1の場合はplayout数)
戻値  勝率
========================================================================*/

int AI::UCT(int player_name, TE* pmov, bool uw_enable) {
	Timeevaf.SetFrequency();
	Timeevaf.start(UCT_ALL);
	//根節点の定義
	Timeevaf.start(UCT_TreeNode);
	TE mov;
	TreeNode* root = new TreeNode(mov);
	Timeevaf.end(UCT_TreeNode);
	Timeevaf.start(UCT_Expansion);
	root->Expand(*this, root, player_name);
	Timeevaf.end(UCT_Expansion);

	//選択された終端節点のプレイアウト回数が何回ならば展開を行うかを設定(1が一番強いはず...なのだが1にすると処理が重くなって落ちることがあるので2にしている)
	int playout_Expansion = 2;

	//実行時間管理変数定義、実行時間記録開始
	long lBefore = clock();
	double Time = 0;

	//評価関数初期化
	double value = -(WIN_VALUE * 10);

	//プレイアウト回数制限
	int maxPlayout = 400; // 1プレイアウトの最大着手制限

	//プレイアウトを呼び出し続けて一定時間たったら止める
	//実行時間がn秒以上で探索終了
	Timeevaf.start(UCT_phase);
	while ((m_level != 1 && Time < m_search_depth) || (m_level == 1 && root->playouts < m_search_depth)) {

		// 1. 選択フェーズ
		// 各子節点のUCB値を計算して最適な子ノードを選択
		//子節点のUCB値を算出。計算後、UCB最大の節点へ移動。これを終端節点まで繰り返す。
		Timeevaf.start(UCT_Selection);
		TreeNode* scope_node = root;
		AI tmp_board = (*this); //(代入演算ではなくコピーコンストラクタ)

		int current_player = -1;
		int next_player = player_name;
		//下る子節点children[]の要素番号を指定する変数
		int next_node_scope;

		while (!scope_node->children.empty()) {

			//新しい節点に入るたびにリセット
			double max_UCB = -1;
			next_node_scope = 0;

			for (int scope = 0; scope < (int)scope_node->children.size(); scope++) {

				double UCB = GetUCB(scope_node->playouts, scope_node->children[scope]->playouts, scope_node->children[scope]->value);

				if (max_UCB < UCB) {
					max_UCB = UCB;
					next_node_scope = scope;	//UCB値最大の節点要素数を記録

				}
			}
			//UCB値が最大の子節点を選択していく。これを終端節点まで繰り返す
			scope_node = scope_node->children[next_node_scope];
			tmp_board.put_TE(scope_node->put_mov,false);
			//視点切替
			current_player = scope_node->put_mov.get_player_name();
			next_player = tmp_board.get_next_player(current_player);

			//デバッグ用
			//printf("\n子ノード[%d]が選択されました\n",next_node_scope);
			//scope_node -> GetNode_information();
		}

		Timeevaf.end(UCT_Selection);
		// 2. 選択→展開フェーズ(選択された終端節点のプレイアウト回数がplayout_Expansionならば展開する。根節点ならばプレイアウト回数に関わらず展開)
		Timeevaf.start(UCT_Game_end);
		//END_DATA result = scope_node -> tmp_board.check_game_end();
		tmp_board.check_game_end(m_level);
		Timeevaf.end(UCT_Game_end);
		// 終局している節点が選択された場合は条件を満たしていても展開はしない
		if ((scope_node == root || scope_node->playouts >= playout_Expansion) && tmp_board.ed.is_end() == false) {
			Timeevaf.start(UCT_Expansion);
			scope_node->Expand(tmp_board, scope_node, next_player);
			Timeevaf.end(UCT_Expansion);
		}

		// 3. 選択→シミュレーションフェーズ
		// 展開したノードでプレイアウト（シミュレーション）を実行

		else {
			Timeevaf.SetFrequency();
			Timeevaf.start(UCT_Simulation);
			//プレイアウト開始
			int eval = tmp_board.PlayOut(current_player, player_name, maxPlayout, uw_enable);
			Timeevaf.end(UCT_Simulation);

			//探索回数+1
			leaf++;

			// 4. バックプロパゲーションフェーズ
			// プレイアウトの結果を根節点までバックプロパゲーション
			Timeevaf.start(UCT_Backpropagation);
			TreeNode* BackPropagationNode = scope_node;

			if (eval == player_name) {
				//根節点まで結果を伝える
				while (true) {
					if (current_player == player_name) { // root の場合は curret_playerの値は正しくないが value の値に意味がないので問題ない
						BackPropagationNode->value++;
					}
					BackPropagationNode->playouts++;

					//根節点まで繰り返す
					if (BackPropagationNode->parent != nullptr) {
						BackPropagationNode = BackPropagationNode->parent;
					}
					else {
						break;
					}
					//視点切替
					if (BackPropagationNode->parent != nullptr) {
						current_player = BackPropagationNode->put_mov.get_player_name();
					}
				}
			}
			else if (eval == ED_DRAW) {
				//引き分け
				while (true) {
					BackPropagationNode->value += 0.5;
					BackPropagationNode->playouts++;

					if (BackPropagationNode->parent != nullptr) {
						BackPropagationNode = BackPropagationNode->parent;
					}
					else {
						break;
					}
				}
			}
			else {
				//負け
				while (true) {
					if (current_player != player_name) {
						BackPropagationNode->value++;
					}
					BackPropagationNode->playouts++;

					if (BackPropagationNode->parent != nullptr) {
						BackPropagationNode = BackPropagationNode->parent;
					}
					else {
						break;
					}
					//視点切替
					if (BackPropagationNode->parent != nullptr) {
						current_player = BackPropagationNode->put_mov.get_player_name();
					}
				}
			}

			if (root->children.size() == 1 && root->playouts >= 100) {
				Timeevaf.end(UCT_Backpropagation);
				break;
			}
			Timeevaf.end(UCT_Backpropagation);
		}
		//lBefore定義時から何秒たったか算出(ms)
		Time = static_cast<double>(1000.0 * (clock() - lBefore) / CLOCKS_PER_SEC);


	}
	Timeevaf.end(UCT_phase);

	//根節点の子節点で最もUCB値が高い局面につながる手を選出

	//root->GetNode_information();	//デバッグ
	for (int i = 0; i < (int)root->children.size(); i++) {
		//double UCB = GetUCB(root->playouts, root->children[i]->playouts, root->children[i]->value);

		double eval = ((double)root->children[i]->value / (double)root->children[i]->playouts) * 100;

		//デバッグ用
		//printf("\nchild_node[%d]のUCB = %lf：value = %.1lf：playouts = %d：勝率[%lf％]\n",i,UCB, root->children[i]->value, root->children[i]->playouts,eval);

		if (value < eval) {
			*pmov = root->children[i]->put_mov;	//勝率が最大の節点要素数を記録
			value = eval;
		}

	}
	// ここでメモリを解放する
	delete root;
	Timeevaf.end(UCT_ALL);
	return ((int)value);
}




TE AI::ComputerAI_ab(int player_name, bool uw_enable)
{
	TE p;

	long lBefore = clock();
	leaf = 0;
	result_value = 0;

	switch (m_AI_select)
	{
		//----------------------
	case AI_AlphaZero:
#if TF_MODE
	{ // pre_level, azh の初期化を局所化するためのブロック
		int az_level = m_level;
		static int pre_level = 0;
		bool simple_search;
		static AZ_HASH azh; //生存期間要検討

		if (m_search_depth == 1) {
			simple_search = true;
		}
		else {
			simple_search = false;
			//if (az_level != pre_level) {
			if (true) {
				//fprintf(stderr, "hash clear\n");
				azh.Qsa.clear();
				azh.Nsa.clear();
				azh.Ns.clear();
				azh.Ps.clear();
				azh.Vs.clear();
				azh.Es.clear();
				azh.weak_flag = (az_level < MLW_THRESHOLD) ? true : false;
			}
			pre_level = az_level;
		}

		if (az_level >= MODEL_NUM) {
			fprintf(stderr, "m_level range over %d\n", m_level);
			exit(1);
		}
		tfp_model = &tf_model[az_level];
		if (simple_search) {
			//fprintf(stderr, "start ");
			result_value = MLPredict(m_search_depth, player_name, &p, leaf);
			//fprintf(stderr, "%d(%d %d)\n", p.get_player_name(), p.get_to_pos_x(), p.get_to_pos_y());
			if (result_value == 1)
				fprintf(stderr, "random mov\n");
		}
		else {
			result_value = getActionProb(azh, player_name, &p, m_search_depth, m_level, m_ordering, m_ordering_depth); //m_ordering, m_ordering_depthを並列実行方式の選択に利用
		}
		// ========================== 以下は坂本が追加した 非合法手が選択された場合の非常事態対応 ==================
		TE check_move = p;
		// 現在の局面で p が合法かどうかチェック (legal関数あるいはGetAllMovesで確認)
		// ※処理速度を優先するなら legal(p, uw_enable) を使いたいですが、
		//   TEのセットアップが必要なため、確実な GetAllMoves との照合を行います。

		bool is_legal = false;
		vector<TE> current_legal_moves = GetAllMoves(player_name, uw_enable);

		// 推論された手が合法手リストの中にあるか探す
		for (const auto& move : current_legal_moves) {
			// ここでの一致判定は厳密に行う必要があります
			// TEクラスに == 演算子があれば if(move == p) でOKですが、
			// なければ主要な属性(カードタイプ等)で比較します
			if (move.get_koma_type() == p.get_koma_type() &&
				move.get_additional_info() == p.get_additional_info()) { // 必要に応じて条件追加
				is_legal = true;
				break;
			}
		}

		if (!is_legal) {
			// 推論結果が違法手だった場合
			if (!current_legal_moves.empty()) {
				// ログを出して、合法手リストの先頭（またはランダム）に差し替える
				// fprintf(stderr, "WARNING: AI suggested illegal move. Fallback to random legal move.\n");

				// とりあえずランダムに選んで続行させる
				int scope = GetRandomMovePointer(current_legal_moves.size());
				p = current_legal_moves[scope];
			}
			else {
				// 合法手がない（通常はパスも合法手リストに含まれるはずなのでここには来ないはず）
				fprintf(stderr, "CRITICAL: No legal moves available!\n");
			}
		}
		// ============= ここまで ============================
	}
#else
		fprintf(stderr, "TF_MODE must be set t0 1, when using ai_mode %d\n", m_AI_select);
		exit(1);
#endif
	break;

	case AI_PrimalMonteCarlo:
		result_value = PrimalMonteCarlo(player_name, &p, uw_enable);
		break;

	case AI_UCT:
		result_value = UCT(player_name, &p, uw_enable);
		break;

	case AI_NegaScout:
		Timeevaf.SetFrequency();
		Timeevaf.start(NS_tm_ALL);
		result_value = NegaScout(m_search_depth, player_name, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		Timeevaf.end(NS_tm_ALL);

		//MTD動作実験
		//result_value = MTD(m_search_depth, player_name, WIN_VALUE*100, &p);

		//AlphaBeta動作実験
		//result_value = AlphaBeta(m_search_depth, player_name, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p);

		break;

	case AI_IIG:
		result_value = IIG(player_name, &p);
		break;

	case AI_MinMax:
		result_value = MinMax(m_search_depth, player_name, &p, uw_enable)[player_name];
		break;

	case AI_ParanoidSearch:
		result_value = ParanoidSearch(m_search_depth, player_name, player_name, NO_PLAYER, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		break;

	case AI_MaxBeta:
		result_value = MaxBeta(m_search_depth, player_name, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		break;

	case AI_ParanoidScoutSearch:
		result_value = ParanoidScoutSearch(m_search_depth, player_name, player_name, NO_PLAYER, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		break;

	case AI_BestReply:
		result_value = BestReply(m_search_depth, player_name, player_name, NO_PLAYER, NO_PLAYER, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		break;

	case AI_BestReplyScout:
		result_value = BestReplyScout(m_search_depth, player_name, player_name, NO_PLAYER, NO_PLAYER, -(WIN_VALUE * 10), (WIN_VALUE * 10), &p, uw_enable)[player_name];
		break;

	default :
		fprintf(stderr, "ai_mode %d not support\n", m_AI_select);
		exit(1);
	}

	dResult = ((double)clock() - (double)lBefore) / (double)CLOCKS_PER_SEC;

	return p;
}

int AI::PlayOut(int player_name, int scope_player, int PlayoutLimit, bool uw_enable) {
	Timeevaf.start(UCT_PlayOut_ALL);

	TE mov;

	Timeevaf.start(UCT_PlayOut_generate_kasou);
	//AI tmp_bd = *this;	//仮想盤面生成
	Timeevaf.end(UCT_PlayOut_generate_kasou);
	//終局まで無限ループ

	while (true) {
		Timeevaf.start(UCT_PlayOut_game_end);
		//終局判定保存
		//終局判定保
		check_game_end(m_level);
		Timeevaf.end(UCT_PlayOut_game_end);

		//勝負がついていたら評価値を確定
		//または、プレイアウト回数が上限に達したらプレイアウトを切る
		if (ed.is_end() || PlayoutLimit == 0) {
			Timeevaf.start(UCT_PlayOut_game_end);
			Timeevaf.end(UCT_PlayOut_game_end);
			Timeevaf.end(UCT_PlayOut_ALL);
#if DEBUG_PO
			fprintf(stderr, "End Win = %dP\n", ed.get_win_player());
#endif
			return ed.get_win_player();
		}
		//勝負がついていなければプレイアウト続行。終局まで繰り返す
		else {
			bool notlegalERROR = false;
			//次プレイヤーに合法手が存在するかを判定
			Timeevaf.start(UCT_PlayOut_gouhou);
			int next_player = search_can_mov_player(player_name);
#if DEBUG_PO
			fprintf(stderr, "%dP -> %dP\n", pn_to_disppn(player_name), pn_to_disppn(next_player));
#endif
			if (next_player >= 0) {
				player_name = next_player;
				notlegalERROR = true;
			}
			else if (check_legal_exist(player_name)) { //本当はここにはここには来ないはず cc用
				fprintf(stderr, "E");
				notlegalERROR = true;
			}
			Timeevaf.end(UCT_PlayOut_gouhou);

			if (notlegalERROR) {
				//着手候補手のリストを作る

				Timeevaf.start(UCT_PlayOut_pass);
				vector <TE> legal_te = GetAllMoves(player_name, uw_enable);
				Timeevaf.end(UCT_PlayOut_pass);

				//一手選ぶ
				Timeevaf.start(UCT_PlayOut_randamte);
				int scope = GetRandomMovePointer(legal_te.size());
				mov = legal_te[scope];
				Timeevaf.end(UCT_PlayOut_randamte);
				//プレイアウト残り回数-1
				PlayoutLimit--;
			}
			else {
				fprintf(stderr, "Error: PO どちらも着手不可なケースが発生しました %d(P%d %d)(P%d %d)(P%d %d)。勝敗判定もしくは合法手判定にどちらも着手不可能な場合どうするかを明示してください\n",
					search_can_mov_player(player_name),
					pn_to_disppn(player_name), check_legal_exist(next_player),
					pn_to_disppn(get_next_player(player_name)), check_legal_exist(get_next_player(player_name)),
					pn_to_disppn(get_next_player(get_next_player(player_name))), check_legal_exist(get_next_player(get_next_player(player_name))));
				Past_Print_Board(5);	//エラー時の盤面を表示
				dump_informatoin(*this, player_name);
				exit(1);
			}
		}


		Timeevaf.start(UCT_PlayOut_put_TE);
		//TE movに記録された手で仮想盤面に着手する
		put_TE(mov,false);

#if DEBUG_PO
		fprintf(stderr, "------------ %d --------------\n", PlayoutLimit);
		print_TE(mov);
		Print_Board(0);
		print_koma_data_ext();
		fprintf(stderr, "next = %dP\n", get_next_player(mov.get_player_name()+1));
#endif

		Timeevaf.end(UCT_PlayOut_put_TE);

	}
	Timeevaf.end(UCT_PlayOut_ALL);

}


vector <TE> AI::GetAllMoves(int player_name, bool uw_enable) {

	//着手候補手のリストを作る
	TE cond_mov;

	vector <TE> legal_te;
	//vector <TE> legal_marge;

#ifdef PASS_PERMISSION
	cond_mov.set_PASS(player_name);
	if (legal(cond_mov, uw_enable)) {
		legal_te.push_back(cond_mov);
	}
#endif
	if (!board_usage_flag) { // koma_typeの種類のみ
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
		return FindLegalMov_koma_type(&cond_mov, player_name, legal_te, 1, uw_enable);
	}
	//手持ちからの着手に関する着手可能手を列挙(持ち駒の制限なし)
	if (tm_put_te_all_permission_flag) {
		FindLegalMov_tm_put_te_all(&cond_mov, player_name,legal_te, 1, uw_enable);
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
	}

	if (tm_put_te_pert_of_permission_flag && move_te_permission_flag && tm_put_te_all_permission_flag) {
		//駒の移動に関する着手可能手を列挙
		FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all(&cond_mov, player_name, legal_te,1, uw_enable);
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
	}
	else if (tm_put_te_pert_of_permission_flag && move_te_permission_flag) {
		//駒の移動と持ち駒の制限ありの手持ちからの着手に関する着手可能手を列挙
		FindLegalMov_tm_put_te_and_move_te(&cond_mov, player_name,legal_te, 1, uw_enable);
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
	}

	else if (tm_put_te_pert_of_permission_flag) {
		//手持ちからの着手に関する着手可能手を列挙(持ち駒の制限あり)
		FindLegalMov_tm_put_te(&cond_mov, player_name,legal_te, 1, uw_enable);
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
	}

	else if (move_te_permission_flag) {
		//駒の移動に関する着手可能手を列挙
		FindLegalMov_move_te(&cond_mov, player_name,legal_te, 1, uw_enable);
		//legal_te.insert(legal_te.end(), legal_marge.begin(), legal_marge.end());
	}
	return legal_te;
}

//NSOのために追加したここから
vector <TE> AI::GetOneMoves(int player_name, bool uw_enable) {

	//着手候補手のリストを作る
	TE cond_mov;

	vector <TE> legal_te;
	//vector <TE> legal_marge;

#ifdef PASS_PERMISSION
	cond_mov.set_PASS(player_name);
	if (legal(cond_mov, uw_enable)) {
		legal_te.push_back(cond_mov);
		return legal_te;
	}
#endif
	if (!board_usage_flag) { // koma_typeの種類のみ(FindLegalMov_koma_type)
		int koma_size_max = get_koma_data_size(player_name);
		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			for (int i = 0; i < play_comand_additional_information_quantity; i++) {
				cond_mov.set(player_name, get_koma_type(player_name, koma_size), 0, 0, 0, 0, play_comand_additional_information[i]);
				if (legal(cond_mov, uw_enable)) {
					legal_te.push_back(cond_mov);
					return legal_te;
				}
			}
		}
	}
	//手持ちからの着手に関する着手可能手を列挙(持ち駒の制限なし)
	if (tm_put_te_all_permission_flag) {	//(FindLegalMov_tm_put_te_all)
		int koma_type = 1; // IGO / GOMOKU / OTHELLO / CONNECT4
		for (int x = 1; x <= width; x++) {
			for (int y = 1; y <= height; y++) {
				for (int i = 0; i < play_comand_additional_information_quantity; i++) {
					cond_mov.TM_set(player_name, koma_type, x, y, play_comand_additional_information[i]);
					if (legal(cond_mov, uw_enable)) {
						legal_te.push_back(cond_mov);
						return legal_te;
					}
				}
			}
		}
	}

	if (tm_put_te_pert_of_permission_flag && move_te_permission_flag && tm_put_te_all_permission_flag) {	//FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all
		//駒の移動に関する着手可能手を列挙
		int koma_size_max = get_koma_data_size(player_name);
		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			if (!is_tm(get_pos(koma_size, player_name))) {
				for (int i = 0; i < play_comand_additional_information_quantity; i++) {
					for (int x = 1; x <= width; x++) {
						for (int y = 1; y <= height; y++) {
							cond_mov.set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
							//cond_mov->set(get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, get_koma_type(player_name, koma_size), player_name, play_comand_additional_information[i]);
							if (legal(cond_mov, uw_enable)) {
								legal_te.push_back(cond_mov);
								return legal_te;
							}
						}
					}
#ifdef MOVE_TO_TM_TE_PERMISSION	//defineからフラグ変数に変えたい＆ここも関数化したい
					move_set_TE(cond_mov, koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), KOMA_TEMOCHI_X, KOMA_TEMOCHI_Y, koma_type, player_name, play_comand_additional_information[i]);
					if (legal(cond_mov, true)) {
						legal_te.push_back(cond_mov);

						return legal_te;
					}
#endif
				}
			}
		}
	}
	else if (tm_put_te_pert_of_permission_flag && move_te_permission_flag) {	//FindLegalMov_tm_put_te_and_move_te
		//駒の移動と持ち駒の制限ありの手持ちからの着手に関する着手可能手を列挙
		int koma_size_max = get_koma_data_size(player_name);
		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			for (int i = 0; i < play_comand_additional_information_quantity; i++) {
				for (int x = 1; x <= width; x++) {
					for (int y = 1; y <= height; y++) {
						//cond_mov->set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
						cond_mov.setp(player_name, get_koma_type(player_name, koma_size), get_pos(koma_size, player_name), xy_to_pos(x, y), play_comand_additional_information[i]);
						if (legal(cond_mov, uw_enable)) {
							legal_te.push_back(cond_mov);
							return legal_te;
						}
					}
				}
			}
#ifdef MOVE_TO_TM_TE_PERMISSION
			if (koma_pos(koma_type, idx) != KOMA_TEMOCHI) {
				move_set_TE(cond_mov, koma_x_pos(koma_type, idx), koma_y_pos(koma_type, idx), KOMA_TEMOCHI_X, KOMA_TEMOCHI_Y, koma_type, player_name, play_comand_additional_information[i]);
				if (legal(cond_mov, true)) {
					legal_te.push_back(cond_mov);
					return legal_te;
				}
			}
#endif
		}
	}

	else if (tm_put_te_pert_of_permission_flag) {	//FindLegalMov_tm_put_te
		//手持ちからの着手に関する着手可能手を列挙(持ち駒の制限あり)
		int koma_size_max = get_koma_data_size(player_name);
		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			if (is_tm(get_pos(koma_size, player_name))) {
				for (int x = 1; x <= width; x++) {
					for (int y = 1; y <= height; y++) {
						for (int i = 0; i < play_comand_additional_information_quantity; i++) {
							cond_mov.TM_set(player_name, get_koma_type(player_name, koma_size), x, y, play_comand_additional_information[i]);
							if (legal(cond_mov, uw_enable)) {
								legal_te.push_back(cond_mov);
								return legal_te;
							}
						}
					}
				}
			}
		}
	}

	else if (move_te_permission_flag) {	//FindLegalMov_move_te
		//駒の移動に関する着手可能手を列挙
		int koma_size_max = get_koma_data_size(player_name);
		for (int koma_size = 0; koma_size < koma_size_max; koma_size++) {
			if (!is_tm(get_pos(koma_size, player_name))) {
				for (int i = 0; i < play_comand_additional_information_quantity; i++) {
					for (int x = 1; x <= width; x++) {
						for (int y = 1; y <= height; y++) {
							cond_mov.set(player_name, get_koma_type(player_name, koma_size), get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, play_comand_additional_information[i]);
							//cond_mov->set(get_x(koma_size, player_name), get_y(koma_size, player_name), x, y, get_koma_type(player_name, koma_size), player_name, play_comand_additional_information[i]);
							if (legal(cond_mov, uw_enable)) {
								legal_te.push_back(cond_mov);
								//fprintf(stderr, "(%d %d(%d %d)) (%d %d)->(%d %d)\n", get_koma_type(player_name, koma_size), get_pos(koma_size, player_name), get_x(koma_size, player_name), get_y(koma_size, player_name),
								//	get_board(get_pos(koma_size, player_name)), get_pnboard(get_pos(koma_size, player_name)), get_board(xy_to_pos(x,y)), get_pnboard(xy_to_pos(x, y)));
								return legal_te;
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
					if (legal(cond_mov, true)) {
						legal_te.push_back(cond_mov);

						return legal_te;
					}
#endif
				}
			}
		}
	}
	return legal_te;
}
//ここまでNSOなどのみで使用する


//legal_teの要素番号をランダムに返す
int AI::GetRandomMovePointer(size_t legal_size) {
	// 合法手がない状態で呼ばれた場合は異常なので停止する
	if (legal_size == 0) {
		fprintf(stderr, "Error: legal_size is 0 in GetRandomMovePointer\n");
		exit(1);
	}

	// 乱数生成器の初期化は重いので、各スレッドごとに1回だけ作って使い回す
	static thread_local mt19937_64 get_rand_mt(random_device{}());

	uniform_int_distribution<int> pointer(0, (int)legal_size - 1);	//0 から legal_size - 1 までの範囲の一様分布を定義

	// 0 から legal_size - 1 までのランダムな整数を返す
	return pointer(get_rand_mt);
}

//節点のUCB値を返す(未実装)
double AI::GetUCB(int playouts, int child_node_playouts, float child_node_value) {
	double UCB;
	if (child_node_playouts == 0) {
		UCB = 999;	//展開された子ノードが少なくとも1回は選択されるようになっている
	}
	else {
		double exploration_weight = 2.0; // UCBの調整パラメータ(定数C。小さいと収束しやすく、大きいと探索に特化する)
		UCB = ((double)child_node_value / (double)child_node_playouts) + exploration_weight * sqrt(2 * log((double)playouts) / (double)child_node_playouts);
	}

	//デバッグ用
	//printf("\n\nchild_node_playouts = %d\nchild_node_value = %d\n[UCB = %lf]\n\n",child_node_playouts,child_node_value,UCB);
	return UCB;
}

//子節点の展開
void TreeNode::Expand(AI& board, TreeNode* Expand_node, int player_name, bool uw_enable) {

	//着手候補手リスト作成
	Timeevaf.start(UCT_Expand_kouholist);
	vector <TE> legal_te = board.GetAllMoves(player_name, uw_enable);
	board.ordering(legal_te, player_name, board.m_ordering);
	
	Timeevaf.end(UCT_Expand_kouholist);

	// 子ノードを生成して、parent の children リストに追加
	for (int i = 0; i < (int)legal_te.size(); i++) {

		//ボード情報をコピー
		Timeevaf.start(UCT_Expand_board_copy);
		//AI tmp_board = Expand_node->tmp_board;
		Timeevaf.end(UCT_Expand_board_copy);

		//親節点からコピーした仮想ボードに着手
		Timeevaf.start(UCT_Expand_put_TE);
		//tmp_board.put_TE(legal_te[i]);
		Timeevaf.end(UCT_Expand_put_TE);

		//着手したボード情報や親節点情報を持った子節点を生成
		Timeevaf.start(UCT_Expand_TreeNode);
		//TreeNode* child = new TreeNode(tmp_board, legal_te[i], Expand_node);
		TreeNode* child = new TreeNode(legal_te[i], Expand_node);
		Timeevaf.end(UCT_Expand_TreeNode);
		Expand_node->children.push_back(child);
	}

	//展開した子節点をランダムに並び替えてみる(効果があるかは不明)
	//random_device get_rand_dev;
	//mt19937_64 get_rand_mt(get_rand_dev());
	//shuffle(children.begin(), children.end(), get_rand_mt);

}

void AI::random_ordering(vector<TE>& legal_te) {
	static thread_local mt19937_64 get_rand_mt(random_device{}());
	std::shuffle(legal_te.begin(), legal_te.end(), get_rand_mt);
}

void AI::amount_ordering(vector<TE>& legal_te, int player_name) {
#ifdef MO_DEBUG
		int i = 0;
#endif // MO_DEBUG
	// 各合法手に対して着手後のコマ数を計算し、ソートする
	for (TE mov : legal_te) {
		put_TE(mov,true);
		ordering_count.push_back(get_koma_data_size(player_name));
		pop_koma_data();

#ifdef MO_DEBUG
		fprintf(stderr, "[%d] = %d,", i, ordering_count[i]);
		i++;
#endif // MO_DEBUG
	}
	ordering_sortDescending(legal_te, ordering_count);
	ordering_count.clear();
}

void AI::size_ordering(vector<TE>& legal_te, int player_name) {
#ifdef MO_DEBUG
		int i = 0;
#endif // MO_DEBUG
	// 各合法手に対して着手後の候補数を計算し、ソートする
	for (TE mov : legal_te) {
		put_TE(mov,true);
		vector <TE> temp_legal_te = GetAllMoves(player_name);
		ordering_count.push_back((int)temp_legal_te.size());
		pop_koma_data();

#ifdef MO_DEBUG
		fprintf(stderr, "[%d] = %d,", i, ordering_count[i]);
		i++;
#endif // MO_DEBUG
	}
	ordering_sortAscending(legal_te, ordering_count);
	ordering_count.clear();
}

void AI::value_ordering(vector<TE>& legal_te,int player_name) {
#ifdef MO_DEBUG
		int i = 0;
#endif // MO_DEBUG
	// 各合法手に対して評価値でソートする
	for (TE mov : legal_te) {
		put_TE(mov,true);
		ValueBoard(m_level);
		ordering_count.push_back(ed.get_value(player_name));
		pop_koma_data();
#ifdef MO_DEBUG
		fprintf(stderr, "[%d] = %d,", i, ordering_count[i]);
		i++;
#endif // MO_DEBUG
	}
	ordering_sortDescending(legal_te, ordering_count);
	ordering_count.clear();
}

void AI::ordering_sortAscending(vector<TE>& legal_te, vector<int>& ordering_count) {
	for (int i = 0; i < (int)ordering_count.size() - 1; i++) {
		for (int j = i + 1; j < (int)ordering_count.size(); j++) {
			if (ordering_count[i] > ordering_count[j]) {//昇順
				int temp = ordering_count[i];
				ordering_count[i] = ordering_count[j];
				ordering_count[j] = temp;

				TE temp2 = legal_te[i];
				legal_te[i] = legal_te[j];
				legal_te[j] = temp2;
			}
		}
	}
}

void AI::ordering_sortDescending(vector<TE>& legal_te, vector<int>& ordering_count) {
	for (int i = 0; i < (int)ordering_count.size() - 1; i++) {
		for (int j = i + 1; j < (int)ordering_count.size(); j++) {
			if (ordering_count[i] < ordering_count[j]) {//降順
				int temp = ordering_count[i];
				ordering_count[i] = ordering_count[j];
				ordering_count[j] = temp;

				TE temp2 = legal_te[i];
				legal_te[i] = legal_te[j];
				legal_te[j] = temp2;
			}
		}
	}
}
void AI::ordering(vector<TE>& legal_te,int player_name,int m_ordering)
{
#ifdef MO_DEBUG
		std::cout << std::endl;
		for (const auto& move : legal_te) {
			std::cout << "前(" << move.get_to_pos_x() << "," << move.get_to_pos_y() << "),";
		}
		std::cout << std::endl;
		//printf("\nーーーーーーーーーーー%dーーーーーーーーーー\n", m_ordering);
#endif // MO_DEBUG

		switch (m_ordering) {
		case 1: // 着手後のコマ数が多い順
			amount_ordering(legal_te, player_name);
			break;
		case 2: // 着手後の候補数が少ない順
			size_ordering(legal_te, player_name);
			break;
		case 3: // 着手後の評価値が高い順
			value_ordering(legal_te, player_name);
			break;
		default: // ランダム
			random_ordering(legal_te);
		}

#ifdef MO_DEBUG
		std::cout << std::endl;
		for (const auto& move : legal_te) {
			std::cout << "後(" << move.get_to_pos_x() << "," << move.get_to_pos_y() << "),";
		}
		std::cout << std::endl;
#endif // MO_DEBUG
}
void AI::set_AI_parameter(int level, int depth, int AI_select, int ordering, int ordering_depth)
{
	m_level = level;
	m_search_depth = depth;
	m_AI_select = AI_select;
	m_ordering = ordering;
	m_ordering_depth = ordering_depth;
}

// ハッシュ値の組み合わせを行う汎用関数（Boostライブラリに基づく）
template <class T>
inline void hash_combine(std::size_t & seed, const T & v) {
	std::hash<T> hasher;
	// ハッシュ値を混合するロジック
	seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

// 必須: カスタムハッシュ関数（ゲッターを使って private メンバにアクセス）
struct TEHash {
	std::size_t operator()(const TE& d) const {
		std::size_t seed = 0;

		// 5つの private メンバのハッシュ値を順次組み合わせる
		hash_combine(seed, d.get_koma_type());
		hash_combine(seed, d.get_player_name());
		hash_combine(seed, d.get_from_pos());
		hash_combine(seed, d.get_to_pos());
		hash_combine(seed, d.get_additional_info());

		return seed;
	}
};

int AI::IIG(int player_name, TE* pmov) {

	leaf = 0;
	AI tmp_ai = *this;

	//実行時間管理変数定義、実行時間記録開始
	long lBefore = clock();
	double Time = 0;

	//評価値
	int total_count = 0; //試行回数

	std::unordered_map<TE, int, TEHash> counts;

	// m_ordering_depth 回だけPMCでプレイアウト
	tmp_ai.m_search_depth = m_ordering_depth;
	tmp_ai.m_level = 1;

	vector<KOMA> removed_km;

	//実行時間がn秒以上で探索終了
	while (Time < m_search_depth) {

		// 0. マスクフェーズ
		// アクセス権限のないコマを clear 

		removed_km.clear();

		//アクセス権限のないKOMA情報は pos=0, koma_type=0 に clear され，remote_km に元のKOMA情報が push_back される
		//tmp_ai.koma_data_print();
		tmp_ai.clear_not_allowed_player(player_name, removed_km);
		//tmp_ai.koma_data_print();

		// 1. 予測フェーズ
		// アクセス権限のないkoma情報を removed_km から予測して復元(復元手法の選択パラメータには m_ordering を流用)

#if IIG_MODE
		if (tmp_ai.game_select == GM_Millionaire && m_ordering == 1) {
			// 1. 入力データのセット
			if (tmp_ai.set_nn_input_millionaire(player_name, nn_data_in)) {

				int p_num = tmp_ai.get_player_num(); // 4人
				int out_num = p_num - 1;             // 3人(予測対象)

				// 2. 出力バッファの確保 (54 * 3人 + 1)
				int output_size = 54 * out_num + 1;
				nn_data_out.resize(output_size);

				// 3. 推論実行 (行数は 4人*5+1=21 に合わせる)
				// 引数の最後は output_size (163) を指定
				run_model(&iig_model,
					(float*)nn_data_in,
					nn_data_out, // または nn_data_out.data()
					54,
					(int)(RM_IIG_NN_INPUT_HALF * tmp_ai.get_player_num() + RM_IIG_1P_VIEW_FLAG),
					(int)nn_data_out.size());

				std::vector<Element> elements(54);
				int offset = 0;
				for (int i = 1; i < tmp_ai.get_player_num(); i++) {
					int target_p = (player_name + i) % tmp_ai.get_player_num();

					// 1. このプレイヤー用の 54要素を抽出するための一時的な vector を作成
					// nn_data_out.begin() + offset から 54個分をコピー
					std::vector<float> sub_data(nn_data_out.begin() + offset,
						nn_data_out.begin() + offset + 54);

					// 2. get_dec_order に一時的な vector を渡す (第2引数が vector& なのでこれで通る)
					get_dec_order(elements.data(), sub_data, 54);

					// 3. 予測データをセット
					tmp_ai.set_predicted_koma_data(target_p, elements.data(), removed_km);

					offset += 54;

#if IIG_DUMP
					FILE* fp_dall = fopen("iig_dump_all.csv", "a");
					FILE* fp_d = fopen("iig_dump.csv", "a");
					FILE* fp_do = fopen("iig_dump_org.csv", "a");
					for (int j = 0; j < RM_IIG_NN_INPUT_HALF * 2 + RM_IIG_1P_VIEW_FLAG; j++) {
						for (int i = 0; i < 54 - 1; i++) {
							fprintf(fp_dall, "%d,", nn_data_in[54 * j + i]);
						}
						fprintf(fp_dall, "%d\n", nn_data_in[54 * j + 54 - 1]);
					}
#endif


#if IIG_DUMP
					for (int kt = 0; kt < 54; kt++) {
						int knum = tmp_ai.count_koma_type(kt, (player_name == _1P) ? _2P : _1P);
						fprintf(fp_dall, "%d,", knum);
						fprintf(fp_d, "%d,", knum);
						fprintf(fp_do, "%f,", nn_data_out[kt]);
					}
					fprintf(fp_dall, "0\n"); // pass
					fprintf(fp_d, "0\n");
					fprintf(fp_do, "%f\n", nn_data_out[54]);
					fclose(fp_dall);
					fclose(fp_d);
					fclose(fp_do);
#endif
				}
			}
		}
#endif

		std::random_device get_rand_dev;
		std::mt19937_64 get_rand_mt(get_rand_dev());
		std::shuffle(removed_km.begin(), removed_km.end(), get_rand_mt); //元の並びがわからないようにシャッフル
		tmp_ai.set_unknown_koma_data(removed_km); // 残りのデータをランダム復元

		//fprintf(stderr, "--------------------------------------\n");
		//koma_data_print();

		// 2. プレイアウトフェーズ
		// 復元状態でのプレイアウト leaf は PMC でインクリメントされる

		TE cond_mov;
		tmp_ai.PrimalMonteCarlo(player_name, &cond_mov);
		//NegaScout(m_search_depth, player_name, -(WIN_VALUE * 10), (WIN_VALUE * 10), &cond_mov); //暫定的に NS を使用
		leaf += tmp_ai.leaf;
		tmp_ai.leaf = 0;

		//fprintf(stderr, "pn=%d, kt=%d, (%d %d)->(%d %d) %c\n", cond_mov.get_player_name(), cond_mov.get_koma_type(),
		//	cond_mov.get_from_pos_x(), cond_mov.get_from_pos_y(), cond_mov.get_to_pos_x(), cond_mov.get_to_pos_y(), cond_mov.get_additional_info());

		total_count++;

		counts[cond_mov]++;


		/*
		int ainfo_idx = 0;

		if (cond_mov.is_pass())
		{
			win_count[koma_type_quantity * play_comand_additional_information_quantity]++;
		}
		else
		{
			for (int i = 0; i < play_comand_additional_information_quantity; i++)
			{
				if (play_comand_additional_information[i] == cond_mov.get_additional_info()) {
					ainfo_idx = i;
					break;
				}
			}
			int km_idx = get_object_idx(cond_mov.get_koma_type());

			if (cond_mov.get_koma_type() < 0 || km_idx > koma_type_quantity || ainfo_idx >= play_comand_additional_information_quantity)
			{
				fprintf(stderr, "win_count overflow[%d] (%d %d)(%d %d)\n", cond_mov.get_koma_type() * play_comand_additional_information_quantity + ainfo_idx,
					cond_mov.get_koma_type(), koma_type_quantity, ainfo_idx, play_comand_additional_information_quantity);
				exit(1);
			}
			win_count[ km_idx * play_comand_additional_information_quantity + ainfo_idx]++; // 現状は koma_type は 1～koma_type_quantity
		}
		*/

		//lBefore定義時から何秒たったか算出(ms)
		Time = static_cast<double>(1000.0 * (clock() - lBefore) / CLOCKS_PER_SEC);



		//fprintf(stderr, "%d (%d wc[%d]=%d)\n", total_count, cond_mov.get_koma_type(), cond_mov.get_koma_type() * play_comand_additional_information_quantity + ainfo_idx,
		//	win_count[(cond_mov.get_koma_type() * play_comand_additional_information_quantity + ainfo_idx)]);
		//fprintf(stderr, "(%f %d) %d\n", Time, backup_search_depth, leaf);
	}

	if (counts.empty()) {
		fprintf(stderr, "Error: IIG counts is empty\n");
		return 0;
	}

	auto max_it = std::max_element(counts.begin(), counts.end(),
		[](const auto& a, const auto& b) {
			return a.second < b.second;
		}
	);

	const TE& most_freq_mov = max_it->first;
	int max_count = max_it->second;

	pmov->setp(player_name, most_freq_mov.get_koma_type(), most_freq_mov.get_from_pos(), most_freq_mov.get_to_pos(), most_freq_mov.get_additional_info());

	/*
	int best_kt = 0;
	int best_ainfo = 0;
	int best_win_count = 0;
	for (int idx = 0; idx < (int)win_count.size(); idx++) {
		if (best_win_count < win_count[idx]) {
			if (idx / play_comand_additional_information_quantity == koma_type_quantity)
				best_kt = 0;
			else
				best_kt = koma_board_object_number[idx / play_comand_additional_information_quantity];
			best_ainfo = idx % play_comand_additional_information_quantity;
			best_win_count = win_count[idx];
			//fprintf(stderr, "(%d %d %d)\n", best_kt, idx % play_comand_additional_information_quantity, win_count[idx]);
		}
		//fprintf(stderr, "(%s %c %d)\n", koma_display_object[idx / play_comand_additional_information_quantity], play_comand_additional_information[idx % play_comand_additional_information_quantity], win_count[idx]);
	}

	if (best_kt == 0)
		pmov->set_PASS(player_name);
	else
		pmov->set(player_name, best_kt, 0, 0, 0, 0, play_comand_additional_information[best_ainfo]);
	*/

	return ((int)(max_count * 100 / total_count));
}
