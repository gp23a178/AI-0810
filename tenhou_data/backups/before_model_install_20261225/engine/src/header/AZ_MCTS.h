#pragma once

#include "BOARD.h"
#include <unordered_map>

#if TF_MODE

using namespace std;

#define CPUCT 1.0f
#define EPS 1e-8f
#define tempThreshold 15   //prob処理切り替え試合数

struct hash_sa
{
	string s; //盤面の文字変換+posの文字変換
	int a; // pos
	float q; // ucb
	int n; // edge(s,a) 到達数
};

struct hash_s
{
	string s; //盤面の文字変換
	int n; // node(s) 到達数
  //float *p; // NN出力 policy
	//float *v; // vaildmoves
	vector<float> p; // NN出力 policy
	vector<float> v; // vaildmoves
	//int e; // 終局判定
};

class AZ_HASH
{
public:

	unordered_map <string, float> Qsa;
	unordered_map <string, int>   Nsa;
	unordered_map <string, int>   Ns;
	unordered_map <string, vector<float>>   Ps;
	unordered_map <string, vector<float>>   Vs;
	unordered_map <string, int>   Es;

	//vector<hash_sa> hsa;
	//vector<hash_s>  hs;
	int num_episode = 0;

	bool weak_flag = false;

	//int search_Ps(string s); // sにマッチするものを hs から探索して idx を返す。マッチしない場合は -1
	//int search_Qsa(string s, int a); // s, a にマッチするものを hsa から探索して idx を返す。マッチしない場合は -1
	//void init_hash();
};

class AZ_MCTS : public BOARD
{
public:

	int MLPredict(int lv, int player_name, TE* pmov, int &leaf);

	int getActionProb(AZ_HASH& azh, int player_name, TE* pmov, int depth, int level, int ordering, int ordering_depth);
	float search(AZ_HASH& azh, int player_name, int level);
	void search_no_recursive(AZ_HASH& azh, int player_name, int level);
	void search_nr_parallel(AZ_HASH& azh, int player_name, int level, int ordering_depth);
	void search_nrp_bulk(AZ_HASH& azh, int player_name, int level, int ordering_depth);
	//string get_board_string(int player_name); // RULESに移動
	string add_action_string(string s, int action);
	//void set_nn_input(int player_name, float* data);
	int get_action_size() { return width * height + 1; } // pass あり, 持ち駒から盤面の着手のみの場合};

	// debug & GTP
	void Print_Board(int mode, RULES_and_MAKE_MOVE& rm, FILE* fp = stderr);		//盤面を表示する関数 mode=0 盤内のみ, mode=1 境界も出力
};

#endif