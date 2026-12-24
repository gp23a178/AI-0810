#pragma once

#include "OVERALL.h"

#define PRINT_ILlegal 1  //合法手のデバッグ用

extern int g_ewidth;
extern int g_ewidth_bit;
extern int g_ewidth_mask;

extern int adj_pos[8];

//関数の戻り値
#define KD_ERROR -10000
#define DATA_NONE -1000

#if IIG_MODE
typedef struct {
	float value;
	int index;
} Element;
#endif

struct KOMA
{
	int pos;			//座標
	int koma_type;	//コマの種類
};

class KOMA_DATA
{
public:

//======================================ユーザーが変更する部分========================================

	int player_access_privileges_init[3] = { _AA, _AA, _AP_TOTAL };	//プレイヤのアクセス権(完全情報ゲームでは使わない)

	int* player_access_privileges = player_access_privileges_init;

#if PRINT_ILlegal
	int illegal_id = -1;
#endif
	vector<int> end_id; //終局条件 特に設定されていない場合は -1


//====================================================================================================

	int game_select = GM_OTHELLO; //プレイするゲームを指定する変数
	int height = 1;	//縦横別でボードを形成したい
	int width = 1;

//====================================ユーザーが使う関数=============================================

	//------------------------------データの変更---------------------------------
	//koma_dataに関する変更
	/*
	void sort_koma_type(int player_name) { std::sort(koma_data[NEWEST_IDX][player_name].begin(), koma_data[NEWEST_IDX][player_name].end(), 
		[](KOMA& s1, KOMA& s2) {return s1.koma_type < s2.koma_type; });}; // koma_data[NEWEST][player_name]を .koma_type で昇順にソート
	*/
	void sort_koma_type(int player_name) {
		std::sort(koma_data[NEWEST_IDX][player_name].begin(), koma_data[NEWEST_IDX][player_name].end(),
			[](KOMA& s1, KOMA& s2) {int s1kt = (s1.koma_type >= 35) ? s1.koma_type - 16 : s1.koma_type;
									int s2kt = (s2.koma_type >= 35) ? s2.koma_type - 16 : s2.koma_type; return s1kt < s2kt; });
	}; // koma_data[NEWEST][player_name]を .koma_type で昇順にソート
	bool add_koma_data(int pos, int koma_type, int player_name);//盤面に駒を追加する
	bool add_koma_data(int koma_type, int player_name);//koma_data_addの座標を無くしたバージョン
	bool add_begin_koma_data(int koma_type, int player_name);//koma_dataの先頭に追加(副露用)
	void insert_koma_data(int koma_type, int player_name, int idx);//koma_type を idx の左側に挿入
	void change_koma_data(int koma_type, int player_name, int idx);//koma_type を idx の左側に挿入
	bool del_koma_data(int pos);		//盤面の指定された座標の駒を削除
	bool del_koma_data(int koma_type, int player_name);//koma_data_deleteの座標を無くしたバージョン
	bool move_koma_data(int from_pos, int to_pos, int koma_type, int player_name);		//駒の盤面内での移動を行う

	void kd_push_back() {
		koma_data.push_back(koma_data[NEWEST_IDX]);
		koma_data_extension.push_back(koma_data_extension[NEWEST_IDX_EX]);
	};
	bool kd_pop_back() {
		if (koma_data.size() <= 1) return false;
		else
		{
			koma_data.pop_back();
			koma_data_extension.pop_back();
			set_board();
		}
		return true;
	};

	//盤面に関する変更
	void set_board(int xy_pos ,int koma_type);//盤面の指定の座標にコマタイプを入れる
	int get_board(int xy_pos);//盤面の指定の座標のコマタイプを返す
	void set_pnboard(int xy_pos, int player_name);//盤面の指定の座標にプレイヤー名を入れる
	int get_pnboard(int xy_pos);//盤面の指定の座標のプレイヤー名を返す
	void set_board_and_pnboard(int pos, int koma_type, int player_name);//koma_data_addした後，ボード情報を書き換えるときに使う
	void del_bd_and_pnboard(int pos); //koma_data_deleteした後，ボード情報を書き換えるときに使う	

	//--------------------------------------------------------------------------


	//------------------------------データの検索---------------------------------
	//koma_dataに関する検索
	void set_player_num(int val) { m_player_num = val; };
	int get_player_num() const { return m_player_num; };
	int get_max_player_num() { return (int)koma_data[NEWEST_IDX].size(); };

	int pn_to_disppn(int pn) { return pn + 1; }; // 表示用・EXT_KOMA_DATA用に +1 将来的には等しくしたい
	int disppn_to_pn(int disppn) { return disppn - 1; }; // EXT_KOMA_DATAからの変換 将来的には等しくしたい

	//盤面に関する検索
	int get_koma_type_from_board(int pos);		//指定された座標に何の駒があるかを調べる(盤外のチェックはしない)
	int get_koma_type_from_board(int x, int y);		//指定された座標に何の駒があるかを調べる(盤外の座標の場合はERROE(-10000)を返す)
	int get_player_name_from_pnboard(int pos);		//指定された駒がどのプレイヤーの駒なのかを調べる(盤外のチェックはしない)
	int get_player_name_from_pnboard(int x, int y);		//指定された駒がどのプレイヤーの駒なのかを調べる。該当データがなかった場合はDATA_NONE(-1000)を返す
	int count_koma_type(int koma_type,int player_name);		//指定された駒が何個存在するか調べる(手持ちの駒も数える)
	int get_koma_data_size(int player_name);		//指定されたプレイヤーの駒を全て数える。(手持ちも数える)
	int get_koma_type(int player_name, int koma_size);//指定された配列のコマタイプを教える。	

//====================================================================================================
	
//==================不完全情報ゲーム用==============================

	const KOMA CLEARED_KM = { -1, -1 };
	void clear_not_allowed_player(int player_name, vector<KOMA>& removed_koma);
	bool set_unknown_koma_data(const vector<KOMA> &restored_koma);
#if IIG_MODE
	bool set_predicted_koma_data(int player_name, Element* elements, vector<KOMA>& removed_koma);
#endif

//==================================================================
	
	//デバッグ
	int get_koma_data(int player_name, int idx); // debug 用なので通常動作時は使わないことが望ましい。
	void set_koma_data(int player_name, int idx, int koma_type); // SETBOARD用なので通常動作時は使わないことが望ましい。

	//クリア
	void Clear_koma_data(int max_player_num);
	void Clear_player(int player_num); //特定のプレイヤのコマをリセット(setboard用)
	void Clear_board();
	void Clear_practical_board(); //内部だけクリア

	//それ以外
	bool In_board(int x,int y);//指定の座標が盤面内にあるかどうか
	int board_max_size();//実際の盤面の最大値(持ち駒を表す座標)
	int get_x(int koma_size, int player_name);//プレイヤーとコマサイズを指定し、そのX座標を算出する
	int get_y(int koma_size, int player_name);//プレイヤーとコマサイズを指定し、そのY座標を算出する
	int get_pos(int koma_size, int player_name);//プレイヤーとコマサイズを指定し、その座標を算出する

	size_t get_koma_data_ext_size() { return koma_data_extension[NEWEST_IDX_EX].size(); }
	int get_koma_data_ext(int idx) { return koma_data_extension[NEWEST_IDX_EX][idx]; }
	void set_koma_data_ext(int value) { koma_data_extension[NEWEST_IDX_EX].push_back(value); }
	void clear_koma_data_ext() { koma_data_extension[NEWEST_IDX_EX].clear(); }
	bool change_koma_data_ext(int idx, int value);

	void copy_koma_data(const KOMA_DATA& other) {
		koma_data = other.koma_data;
		koma_data_extension = other.koma_data_extension;
		board = other.board;
		player_name_board = other.player_name_board;
	}

	int get_max_round() { return m_max_round; };
	int get_round() { return m_round; };
	int get_max_phase() { return m_max_phase; };
	int get_phase() { return m_phase; };
	int get_tscore(int player_name) { return m_tscore[player_name]; };
	void set_max_round(int value) { m_max_round = value; };
	void set_round(int value) { m_round = value; };
	void inc_round() { m_round++; };
	void set_max_phase(int value) { m_max_phase = value; };
	void set_phase(int value) { m_phase = value; };
	void set_tscore(int player_name, int value) { m_tscore[player_name] = value; };
	void init_tscore() { m_tscore.clear(); m_tscore.resize(get_player_num(), m_initial_tscore);}
	void set_initial_tscore(int value) { m_initial_tscore = value; };

private:
//=======================================プライベート(ユーザーは見なくていい)=======================================

	//データ構造
	vector<vector<vector<KOMA>>> koma_data;
	vector<vector<int>> koma_data_extension; // koma_data では把握できない盤面情報(chess の en passant対象のポーン, 囲碁のコウなど)
	int m_player_num = 2; //プレイヤ数
	vector<int> board;
	vector<int> player_name_board;
	vector<int> score;
	int m_max_round = 1;
	int m_round = -1;
	int m_max_phase = 1;
	int m_phase = 0;
	int m_initial_tscore = 0;
	vector<int> m_tscore; // max_round 終了時に tscore が多いプレイヤが勝利
	//-------------データ構造に関する関数-------------
	//koma_dataに関係する関数
	//データの変更
	void set_board();

	//---------------------------------------------------
};