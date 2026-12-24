#pragma once
#include "KOMA_DATA.h"
#include "REN_DATA.h"
#include <functional>
#include<chrono>
#include<fstream>
#include<iomanip>

extern int assist_param[B_ASSIST_NUM];

//勝敗判定で使うクラス
#define ED_INIT -1
#define ED_UNRESOLVED 8 //勝敗判定はしたが決着がついていない場合
#define ED_DRAW  9

#define RM_IIG_NN_INPUT_HALF 5 // 各プレーヤの過去の捨て札を何ターン分使うか
#define RM_IIG_1P_VIEW_FLAG 1  // 0(1P持ち札を使用しない) or 1(使用する)
#define RM_IIG_DUMP 1 // 機械学習用DUMPをしない・する (現状は大富豪のみ)

class END_DATA
{
public:
	void set_win_player(int player_name) { status = player_name; };
	void set_unresolved() {status = ED_UNRESOLVED;};
	void set_draw() { status = ED_DRAW; };
	void init(int player_num) { 
		status = ED_INIT; 
		info.resize(player_num); 
		value.resize(player_num);
		for (int p = 0; p < player_num; p++) {
			info[p] = 0;
			value[p] = 0;
		}
	};
	bool is_end() const { return (status != ED_INIT && status != ED_UNRESOLVED) ? true : false; };
	bool is_draw() const { return (status == ED_DRAW) ? true : false; };
	bool is_unresolved() const {return(status == ED_UNRESOLVED) ? true : false;};
	int  get_win_player() const { return status; };
	int  get_info(int player_name) const { return info[player_name]; };
	int  get_value(int player_name) const { return value[player_name]; };
	vector<int> get_value() const { return value; }
	void  set_info(int player_name, int val) { info[player_name] = val; };
	void  add_info(int player_name, int val) { info[player_name] += val; };
	void  set_value(int player_name, int val) { value[player_name] = val; };
	void  set_win_value(int player_num = 2)
	{
		if (get_win_player() <= player_num) {
			set_value(get_win_player(), WIN_VALUE);
			for (int pn = _1P; pn < player_num; pn++) {
				set_value(pn, -WIN_VALUE);
			}
			set_value(get_win_player(), WIN_VALUE);
		}
		else {
			for (int pn = _1P; pn < player_num; pn++) {
				set_value(pn, 0);
			}
		}
	}

private:
	int  status = ED_INIT;
	vector<int> value; // [planyer_name] 各playerの評価値
	vector<int> info; // [planyer_name] 各playerの情報 information_1P/2P の代替
};

//着手に関する情報が入る構造体

//着手をパスする時の座標
#define PASS_POS -100
//投了する時の座標
#define RESIGN_POS -200

class TE
{
public:

	void set_koma_type(int kt) { koma_type = kt; };
	void set_player_name(int pn) { player_name = pn; };
	void set_from_pos(int x, int y) { from_pos = xy_to_pos(x, y); }
	void set_from_pos(int pos) { from_pos = pos; }
	void set_to_pos(int x, int y) { to_pos = xy_to_pos(x, y); }
	void set_to_pos(int pos) { to_pos = pos; }
	void set_additional_info(char ai) { additional_information = ai; };

	int get_koma_type() const { return koma_type; };
	int get_player_name() const { return player_name; };
	int get_from_pos_x() const { return pos_to_x(from_pos); }
	int get_from_pos_y() const { return pos_to_y(from_pos); }
	int get_from_pos() const { return from_pos; }
	int get_to_pos_x() const { return pos_to_x(to_pos); }
	int get_to_pos_y() const { return pos_to_y(to_pos); }
	int get_to_pos() const { return to_pos; }
	char get_additional_info() const { return additional_information; };

	bool is_pass() { return (to_pos == PASS_POS);  }
	bool is_resign() { return (to_pos == RESIGN_POS); }

	void setp(int pn, int kt, int fpos, int tpos, char additional_info)
	{
		//eheight = height + 2;
		koma_type = kt;
		player_name = pn;

		from_pos = fpos;
		to_pos = tpos;

		additional_information = additional_info;
	}

	void set(int pn, int kt, int from_x, int from_y, int x, int y, char additional_info)
	{
		//eheight = height + 2;
		koma_type = kt;
		player_name = pn;

		from_pos = xy_to_pos(from_x, from_y);
		to_pos = xy_to_pos(x, y);

		additional_information = additional_info;
	}

	void TM_set(int pn, int kt, int x, int y, char additional_info)
	{
		koma_type = kt;
		player_name = pn;

		from_pos = KOMA_TEMOCHI;
		to_pos = xy_to_pos(x, y);

		additional_information = additional_info;
	}
	void set_PASS(int pn)
	{
		player_name = pn;
		set_PASS();
	}
	void set_PASS()
	{
		to_pos = PASS_POS;
	}

	// 必須: 等価演算子（キーが等しいか判定するため）
	bool operator==(const TE& other) const {
		return koma_type == other.koma_type &&
			player_name == other.player_name &&
			from_pos == other.from_pos &&
			to_pos == other.to_pos &&
			additional_information == other.additional_information;
	}

private:

	int koma_type = 0;		//駒の種類
	int player_name = _1P;	//1Pの駒か2Pの駒か
	int from_pos = 0;		//移動前のx座標とy座標を一次元にまとめた座標(手持ちからの場合はKOMA_TEMOCHIが入る)
	int to_pos = 0;			//着手後のx座標とy座標を一次元にまとめた座標(パスの場合はPASSが入る)

	char additional_information = ' ';		//追加の情報（将棋でいうと駒の成りを許可するかどうかなど）。playコマンドの末尾に付けた文字がここに入る

};

class RULES_and_MAKE_MOVE : public KOMA_DATA
{
private:
	// 1. 型定義（可読性のため）
	using LegalFuncPtr = bool (RULES_and_MAKE_MOVE::*)(TE, bool);
	using PutTeBeforeFuncPtr = bool (RULES_and_MAKE_MOVE::*)(TE);
	using PutTeAfterFuncPtr = bool (RULES_and_MAKE_MOVE::*)(TE);

	// 2. 決定した関数を保持する変数
	LegalFuncPtr active_legal_func = nullptr;
	PutTeBeforeFuncPtr active_put_TE_before_func = nullptr;
	PutTeAfterFuncPtr active_put_TE_after_func = nullptr;

	// 各ゲームの関数群

	// 合法手判定
	bool legal_igo(TE mov, bool uw_flag);
	bool legal_othello(TE mov, bool uw_flag);
	bool legal_shogi(TE mov, bool uw_flag);
	bool legal_nocca(TE mov, bool uw_flag);
	bool legal_connect4(TE mov, bool uw_flag);
	bool legal_gomoku(TE mov, bool uw_flag);
	bool legal_chess(TE mov, bool uw_flag);
	bool legal_checkers(TE mov, bool uw_flag);
	bool legal_comjong(TE mov, bool uw_flag);
	bool legal_millionaire(TE mov, bool uw_flag);
	bool legal_chinesecheckers(TE mov, bool uw_flag);
	bool legal_quoridor(TE mov, bool uw_flag);
	bool legal_poker(TE mov, bool uw_flag);


	//着手直前の追加処理(将棋のコマ取りなど)。パスの時の処理もここ
	bool put_TE_before_process_default(TE move) { return true; }; //特に何もしない場合はこれを使う
	bool put_TE_before_process_igo(TE mov);
	bool put_TE_before_process_shogi(TE mov);
	bool put_TE_before_process_nocca(TE mov);
	bool put_TE_before_process_gomoku(TE mov);
	bool put_TE_before_process_chess(TE mov);
	bool put_TE_before_process_checkers(TE mov);
	bool put_TE_before_process_comjong(TE mov);
	bool put_TE_before_process_millionaire(TE mov);
	bool put_TE_before_process_chinesecheckers(TE mov);
	bool put_TE_before_process_quoridor(TE mov);
	bool put_TE_before_process_poker(TE mov);

	//着手後の追加処理。(オセロのひっくり返し。将棋の成り)
	bool put_TE_after_process_igo(TE mov);
	bool put_TE_after_process_othello(TE mov);
	bool put_TE_after_process_shogi(TE mov);
	bool put_TE_after_process_nocca(TE mov);
	bool put_TE_after_process_connect4(TE mov);
	bool put_TE_after_process_gomoku(TE mov);
	bool put_TE_after_process_chess(TE mov);
	bool put_TE_after_process_checkers(TE mov);
	bool put_TE_after_process_comjong(TE mov);
	bool put_TE_after_process_millionaire(TE mov);
	bool put_TE_after_process_chinesecheckers(TE mov);
	bool put_TE_after_process_quoridor(TE mov);
	bool put_TE_after_process_poker(TE mov);

public:

	//====================================RULES.cpp=======================================
	// 近日中に vector に移行することで以下の初期化用変数は削除したい
	string koma_display_object_init[2] = { "●"  ,  "〇" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
	string koma_command_name_init[2] = { "w"   ,   "b" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること
	void koma_data_dumpf(std::ostream& os);
	void koma_data_dumpf(FILE* fpo);

	// 3. ゲーム開始時に1回だけセット（ここで switch を使う）
	void set_game_mode(int game_select) {
		switch (game_select) {

		case GM_IGO:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_igo; 
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_igo;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_igo;
			break;
		case GM_OTHELLO: 
			active_legal_func = &RULES_and_MAKE_MOVE::legal_othello; 
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_default;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_othello;
			break;
		case GM_SHOGI:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_shogi;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_shogi;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_shogi;
			break;
		case GM_NOCCA_NOCCA:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_nocca;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_nocca;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_nocca;
			break;
		case GM_CONNECT_FOUR:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_connect4;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_default;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_connect4;
			break;
		case GM_GOMOKU:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_gomoku;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_gomoku;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_gomoku;
			break;
		case GM_CHESS:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_chess;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_chess;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_chess;
			break;
		case GM_CHECKERS:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_checkers;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_checkers;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_checkers;
			break;
		case GM_MAHJONG:
		case GM_SUZUMEJONG:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_comjong;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_comjong;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_comjong;
			break;
		case GM_Millionaire:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_millionaire;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_millionaire;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_millionaire;
			break;
		case GM_CHINESE_CHECKERS:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_chinesecheckers;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_chinesecheckers;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_chinesecheckers;
			break;
		case GM_QUORIDOR:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_quoridor;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_quoridor;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_quoridor;
			break;
		case GM_POKER:
			active_legal_func = &RULES_and_MAKE_MOVE::legal_poker;
			active_put_TE_before_func = &RULES_and_MAKE_MOVE::put_TE_before_process_poker;
			active_put_TE_after_func = &RULES_and_MAKE_MOVE::put_TE_after_process_poker;
			break;
		default:
			active_legal_func = nullptr; 
			active_put_TE_before_func = nullptr;
			active_put_TE_after_func = nullptr;
			break;
		}
	}

	// 4. 呼び出し用

	// uw_flag (unwriten ルール用フラグ デフォルト false,  AIの探索で候補手を絞りたい場合に true) 
	inline bool legal(TE mov, bool uw_flag) {
		// nullチェックすら省きたい場合は、セット時に必ず有効な値を保証する
		return (this->*active_legal_func)(mov, uw_flag);
	}

	inline bool put_TE_before_process(TE mov) {
		// nullチェックすら省きたい場合は、セット時に必ず有効な値を保証する
		return (this->*active_put_TE_before_func)(mov);
	}

	inline bool put_TE_after_process(TE mov) {
		// nullチェックすら省きたい場合は、セット時に必ず有効な値を保証する
		return (this->*active_put_TE_after_func)(mov);
	}

	//処理
	void reset_Board(int level, int sb_debug = 0);

	void state_board(int level, int sb_debug = 0);		//sb_debug デフォルト0，デバッグ用などで特定の盤面にしたい場合はそのIDを渡す
	void state_board_igo(int sb_debug);
	void state_board_othello(int level, int sb_debug);
	void state_board_shogi(int sb_debug);
	void state_board_nocca(int sb_debug);
	void state_board_gomoku(int sb_debug);
	void state_board_chess(int sb_debug);
	void state_board_checkers(int sb_debug);
	void state_board_mahjong(int sb_debug);
	std::string mahjong_public_observation(int observer);
	void state_board_millionaire(int sb_debug);
	void state_board_suzumejong(int sb_debug);
	void state_board_chinesecheckers(int sb_debug);
	void state_board_quoridor(int sb_debug);
	void state_board_poker(int sb_debug);

	// checker only
	int enable_mov(const TE& mov); // RULES_checkers.cpp で定義
	// chinesecheckers only
	int ccenable_mov(const TE& mov);// RULES_chinesecheckers.cppで定義
	// shogi only
	void set_assist_param_shogi(const vector<int>& assist_in);
	// mahjong only
	void set_assist_param_mahjong(const vector<int>& assist_in);
	// suzumejong only
	void set_assist_param_suzumejong(const vector<int>& assist_in);

	void check_game_end(int level=2);		//勝敗判定			合法手が存在するか確かめたい場合はcheck_legal_exist()、合法手の数を確かめたい場合はget_legal_num()を使えばよい。
	void check_game_end_igo();
	void check_game_end_othello(int level); // othello は level によっては積極的に負けに行くため終局判定で level を使用 
	void check_game_end_shogi();
	void check_game_end_nocca();
	void check_game_end_connect4();
	void check_game_end_gomoku();
	void check_game_end_chess();
	void check_game_end_checkers();
	void check_game_end_comjong();
	void check_game_end_millionaire();
	void check_game_end_chinesecheckers();
	void check_game_end_quoridor();
	void check_game_end_poker();
	int search_row(int st_x, int st_y, int inc_x, int inc_y, int player_name, bool value_flag);

	void init_koma_array_igo();
	void init_koma_array_othello();
	void init_koma_array_shogi();
	void init_koma_array_nocca();
	void init_koma_array_connect4();
	void init_koma_array_gomoku();
	void init_koma_array_chess();
	void init_koma_array_checkers();
	void init_koma_array_millionaire();
	void init_koma_array_mahjong();
	void init_koma_array_suzumejong();
	void init_koma_array_chinesecheckers();
	void init_koma_array_quoridor();
	void init_koma_array_poker();

	int get_next_player(int player_name); // 次プレイヤを取得(定義のないゲームは 1P->2P, 2P->1Pになる)
	int get_next_player_checkers(int player_name);
	int get_next_player_comjong(int player_name);
	int get_next_player_millionaire(int player_name);
	int get_next_player_chinesecheckers(int player_name);
	int get_next_player_quoridor(int player_name);
	int get_next_player_poker(int player_name);

	void change_tscore();
	void change_tscore_poker();

	void print_koma_data_ext_mahjong(FILE* fp = stderr);
	void print_koma_data_ext_daifugo(FILE* fp = stderr);
	void print_koma_data_ext_suzume(FILE* fp = stderr);

	//AIとMAKE_MOVEの同じ箇所を関数化する
    vector <TE> FindLegalMov_tm_put_te_all(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable = true);
	vector <TE> FindLegalMov_tm_put_te_and_move_te_and_tm_put_te_all(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable = true);
	vector <TE> FindLegalMov_tm_put_te_and_move_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable = true);
	vector <TE> FindLegalMov_tm_put_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable = true);
	vector <TE> FindLegalMov_move_te(TE* cond_mov, int player_name, vector<TE>& legal_te, int mode, bool uw_enable = true);
	vector <TE> FindLegalMov_koma_type(TE* cond_mov, int player_name, vector<TE> &legal_te, int mode, bool uw_enable = true);

	//assistコマンド用
	void set_assist_param(const vector<int>& assist_in);

	//変数
	int first_move_player_name = _1P; // 先手かどうかがルールに関与するケースがあるので GTP.cpp から移動

	END_DATA ed;

	bool use_ren_flag = false; //trueにするとデータ構造として連を利用する
	REN_DATA rd;

#if DEBUG_Past_TE
	vector<TE> past_TE;
#endif

	int koma_type_quantity;
	vector<int> koma_board_object_number;	//処理における駒の名前
	string* koma_display_object = koma_display_object_init;	  //表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
	string* koma_command_name = koma_command_name_init;	    //コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること
	int get_object_idx(int koma_type)
	{
		for (int kidx = 0; kidx < koma_type_quantity; kidx++) {
			if (koma_board_object_number[kidx] == koma_type)
				return kidx;// koma_board_object_nmber は数字順に並んでいるとは限らない（将来的には要修正）
		}
		return 0; //実質 Error
	};

	//AIがplayコマンドの末尾に付ける付加情報の種類を知るための配列
	vector<char> play_comand_additional_information{ ' ' };		//playコマンド末尾に付けうる付加情報を書く。AIはここに書いた付加情報を付けた着手も考慮したうえで最善手を探してくれる。
	//                               例えば将棋なら{ ' ' , y ,n }; みたいな(成りを許可する場合はy、しない場合はnみたいに)
	//                                               ↑
	//										 これは付加情報なしの場合の着手。常に付加情報がついたplayコマンドしか使わないゲームの場合は消していい。それ以外なら消さないこと。
	int play_comand_additional_information_quantity = (int)play_comand_additional_information.size();

	//AI
	void Value_igo(int level); // level 0=1
	void Value_othello(int level); // 全て違う(0は負けに来る)
	void Value_shogi(int level); // 全て違う
	void Value_nocca(int level); // 全て違う
	void Value_connect4(int level); // level 0=1
	void Value_gomoku(int level); // 全て違う
	void Value_chess(int level); // level 0=1
	void Value_checkers(int level); // level 0=1
	void Value_millionaire(int level); // level 0=1=2
	void Value_mahjong(int level); // level 0=1=2
	void Value_suzumejong(int level); // level 0=1=2
	void Value_chinesecheckers(int level); // level=0=1
	void Value_quoridor(int level);	//level 0=1=2
	void Value_poker(int level);

	int m_masu_idx = 0; // どの評価テーブルを使うか
	void set_value_masu(const vector<int>& value_masu_seed);

	void ValueBoard(int level);				//盤面を評価して ed にセット(ユーザーは触る必要なし)
	int value_player = _2P;					//評価値の基準になるプレイヤー

	bool set_nn_input_millionaire(int player_name, float* data);

#if TF_MODE
	string get_board_string(int player_name);
	void set_nn_input(int player_name, float* data);
#endif

	RULES_and_MAKE_MOVE();

	// debug & GTP
	void Print_Board(int mode, FILE* fp = stderr);		//盤面を表示する関数 mode=0 盤内のみ, mode=1 境界も出力
	void Past_Print_Board(int max_num, FILE* fp = stderr);		//最大 max_num 手前までの盤面を表示
	void Print_TM_board(int player_name);

	void koma_data_print(FILE* fp = stderr);
	void print_koma_data_ext(FILE* fp = stderr);
	//void koma_data_dumpf(FILE* fpo); // 不完全情報ゲーム arena 用 & test用->RULE へ

	//=====================================================================================




	//====================================MAKE_MOVE.cpp=======================================

		//ユーザーが使う関数
	bool check_legal_exist(int player_name, bool pass_flag = true); // player_name側に合法手(着手可能手)が存在すればtrue ※合法手判定では使用できない
	int  get_legal_num(int player_name); // player_name 側の合法手(着手可能手)の数を数える　※合法手判定では使用できない



	//------------------------ユーザーは見なくていい---------------------
	bool check_put_TE(TE mov, bool uw_flag = false);
	bool put_TE(TE mov, bool push_back_flag);
	//-----------------------------------------------------------------------

	// koma_data.h から移動
	void push_koma_data() { 
		kd_push_back();
		if (use_ren_flag) {
			rd.push();
		}
	};
	bool pop_koma_data() { 
		if (kd_pop_back()) {
#if DEBUG_Past_TE
			past_TE.pop_back();
#endif
			if (use_ren_flag) {
				rd.pop();
			}
			return true;
		}
		return false;
	};

#if DEBUG_Past_TE
	TE get_past_TE() { return past_TE[past_TE.size() - 1]; };
#endif
	
	void print_TE(TE mov, FILE* fp = stderr)
	{
		std::fprintf(fp, "\n Interepreted command: %s", players_name[mov.get_player_name()].c_str());
		if (mov.is_pass())
			std::fprintf(fp, " pass");
		else {
			std::fprintf(fp, " %s", koma_command_name[get_object_idx(mov.get_koma_type())].c_str());
			if (board_usage_flag) {
				if (is_tm(mov.get_from_pos()))
					std::fprintf(fp, "  TM to %c%d  %c",
						'@'+mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_additional_info());
				else
					std::fprintf(fp, "  %c%d to %c%d  %c",
						'@'+mov.get_from_pos_x(), mov.get_from_pos_y(), '@'+mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_additional_info());
			}
		}
		std::fprintf(fp, "\n　　　↓\n\n");
	}

//========================================================================================





//-----------------------------関数や変数を作りたい場合はこの下に書くと良い-------------------------------------

	bool move_te_permission_flag = false;           //true にすると着手による駒の移動が出来るようになる
	bool tm_put_te_all_permission_flag = false;    //true にすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	bool tm_put_te_pert_of_permission_flag = false; //true にすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。　　　　　　
	bool board_usage_flag = true;  // true にすると board / player_board を利用
	bool dump_flag = false;		//trueにするとdumpされる
	bool assist_hand_flag = false;
//--------------------------------------------------------------------------------------------------------------
	// nocca nooca 用変数　可能ならリファクタリングで削除したい
	int nocca_from_koma = -1;
	int nocca_to_koma = -1;

};

enum class Waiting{
	NONE, TANKI, RYANMEN, KANCHAN, PENCHAN, SHANPON
};

// mahjong / suzumejong用
typedef struct meld {
	vector<int> quad_id; //暗槓子のリスト 1つの面子に対して1つのkoma_typeが格納される
	vector<int> set_id; //暗刻子のリスト 1つの面子に対して1つのkoma_typeが格納される
	vector<int> seq_id; //暗順子のリスト 1つの面子に対してその中で最小のkoma_typeが格納される
	vector<int> cquad_id; //明槓子のリスト 内容は同上
	vector<int> cset_id; //明刻子のリスト 内容は同上
	vector<int> cseq_id; //明順子のリスト 内容は同上
	vector<int> pair_id; //七対子用
	int num_yaopai = 0; //么九牌の種類(雀頭もしくは1枚のみカウント)　国士無双用
	int jantou = 0; //雀頭のkoma_type　雀頭が見つかっていない場合は0
	int waiting_tile = 0; // 上がり牌
	Waiting waiting_state = Waiting::NONE; // 上がった時の待ち状態　上がりを形成していないときは NONE
} Meld;


//--------------------中身を変更することがない配列などの変数はstaticを付けてここに定義すると良い------------------------






//----------------------------------------------------------------------------------------------------------------------