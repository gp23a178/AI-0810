#pragma once
#define NOMINMAX

#ifndef __GNUC__
#include <winsock2.h>
#include <windows.h>
#endif

#include <iostream>
#define TimeEvaUse 0   //時間解析
#define DETAIL_MODE 1  //関数毎の集計
using namespace std;
enum TM_Name {
	/*
	ALL,
	Type,
	Idx,
	X,
	Y,
	roup,
	Cond_set_TE,
	Koma_nari_hantei,
	legal,
	NS_ALL,
	*/
	ALL,
	//UCT関係
	UCT_ALL,
	UCT_TreeNode,//木ノード初期化
	UCT_phase,//全てのフェーズ
	UCT_Selection,//UCT選択フェーズ
	UCT_Expansion,//UCT展開フェーズ
	UCT_Expand_kouholist,//展開フェーズ内訳:候補手リスト生成
	UCT_Expand_pass,//展開フェーズ内訳:pass判定
	UCT_Expand_board_copy,//展開フェーズ内訳:ボードの情報をコピー
	UCT_Expand_put_TE,//展開フェーズ内訳:仮想盤面に着手
	UCT_Expand_TreeNode,//展開フェーズ内訳:子節点生成
	UCT_Simulation,//UCTシミュレーションフェーズ
	UCT_PlayOut_ALL,//プレイアウト全体
	UCT_PlayOut_generate_kasou,//プレイアウト内訳:仮想盤面生成
	UCT_PlayOut_game_end,//プレイアウト内訳:ゲーム終了時の評価
	UCT_PlayOut_gouhou,//プレイアウト内訳:合法手判定
	UCT_PlayOut_pass,//プレイアウト内訳:パス判定
	UCT_PlayOut_randamte,//プレイアウト内訳:着手
	UCT_PlayOut_put_TE,//プレイアウト内訳:仮想盤面着手
	UCT_Backpropagation,//UCTバックプロパゲーションフェーズ
	UCT_Game_end,//UCTゲームの終局判定
	//NS関係
	NS_tm_ALL,
	NS_board_hyouka,
	NS_kouho_list,
	NS_shuffle,
	NS_Game_end,
	NS_put_TE,
	NS_kasou_copy,
	//その他
	before_process,//着手前処理
	put_check_legal_exist,//合法手
	gomoku_put_check_legal_exist,
	othello_put_check_legal_exist,
	checkers_put_check_legal_exist,
	TM_Name_NUM
};
class TimeEva {
private:
	double mSum_time[TM_Name_NUM] = { 0 };
	bool mExcuteState[TM_Name_NUM] = { 0 };
#ifdef __GNUC__
	long long int mFreq;
	long long int mStart[TM_Name_NUM], mEnd[TM_Name_NUM];
#else
	LARGE_INTEGER mFreq;
	LARGE_INTEGER mStart[TM_Name_NUM], mEnd[TM_Name_NUM];
#endif
	static const std::string TM_NAME_STR[TM_Name_NUM];
#if DETAIL_MODE
	int mExcuteNum[TM_Name_NUM] = { 0 };
	int mBreakDown_ExcuteNum[TM_Name_NUM][TM_Name_NUM] = { 0 };  // [Main][BD]
	double mBreakDown_time[TM_Name_NUM][TM_Name_NUM] = { 0 };  // [Main][BD]
	bool mBreakDown_Status[TM_Name_NUM][TM_Name_NUM] = { 0 };  // [Main][BD]
#endif
public:
	TimeEva();
	~TimeEva();
	void SetFrequency();
	void gstart(int idx);
	void start(int idx);
	void end(int idx);
	void DumpAll();
	double getTime(int idx);
#if DETAIL_MODE
	bool IS_VALID(double time);
	bool IS_VALID(int num);
#endif
};
extern FILE* gfpTIME;
extern TimeEva Timeevaf;