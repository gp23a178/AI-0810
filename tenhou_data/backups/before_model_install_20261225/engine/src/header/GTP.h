#pragma once

//#include "GO_MONTE_CARLO.h"
#include "GTP_BEHAVIOR.h"
#include "AI.h"

#include "TUTORIAL.h"

//#include "NET_CLASS.h"

#define ARENA_DEBUG 0  // ARENA デバッグ用

#define FRAME 512

//名前は適当につけたから勝手に変えてOK
#ifdef UCT_ON
#define UCT_ON_STRING "_UCT(ON)"
#else
#define UCT_ON_STRING "_UCT(OFF)"
#endif // 

#ifdef RAVE_ON
#ifdef RAVE_TURN_MIN
#define RAVE_ON_STRING "_RAVE(ON_min)"
#else
#define RAVE_ON_STRING "_RAVE(ON)"
#endif // 
#else
#define RAVE_ON_STRING "_RAVE(OFF)"
#endif // 
#ifdef RAVE_1
#define RAVE_NUM_STRING "_RAVE1"
#else
#ifdef RAVE_2
#define RAVE_NUM_STRING "_RAVE2"
#else
#define RAVE_NUM_STRING "_RAVE_NO"
#endif
#endif


#ifdef CRITICALITY_ON
#define CRITICALITY_ON_STRING "_CRI(ON)"
#else
#define CRITICALITY_ON_STRING "_CRI(OFF)"
#endif // 

#ifdef KILL_NORD
#define KILL_NORD_ON_STRING "_KILL(ON)"
#else
#define KILL_NORD_ON_STRING "_KILL(OFF)"
#endif

#ifdef PAS_ON
#define PAS_ON_STRING "_PAS(ON)"
#else
#define PAS_ON_STRING "_PAS(OFF)"
#endif // PAS_ON

#ifdef RP_ON
#define RP_ON_STRING "_RP(ON)"
#else
#define RP_ON_STRING "_RP(OFF)"
#endif

#ifdef PLAY_OUT_CONTROL
#define PO_CONTROL_STRING "_PO_CONTROL(ON)"
#else
#define PO_CONTROL_STRING "_PO_CONTROL(OFF)"
#endif

#ifdef PLAY_OUT_PACK
#define PO_PACK_STRING "_PO_PACK(ON)"
#else
#define PO_PACK_STRING "_PO_PACK(OFF)"
#endif // PLAY_OUT_PACK

#ifdef PATTERN
#define PATTERN_STRING "_PATTERN(ON)"
#else
#define PATTERN_STRING "_PATTERN(OFF)"
#endif // PLAY_OUT_PACK

#ifdef TOBI_ON
#define TOBI_STRING "_TOBI(ON)"
#else
#define TOBI_STRING "_TOBI(OFF)"
#endif // PLAY_OUT_PACK


#define MY_NAME "SlothGo ver3.0.0"
#define VERSION "(3.0.0)"
#define PROTOCOL_VERSION "2"

typedef enum egtpcom {
	GC_PLAY,
	GC_GENMOV,
	GC_CAND,
	GC_CLBD,
	GC_SHBD
} EGTPCOM;

struct PD_in {
	int* AI_select;
	int* level;
	int* depth;
	int* ordering;
	int* ordering_depth;
	int* po_thread_num;
	bool* uw_enable;
	int max_mov_count;
};

struct PD_out {
	int* leaf_count;
	int* TE_count;
	int* pass_count;
	double* elapsed_time;
};

struct PD_sout {
	int* leaf_all_count;
	int* TE_all_count;
	int* all_pass_count;
	double* all_elapsed_time;
	int* count_win;
	int* count_draw;
};

//class GTP:public GO_MONTE_CARLO,public GTP_BEHAVIOR
class GTP:public AI
{

public:
//	NET_CLASS net;
//	char *X_CODE = { "-ABCDEFGHJKLMNOPQRST-\0" };
	Tutorial tuto; // チュートリアル機能のインスタンス
	bool Set_Gtp();
	bool Reset_Gtp();
	bool Loop_Gtp();
	bool Out_Board();
	void Display_End();
	int String_Board(char* buf, int size, int state, bool cand_flag, bool game_end_audio, TE* mov, int gtpcom, int leaf, double etime);
	void Send_gui(const int& state, const bool& cand_flag, const bool& game_end_audio, TE* mov, const int& gtpcom, const int& leaf, const double& etime);
	void Send_assist_gui();
	FILE* fpi; // arena
	FILE* fpo; // arena
	char arena_dir[16]; // arena
#ifdef	ARENA_DEBUG
	FILE* fpd; // arena_debug
#endif
	int  arena_player_name; // arena

	bool staff_mode_flag = false; // true なら log.csv に staff を示す記号を追加

	//candコマンド用
	vector<int> legal_board;
	void set_legal_board(TE cand_mov);
	void reset_legal_board();
	void Print_legal_board();	//駒番号も一緒に表示されるが、実際にlegal_board[]に入っているのは'@'か'.'だけ

private:
	int mahjong_watch_observer = -1;
	char in_str[FRAME];
	bool Output_Data(const char* data, ...);
	bool Error_Data(const char* data, ...);
	char* Input_Data();
	void Arena_Output_Data(const char* cmd, int target_player); // arena 用の gtpファイル書き込みに利用
	bool Move_Gtp(char *str);
	int X_char_int(char c);
	char X_int_char(int i);
	void Y_int_char(char* buffer, int i);
	int play_koma_type_char_int(string koma_str);
};
