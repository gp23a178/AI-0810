#pragma once
#pragma warning(disable:4190) // c_api.h の warning 回避用


#include<cstdio>
#include<cstdint>
#include <vector>
#include<string>
#include<string.h>
#include<stdlib.h>
#include<stdarg.h>
#include <time.h>
#include <random>
#include <algorithm>
#include<math.h>
#include <wsock.h>
#include <codecvt>
#include"TLibTimeEva.h"

using namespace std;
//=======================================ユーザーが変更する部分=========================================

#define USE_REN //囲碁特有のデータ構造 連 の使用

//-------------------------モード設定------------------------------
#define TF_MODE 0  // alphazero モデルの使用
#define IIG_MODE 0 // iig prediction モデルの使用

#if IIG_MODE
#define IIG_DUMP 0  // デバッグ用データの DUMP
#endif

//------------------------デバッグ用-------------------------------
//#define MO_DEBUG
#define DEBUG_PMC 0
#define DEBUG_PO 0
#define DEBUG_Past_TE 0  //デバッグ用に TE を保存 & PO で push_back



//-----------------------------------------------------------------

#if TF_MODE
#include "tf_neural.h"
#define MODEL_NUM 3
#define ML_THRESHOLD 100
#define MLW_THRESHOLD 1


#define MODEL_OTHELLO_L4_PATH "Z:/001_game/tensorflow/alpha-zero-general-pretrained_models/othello_6x6_normal/model_checkpoint_13"
#define MODEL_OTHELLO_L6_PATH "Z:/001_game/tensorflow/alpha-zero-general-pretrained_models/othello_6x6_normal_L6/model_checkpoint_204"
#define MODEL_OTHELLO_L6B_PATH "Z:/001_game/tensorflow/alpha-zero-general-pretrained_models/othello_6x6_normal_L6B/model_checkpoint_638"
#define MODELW_OTHELLO_L4_PATH "Z:/001_game/tensorflow/alpha-zero-general-pretrained_models/othello_6x6_weak/model_checkpoint_71"
#define MODELW_OTHELLO_L6_PATH "Z:/001_game/tensorflow/alpha-zero-general-pretrained_models/othello_6x6_weak_L6/model_checkpoint_78"

/*
#define MODEL_OTHELLO_L4_PATH "C:/home/fujita/study/game/alpha-zero-general-pretrained_models/othello_6x6_normal/model_checkpoint_13"
#define MODEL_OTHELLO_L6_PATH "C:/home/fujita/study/game/alpha-zero-general-pretrained_models/othello_6x6_normal_L6/model_checkpoint_204"
#define MODEL_OTHELLO_L6B_PATH "C:/home/fujita/study/game/alpha-zero-general-pretrained_models/othello_6x6_normal_L6B/model_checkpoint_638"
#define MODELW_OTHELLO_L4_PATH "C:/home/fujita/study/game/alpha-zero-general-pretrained_models/othello_6x6_weak/model_checkpoint_71"
#define MODELW_OTHELLO_L6_PATH "C:/home/fujita/study/game/alpha-zero-general-pretrained_models/othello_6x6_weak_L6/model_checkpoint_78"
*/
extern TF_neural tf_model[MODEL_NUM];
extern TF_neural* tfp_model;

#else

#if IIG_MODE
#include "tf_neural.h"
#define MODEL_IIG_PATH "D:/cygwin64/home/g-fuj/iig_train/model"
extern TF_neural iig_model;
#endif

#endif // TF_MODE

#define ML_THRESHOLD 100

/*基本的にonするのはどちらか一つだけ。どちらもonにした場合は持ち駒の有無に限らず駒を打てるが、該当の駒が手持ちにあるときは消費される(AIが重くなるので推奨はしない)*/
#define TM_PUT_TE_ALL_PERMISSION	//onにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
//#define TM_PUT_TE_PERT_OF_PERMISSION	//onにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。　　　　　　

#define MOVE_TE_PERMISSION	//onにすると着手による駒の移動が出来るようになる -> move_te_permission_flag へ全面移行//
#define PASS_PERMISSION	//onにすると能動的なパスを許可する(やむを得ない場合以外でも自分からパスを選択できるようになる)
//#define MOVE_TO_TM_TE_PERMISSION	//onにすると盤面の駒を手持ちへ移動する着手を許可する。MOVE_TE_PERMISSIONをonにしないと使えない(あくまで手持ちへ移動するplayコマンドを許可するだけ。駒を手持ちへ移動するだけで一手と判断される場合があるゲームでのみonにするべき。将棋のように駒の移動と手持ちへの移動がセットで一手と判断されるゲームではonにする必要はない)
//----------------------------------------------------------------

#define SD_SETBD 999 // setboard 時の sbdebug
#define SD_OPT   998 // opt      時の sbdebug

//もしモードを追加するときは○○_TOTALの一つ上に追加していく

//---------------------------ゲームモード---------------------------

typedef enum gamemode {
	GM_DUMMY,
	GM_IGO,
	GM_OTHELLO,
	GM_SHOGI,
	GM_NOCCA_NOCCA,
	GM_CONNECT_FOUR,
	GM_GOMOKU,
	GM_CHESS,
	GM_CHECKERS,
	GM_MAHJONG,
	GM_Millionaire,
	GM_SUZUMEJONG,
	GM_CHINESE_CHECKERS,
	GM_QUORIDOR,
	GM_POKER,
	GM_TOTAL
} GameMode;


static vector<string> game_list{
	"Dummy",
	"Igo",
	"Othello",
	"Shogi",
	"Nocca",
	"ConnectF",
	"Gomoku",
	"Chess",
	"Checkers",
	"Mahjong",
	"Millionaire",
	"Suzumejong",
	"Chinese Checkers",
	"Quoridor",
	"Poker",
	"Total"
};

//---------------------------AIモード---------------------------

typedef enum aimode {
	AI_DUMMY,
	AI_AlphaZero,
	AI_PrimalMonteCarlo,
	AI_UCT,
	AI_NegaScout,
	AI_MTD, //未実装
	AI_IIG, //不完全情報ゲーム用 
	AI_MinMax,
	AI_ParanoidSearch,
	AI_MaxBeta,
	AI_ParanoidScoutSearch,
	AI_BestReply,
	AI_BestReplyScout,
	AI_TOTAL
} AiMode;

static vector<string> ai_list{
	"Dummy",
	"AZ ",
	"PMC",
	"UCT",
	"NS ",
	"MTD",
	"IIG",
	"MM ",
	"PS ",
	"MB ",
	"PSS",
	"BR ",
	"BRS",
	"Total"
};

//----------------------------駒について------------------------------
#define EMPTY -1	//空
#define BOUND -2	//盤外

/*
#define xy_to_pos(x,y)  ((y) * (g_width + 2) + (x))
#define pos_to_x(pos) ((pos) % (g_width + 2))
#define pos_to_y(pos) ((pos) / (g_width + 2))
*/

#define xy_to_pos(x, y)  (((y) << g_ewidth_bit) | (x))
#define pos_to_x(pos) ((pos)&g_ewidth_mask)
#define pos_to_y(pos) ((pos) >> g_ewidth_bit)

#define ADJ_DIR_ST 0
#define ADJ_DIR_ED 3
#define ADJ_DIAGONAL_ST 4
#define ADJ_DIAGONAL_ED 7

//====================ユーザーが扱うマクロ=========================

//※SEARCH_DEPTHとAI_REVEL以外の数値は変更しないこと

//プレイヤーの区別 ※要再整理(必要なプレーヤの間に不要なプレーヤ名が間に入らないように)
typedef enum playername {
	_1P,
	_2P,
	_3P,
	_4P,
	_5P,
	_6P,
	YAMA = 4,    //mahjong & playing card用
	DISCARD, // playing card用
	TRICK,    // playing card用
	PN_TOTAL_PLAYING_CARD,
	KAWA_1P = 5,  //mahjong用
	KAWA_2P,  //mahjong用
	KAWA_3P,  //mahjong用
	KAWA_4P,  //mahjong用
	WANPAI,   //mahjong用
	DORA,     //mahjong用
	FURO_1P,  //mahjong用
	FURO_2P,  //mahjong用
	FURO_3P,  //mahjong用
	FURO_4P,  //mahjong用
	PN_TOTAL
} PlayerName;

#define NO_PLAYER -1 //引数で player_name を渡すときに無効な値であるケースで利用

static vector<string> players_name{ 
	"1P","2P","3P","4P","5P","6P",
	"06","07","08","09","10","11","12","13","14","15","16"
};	//ログ用


typedef enum access_privileges {
	_ANA, // All not allowed
	_TSV, // Only the person themselves 
	_AA,  // All allowed
	_AP_TOTAL
} Access_Privilages;


#define NUMBER_OF_PLAYERS 2	//プレイ人数(shogi/chessで使用しているが将来的には削減するので今後の使用禁止)

//持ち駒を表す座標
#define KOMA_TEMOCHI -300
#define is_tm(pos) ( ((pos) == KOMA_TEMOCHI)? true : false) 

//AI
#define WIN_VALUE 100000
#define DEF_SEARCH_DEPTH 5		//探索数(何手先まで読んで手を打つか)。実行中にclear_boardコマンドでも変更が可能 az探索時はMCTS回数(2以上にすること)
#define DEF_AI_LEVEL 2			  //AIのレベル(0が「最弱」、1が「強い」、2が「最強」)。実行中にclear_boardコマンドでも変更が可能
#define DEF_AI_SELECT AI_NegaScout
#define DEF_MOVE_ORDRING 0    // 0: ランダム, 1: 着手後のコマの数 でソート
#define DEF_MOVE_ORDRING_DEPTH 2  //現在の盤面(ルート)を0 とした場合の MO を適用する階層数


//=================================================================




//AI
#define OPPONENT_PLAYER(player_name)	((player_name==_1P)?_2P:_1P)

//GTPエラーコード
#define GTP_PUT_TE_ERROR 1
#define GTP_MOVE_TE_ERROR 2
#define GTP_MOVE_TO_TM_TE_ERROR 3


//通信
#define DATA_TRAFFIC 3000		//一度に送るデータ量
#define DATA_MAXGTP  256		//受け取るGTPコマンドの最大長
#define DIRNAME_MAX  256		//tutorial dir名の最大長

#define B_EXTEND_ST 0   // B_EXTEND_ST にはパラメータ数を入れる

#define B_ILLEGAL_IDX (B_EXTEND_ST+1) // 0:次の着手がcpu 1:次の着手がplayer -:非合法手  合法主判定にてspecial_not_legalに文字が入った場合はそれが入る
                                                        // 明らかに本来の利用から離れているので要リファクタリング
#define B_END_IDX (B_EXTEND_ST+2) // .:未終局　b:終局黒勝ち w:終局白勝ち e:終局引き分け
#define B_MAX_ROUND (B_EXTEND_ST+3) // max_round
#define B_ROUND (B_EXTEND_ST+4) // round
#define B_MAX_PHASE (B_EXTEND_ST+5) // max_phase
#define B_PHASE (B_EXTEND_ST+6) // phase
#define B_1P_CANMOV_IDX (B_EXTEND_ST+7) // 着手可能数(1P)
#define B_2P_CANMOV_IDX (B_EXTEND_ST+8) // 着手可能数(2P)
#define B_PLAYER_NAME (B_EXTEND_ST+9)	//直前の着手 player_name (1Pなら'1'、2Pなら'2'が入る)
#define B_KOMA_TYPE (B_EXTEND_ST+10)	//直前の着手 koma_type(駒番号1なら'A'、2なら'B'のような法則で入る) ※アスキーコード変換
#define B_FROM_X (B_EXTEND_ST+11)		//直前の着手 移動前の X 座標(1〜26 = 'A'〜'Z'に対応した値が入る) ※手持ちの場合は'*'が入る
#define B_FROM_Y (B_EXTEND_ST+12)		//直前の着手 移動前の Y 座標(1〜26 = 'A'〜'Z'に対応した値が入る) ※手持ちの場合は'*'が入る
#define B_TO_X (B_EXTEND_ST+13) // 直前の着手  移動後の X 座標(1〜26 = 'A'〜'Z'に対応した値が入る)
#define B_TO_Y (B_EXTEND_ST+14) // 直前の着手  移動後の Y 座標(1〜26 = 'A'〜'Z'に対応した値が入る)
#define B_AINFO (B_EXTEND_ST+15) // additional info
#define B_GTPCOM (B_EXTEND_ST+16)
#define B_PLAYER_NUM (B_EXTEND_ST+17)
#define B_NEXT_PLAYER (B_EXTEND_ST+18)

#define B_DIGITNUM 7  // 以下の2つの数値の表示桁数
#define B_ELASPTIME (B_EXTEND_ST+20)
#define B_NUMLEAF (B_ELASPTIME+B_DIGITNUM+1)

#define B_EXTEND_NUM (B_NUMLEAF+B_DIGITNUM+1) //拡張パラメータ数(+区切り文字)

// total score / tscore 可変のため定数なし

/// assist 用
#define B_ASSIST_NUM 16  //16バイト分
#define B_ASSISTPARAM0 (B_EXTEND_ST+1)

//データ構造で使う
#define NEWEST_IDX (this->koma_data.size()-1)
#define NEWEST_IDX_EX (this->koma_data_extension.size()-1)

// String_Board用(illegal parameter)
#define SB_ILLEGAL -1
#define SB_NCPU     0
#define SB_NPLAYER  1
// init board 用(次がPlayerかCPUかはGUIの設定次第)
#define SB_NBOTH     9


