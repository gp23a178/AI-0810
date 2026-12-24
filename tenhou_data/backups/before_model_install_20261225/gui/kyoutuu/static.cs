using UnityEngine;
using System.Collections;
using System.Collections.Generic;
using System;


public class go_global : MonoBehaviour {

    public static int g_board_size;
    public static int g_board_sizex;
    public static int g_board_sizey;
    public static int g_board_eheight; // sizey+2  pos を x,y に変換するときに利用
    public static int g_max_player_num; // 実際のプレイヤ以外も含むデータ構造上の最大プレイヤ数    ここがplayerの数が入っている
    public static int g_player_num; // 実際のプレイヤ数
    public static int g_next_player; // 次のプレイヤ message を recv したときに更新
    public static bool g_koma_type_match_flag; // koma_typeと表示オブジェクトが一致(現状 igo/gomoku/connect4/chess/checkers/chinese checkersが不一致)

    public static int g_player; // title で設定した player
    public static int g_first_player; // 先手プレイヤ title で設定
    public static int [] g_players_status; // CPU / 人間 [plyaer_name] 

    // BK 共通
    public static float g_oa_size = 7.2f;
    public static float g_hf_size = 3.6f;
    public static GameObject[] g_ins_a; // 各ゲームシーンで割り当てる prefab 用配列 [koma_type_quantitiy]
    public static Vector3[] g_scale;
    public static bool pointer_m0_enable_flag = true; //各ゲームシーンでの選択ウィンドウ表示時など右クリックを無効にするときに使う
    public static List<int> g_koma_data_extension;

    //Board
    public static GameObject[,,] g_goa; // コマのゲームオブジェクト用配列 [x,y,koma_type_quantitiy]
    public static GameObject[,,] g_goa_tm; // 持ちコマのゲームオブジェクト用配列 [tm_idx,player,koma_type_quantitiy] 現時点は将棋専用
    public static GameObject g_ins_cs;  // 着手候補用として割り当てる prefab用変数
    public static GameObject[,] g_csa;  // 着手候補のゲームオブジェクト配列 [x,y]
    public static bool g_set_goa_flag = false;
    public static bool g_instance_done_flag = false;
    public static Vector3 g_lpos_diff = new Vector3(0f, 0f, 0f); // last move で指定されたコマの Pos 差分 (現時点では 未実装)
    public static Vector3 g_leuler_diff = new Vector3(0f, 0f, 0f); // last move で指定されたコマの回転差分 (現時点では 未実装)
    public static Vector3 g_lscale_ratio = new Vector3(1f, 1f, 1f); // last move で指定されたコマの Scale 比率

    //Koma_data
    public static GameObject[,] g_koma_goa; // コマのゲームオブジェクト用配列 [koma_type_quantitiy,idx]
    public static Vector3[] g_koma_init_pos; // コマの基準位置 [player]
    public static Vector3[] g_koma_init_euler; // コマの基準角度 [player]
    public static Vector3[] g_koma_inc_pos; // コマの位置変化量 [player]
    public static Vector3[] g_koma_inc_euler; // コマの角度変化量 [player]
    public static Vector3[,] g_koma_indv_pos; // 個々のコマの位置変化量 [player][idx]
    public static Vector3[,] g_koma_indv_euler; // 個々のコマの角度変化量 [player][idx]
    public static Vector3[,] g_koma_indv_scale; // 個々のコマのScale比率 [player][idx]
    public static bool g_koma_data_lock_flag = false;
    public static int g_koma_sel_idx = -1;// マウスで選択されたコマの idx(未選択は-1)
    public static int g_koma_sel_kt  = -1;// マウスで選択されたコマの koma_type(未選択は-1)
    public static int g_sel_player = -1; //マウスで選択されたプレイヤが有効な場合 -1 以外になる koma_data.csで設定
    public static int g_sel_pidx = -1; //マウスで選択されたプレイヤが有効な場合 -1 以外になる koma_data.csで設定
    public static Vector3 g_koma_sel_pos_diff = new Vector3(0f, 0f, 0f); // 選択されたコマの位置変化量
    public static Vector3 g_koma_sel_euler_diff = new Vector3(0f, 0f, 0f); // 選択されたコマの角度変化量
    public static Vector3 g_koma_sel_scale_ratio = new Vector3(1f, 1f, 1f); // 選択されたコマのScale比率

    public static int[,] g_board = null;
    public static int[,] g_leagal_board = null;
    public static int[,] g_player_board = null;
    public static List<List<int>> g_koma_data;
    public static List<List<int>> g_koma_data_status; //Mahjong用
    public static int g_hold_tm_idx = -1;

    public static int koma_type_quantity = 2;//駒の種類の数
    public static int koma_quantity_pt = 1;//駒タイプ当たりの数
    public static int KOMA_SAME_TYPE_QUANTITY =32;//駒が最大で存在する数
    public static int[] use_koma_type_min; // 各プレイヤが利用するコマ種類の最小値 0～koma_type_quantity-1 [player] g_set_goa_flag = true となる前に各ゲームスクリプトで設定する
    public static int[] use_koma_type_max; // 各プレイヤが利用するコマ種類の最大値 0～koma_type_quantity-1 [player] g_set_goa_flag = true となる前に各ゲームスクリプトで設定する

    public static int g_mov_x = 0;
    public static int g_mov_y = 0;
    public static int g_koma_type = 0;

    // States.cs 用
    public static bool result_flag = false;
    public static bool pass_flag = false; // GUI で pass を選択
    public static bool rcv_pass_flag = false; // pass を受信
    public static bool g_select_flag = false;
    public static bool g_genmove_flag = false; // genmove_message作成終了
    public static bool g_send_flag = false;
    public static bool g_recv_flag = false;
    public static bool g_cand_flag = false;
    public static bool g_no_audio_flag = false; // 初期盤面・候補手盤面を受信するときに使用
    public static bool g_assist_flag = false;
    public static bool g_recv_assist_flag = false;
    public static bool g_irregular_mv = false;
    public static bool finish_flag = false;
    public static char finish_state = '.';
    public static bool retry_flag = false;
    public static int  retry_level = 0;
    public static bool next_round_flag = false;
    public static int win_status = 0;
    public static char bcanmov_idx = '.';
    public static int g_last_player = Constants._1P;
    public static int g_last_mov_x = 0;
    public static int g_last_mov_y = 0;
    public static char g_ainfo = '.';
    public static int g_max_round;
    public static int g_round;
    public static int g_max_phase;
    public static int g_phase;
    public static int[] g_tscore;
    public static int[] g_score;
    public static int g_1P_cand_num = 0;
    public static int g_2P_cand_num = 0;

    public static bool g_camera_pan_active = false; // nocca_nocca の盤面確認カメラが移動中かどうか(描画間引きの判定に使用)
    public static bool g_light_pan_active = false;  // nocca_nocca の盤面確認ライトが移動中かどうか(描画間引きの判定に使用)

    public static Status g_status = Status.title;
    public static List<Status> status_list;
    public static int g_game_type = Constants.GT_OTHELLO;
    public static int g_search_depth = 1;
    public static int g_ai_type = 3;
    public static int g_debug = 0;

    public static bool original_size = false;

    public static bool audio_win_flag = false;
    public static bool audio_lose_flag = false;
    public static bool audio_shot_flag = false;


    // pointer
    public static int g_from_mov_x = 0;
    public static int g_from_mov_y = 0;
    public static bool hold_tm_flag = false; // 手持ちをもった状態
    public static bool hold_flag = false;    // 盤面上のコマを掴んだ状態
    public static bool always_tm_flag = false; // 常に hold_tm_flag=true となる(オセロやConnect4)

    public static System.Diagnostics.Process proc = null;

    // checers
    public static bool pj_sendcand_flag = false; // player_jump の時は連続ジャンプ用に直後だけ cand コマンドを送る その確認用フラグ

    // common 表示用
    public static int b_extend_num;
    public static int leaf = 0;
    public static int etime = 0;
    public static int total_leaf = 0;
    public static int total_etime = 0;
    public static int mov_num = 0;

    // poker用
    public static bool init_card_flag = false;

    // Assist用データ
    public static int[] assist_param = new int[Constants.B_ASSIST_NUM];

    // ManegerScene
    public static string play_message = null;
    public static string genmove_message = null;
    public static string cand_message = null;
    public static string assist_message = null;
    public static bool g_gen_playmessage_flag = false; //各 cs では play messageを作成して g_select_flag を tureにする
    public static bool g_gen_genmovemessage_flag = false; //各 cs では genmove messageを作成して g_genmove_flag を tureにする
    public static bool g_gen_candmessage_flag = false; //各 cs では cand messageを作成して g_cand_flag を tureにする

    // play message 用
    public char[] mx_i2c = new char[] { 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'T' };
    public char[] my_i2c = { '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'M' };

    // staff mode
    public static bool staff_mode_flag = false;

    // tutorial message
    public static bool tutorial_flag = true;
    public static bool tutorial_reset_flag = true;
    public static bool tutorial_clear_flag = false; //画面上に出ている表示をクリア
    public static List<TutorialMessage> tmsg;

    // title用
    public static bool server_error = false;
}

public enum Status
{
    title,
    init_board,
    select_mov,
    send_play,
    send_genmove,
    send_pass,
    send_cand,
    recv_board,
    send_assist,
    recv_assist,
    wait_retry,
}

public enum EGTPCOM
{
    GC_PLAY,
    GC_GENMOV,
    GC_CAND,
    GC_CLBD,
    GC_SHBD
}

public enum PLAYERS_STATUS
{
    PS_HUMAN,
    PS_CPU,
}

static class Constants
{
    public const int GT_IGO         = 1;
    public const int GT_OTHELLO     = 2;
    public const int GT_SHOGI       = 3;
    public const int GT_NOCCANOCCA  = 4;
    public const int GT_CONNECTFOUR = 5;
    public const int GT_GOMOKU      = 6;
    public const int GT_CHESS       = 7;
    public const int GT_CHECKERS    = 8;
    public const int GT_MAHJONG     = 9;
    public const int GT_DAIFUGO = 10;
    public const int GT_SUZUMEJONG = 11;
    public const int GT_CHINESE_CHECKERS = 12;
    public const int GT_POKER = 14;

    //ゲームごとのコマの種類
    public const int GT_IGO_KTQ     = 2;
    public const int GT_OTHELLO_KTQ = 1;
    public const int GT_SHOGI_KTQ   = 15;
    public const int GT_NOCCANOCCA_KTQ = 14;
    public const int GT_CONNECTFOUR_KTQ = 2;
    public const int GT_GOMOKU_KTQ = GT_IGO_KTQ;
    public const int GT_CHESS_KTQ    = 12;
    public const int GT_CHECKERS_KTQ = 4;
    public const int GT_MAHJONG_KTQ = 34;
    public const int GT_SUZUMEJONG_KTQ = 43;//20;
    public const int GT_PLAYING_CARDS_KTQ = 54;
    public const int GT_CHINESE_CHECKERS_KTQ = 6;

    //ゲームごとの種類あたりのコマの最大数(ST_BORADは使わない)
    public const int GT_IGO_KQ = 180;
    public const int GT_OTHELLO_KQ = 32;
    public const int GT_SHOGI_KQ = 9;
    public const int GT_NOCCANOCCA_KQ = 6;
    public const int GT_CONNECTFOUR_KQ = 18;
    public const int GT_GOMOKU_KQ = GT_IGO_KQ;
    public const int GT_CHESS_KQ = 8;
    public const int GT_CHECKERS_KQ = 12;
    public const int GT_MAHJONG_KQ = 4;
    public const int GT_SUZUMEJONG_KQ = 4;
    public const int GT_PLAYING_CARDS_KQ = 1;
    public const int GT_CHINESE_CHECKERS_KQ = 10;

    //ゲームごとのプレイヤ人数
    public const int GT_IGO_PN     = 2;
    public const int GT_OTHELLO_PN = 2;
    public const int GT_SHOGI_PN   = 2;
    public const int GT_NOCCANOCCA_PN = 2;
    public const int GT_CONNECTFOUR_PN = 2;
    public const int GT_GOMOKU_PN = GT_IGO_PN;
    public const int GT_CHESS_PN    = 2;
    public const int GT_CHECKERS_PN = 2;
    public const int GT_MAHJONG_PN = 15;
    public const int GT_SUZUMEJONG_PN = 15;
    public const int GT_DAIFUGO_PN = 7;
    public const int GT_CHINESE_CHECKERS_PN = 6;
    public const int GT_POKER_PN = 7;

    public const int AITP_AZ  = 1;
    public const int AITP_PMC = 2;
    public const int AITP_UCT = 3;
    public const int AITP_NS  = 4;
    public const int AITP_MTD = 5;
    public const int AITP_IIG = 6;
    public const int AITP_MM = 7;
    public const int AITP_PS = 8;
    public const int AITP_MB = 9;
    public const int AITP_PSS = 10;
    public const int AITP_BR = 11;
    public const int AITP_BRS = 12;

    public const int GL_EASY   = 0;
    public const int GL_NORMAL = 1;
    public const int GL_HARD   = 2;
    public const int GL_VHARD  = 3;

    public const int ST_BOARD = 0;
    public const int ST_KOMA_DATA = 1;

    //    public const int g_max_board_size = 26+2;
    public const int g_max_board_size = 26;
    public const int B_EXTEND_ST = 0;
    public const int B_ILLEGAL_IDX = B_EXTEND_ST + 1; // .:合法手 -:非合法手
    public const int B_END_IDX     = B_EXTEND_ST + 2;// .:未終局　b:終局黒勝ち w:終局白勝ち e:終局引き分け
    public const int B_MAX_ROUND = B_EXTEND_ST + 3; // max_round
    public const int B_ROUND = B_EXTEND_ST + 4; // max_round
    public const int B_MAX_PHASE = B_EXTEND_ST + 5; // max_round
    public const int B_PHASE = B_EXTEND_ST + 6; // max_round
    /*
    public const int B_1P_TSCORE_IDX = B_EXTEND_ST + 6; // 1P合計スコア
    public const int B_2P_TSCORE_IDX = B_EXTEND_ST + 7; // 2P合計スコア
    public const int B_3P_TSCORE_IDX = B_EXTEND_ST + 8; // 3P合計スコア
    public const int B_4P_TSCORE_IDX = B_EXTEND_ST + 9; // 4P合計スコア
    public const int B_5P_TSCORE_IDX = B_EXTEND_ST + 10; // 5P合計スコア
    public const int B_6P_TSCORE_IDX = B_EXTEND_ST + 11; // 6P合計スコア

    public const int B_1P_SCORE_IDX  = B_EXTEND_ST + 12;// 1Pスコア
    public const int B_2P_SCORE_IDX  = B_EXTEND_ST + 13;// 2Pスコア
    public const int B_3P_SCORE_IDX = B_EXTEND_ST + 14;// 2Pスコア
    public const int B_4P_SCORE_IDX = B_EXTEND_ST + 15;// 2Pスコア
    public const int B_5P_SCORE_IDX = B_EXTEND_ST + 16;// 2Pスコア
    public const int B_6P_SCORE_IDX = B_EXTEND_ST + 17;// 2Pスコア
    */
    public const int B_1P_CANMOV_IDX = B_EXTEND_ST + 7;// 1P着手可能数
    public const int B_2P_CANMOV_IDX = B_EXTEND_ST + 8;// 2P着手可能数
    public const int B_PLAYER_NAME = B_EXTEND_ST + 9;//直前の着手 playir_name
    public const int B_KOMA_TYPE = B_EXTEND_ST + 10;//直前の着手 koma_type
    public const int B_FROM_X = B_EXTEND_ST + 11;//直前の移動前のX座標
    public const int B_FROM_Y = B_EXTEND_ST + 12;//直前の移動前のY座標
    public const int B_MOV_X = B_EXTEND_ST + 13;// 直前の着手x座標
    public const int B_MOV_Y = B_EXTEND_ST + 14;// 直前の着手y座標
    public const int B_AINFO = B_EXTEND_ST + 15;// additiona infomation
    public const int B_GTPCOM = B_EXTEND_ST + 16;// 対象の gtp コマンド
    public const int B_PLAYER_NUM = B_EXTEND_ST + 17;//plyer数
    public const int B_NEXT_PLAYER = B_EXTEND_ST + 18;//次のplyer

    public const int B_ASSISTPARAM0 = B_EXTEND_ST + 1;
    public const int B_ASSIST_NUM = 16;

    public const int B_DIGITNUM = 7;  // 以下の2つの数値の表示桁数
    public const int B_ELASPTIME = B_EXTEND_ST + 20;
    public const int B_NUMLEAF = (B_ELASPTIME + B_DIGITNUM+1);

    public const int _1P = 0;
    public const int _2P = 1;
    public const int _3P = 2;
    public const int _4P = 3;
    public const int _5P = 4;
    public const int _6P = 5;

    public const int GP_INIT = -1;

    // 麻雀
    public const int YAMA = 4;
    public const int KAWA_1P = 5;
    public const int KAWA_2P = 6;
    public const int KAWA_3P = 7;
    public const int KAWA_4P = 8;
    public const int WANPAI = 9;
    public const int DORA = 10;
    public const int FURO_1P = 11;
    public const int FURO_2P = 12;
    public const int FURO_3P = 13;
    public const int FURO_4P = 14;
    // トランプ
    public const int DISCARD = 5;
    public const int TRICK = 6;

    // 将棋
    public const int TMB_width = 3;    //持ち駒置き場の幅
    public const int TMB_height = 4;   //持ち駒置き場の高さ
    public const float TMB_x0 = 6.0f;  //持ち駒置き場の始点x
    public const float TMB_y0 = -1.0f; //持ち駒置き場の始点y
    public const float TMB_inc = 0.75f;//持ち駒の間隔

    // playing_cards
    public const int banmen = 11;
    public const int sutehuda = 13;
}

static class ReadOnly
{
    // play message 用
    public static readonly char[] mx_i2c =   { 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'T' };
    public static readonly string[] my_i2c = { "1", "2", "3", "4", "5", "6", "7", "8", "9","10","11","12","13","14","15","16","17","18","19","20","21","22","23","24","25","26", "M" };
    public static readonly string[] player_name = { "1P", "2P", "3P", "4P", "5P", "6P" };
}

public struct TutorialMessage
{
    public string msg; //表示するメッセージ
    public int fontsize;   //表示フォントサイズ
    public Color32 fontcolor;  //表示フォントカラー(RBGA)
    public Color32 backcolor;  //背景カラー(RBGA)
    public int pos_x;
    public int pos_y;
    public int width;
    public int height;
}