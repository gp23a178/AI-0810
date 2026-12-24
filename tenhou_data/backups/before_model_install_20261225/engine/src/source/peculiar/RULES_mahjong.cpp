#include"RULES_and_MAKE_MOVE.h"
#include <sstream>

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

#define DEBUG_MAHJONG 0  //デバッグ用に各タイミングの Calling_State の表示 
#define DEBUG_FULLHANDED 0 //上がり判定処理のデバッグ用

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	IMAN = 1, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN,
	IPIN, RYANPIN, SANPIN, SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN,
	ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
	TON, NANN, SHA, PE, HAKU, HATSU, CHUN, // NAN は not a number と被るので NANN
	TOTAL
} KTS;

vector<int> koma_board_object_number_mahjong = { IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, 
												IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, 
			ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN };	//処理における駒の名前
string koma_display_object_mahjong[] = { "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", 
		"1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "東", "南", "西", "北", "白", "發", "中" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_mahjong[] = { "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", 
		"1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "tn", "nn", "sy", "pe", "hk", "ht", "ty" };	//コマンドを使う際の駒の名称 ※半角全角2文字(boardを使用しないゲームの場合)
int player_access_privileges_mahjong[] = { _TSV, _TSV, _TSV, _TSV, _AA, _AA, _AA, _AA, _ANA, _ANA, _AA, _AP_TOTAL };

void RULES_and_MAKE_MOVE::init_koma_array_mahjong() {

	koma_board_object_number = koma_board_object_number_mahjong;
	koma_display_object = koma_display_object_mahjong;
	koma_command_name = koma_command_name_mahjong;
	player_access_privileges = player_access_privileges_mahjong;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = false; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数(暫定)
}

//---------------------------------ここまで ---------------------------------------------//
    // 数値は以前の通し番号(=テストパターン番号) () の数値はYAKU_RECORD によって振り直しをした際の順番
	//yaku_record[0:リーチ, 1:一発, 2:門前清自摸和, 3:断么九, 4:平和, 5:一盃口, 6(11):役牌, 7(6):嶺上開花, 8(7):搶槓, 9(8):海底摸月, 10(9):河底撈魚, 11(17):三色同順, 
	// 12(18):一気通貫, 13(19):混全帯么九, 14(20):七対子, 15(21):対々和, 16(22):三暗刻, 17(23):混老頭, 18(24):三色同刻, 19(25):三槓子, 20(26):小三元, 21(27):ダブル立直, 22(28):混一色, 
	// 23(29):純全帯么九, 24(30):二盃口, 25(31):清一色, 26(32):国士無双, 27(33):四暗刻, 28(34):大三元, 29(35):字一色, 30(36):小四喜, 31(37):大四喜, 32(38):緑一色, 33(39):清老頭, 34(40):四槓子, 
	// 35:九蓮宝燈(41), 36(42):天和, 37(43):地和, 38(44):流し満貫, 39(45):国士無双十三面待ち, 40(10):東, 41(12):白, 42(13):發, 43(14):中, 44(15):ドラ, 45(16):裏ドラ, 46:四暗刻単騎, 47:純正九蓮宝燈]

enum class Yaku_M {
	RIICHI,IPPATSU,MENZEN_TSUMO,TANYAO,PINFU,IIPEIKOU,RINSHAN_KAIHOU,CHANKAN,HAITEI_RAOYUE,HOUTEI_RAOYUI, 
	TON, YAKUHAI, HAKU,HATSU,CHUN,DORA,URA_DORA,
	SANSHOKU_DOUJUN,IKKI_TSUUKAN,HONCHANTAIYAO,CHIITOITSU,TOITOIHOU,SANANKOU,HONROUTOU,SANSHOKU_DOUKOU,SANKANTSU,SHOUSANGEN,DOUBLE_RIICHI,
	HONISO,JUNCHANTAIYAO,RYANPEIKOU,CHINISO,
	KOKUSHI_MUSOU,SUUANKOU,DAISANGEN,TSUIISO,SHOUSUUSHII,DAISUUSHII,RYUUIISO,CHINROUTOU,SUUKANTSU,CHUUREN_POUTOU,
	TENHOU,CHIIHOU,NAGASHI_MANGAN,KOKUSHI_MUSOU13,SUUANKOU_TANKI,JUNSEI_CHUUREN_POUTOU,TOTAL
};

enum class CallingState {
	NONE, TUMO, RIICHI, RON, KAN, PON, CHI, KAKAN, ANKAN, TOTAL
};

enum class ArrangeState {
	NONE, LANDSCAPE, FACE_DOWN, TOTAL
};

//EXT_YAKU_RECORD1: [0]リーチ, [1]一発, [2]門前清自摸和, [3]断么九, [4]:平和, [5]一盃口, [6]嶺上開花, [7]搶槓, [8]海底摸月, [9]河底撈魚, 
//EXT_YAKU_RECORD2: [0]東(場風), [1]役牌(自風), [2]白, [3]發, [4]中, [7:5]ドラ, [13:8]裏ドラ
//EXT_YAKU_RECORD3: [0]三色同順, [1]一気通貫, [2]混全帯么九, [3]七対子, [4]対々和, [5]三暗刻, [6]混老頭, [7]三色同刻, [8]三槓子, [9]小三元, [10]ダブル立直,
//EXT_YAKU_RECORD4: [0]混一色, [1]純全帯么九, [2]二盃口, [3]清一色,
//EXT_YAKU_RECORD5: [0]国士無双, [1]四暗刻, [2]大三元, [3]字一色, [4]小四喜, [5]大四喜, [6]緑一色, [7]清老頭, [8]四槓子, [9]九蓮宝燈,
//					[10,天和, [11],地和, [12]38:流し満貫, [13],国士無双十三面待ち, [14]四暗刻単騎, [15]純正九蓮宝燈

#define YP_OFFSET 0
#define YP_BITPOS 1
#define YP_NUMBIT 2
#define YP_NUMHAN 3
#define YP_C_DOWN 4 //鳴くとダウンする役

int ym_param[(int)Yaku_M::TOTAL][5] = {
	{0,0,1,1,1},{0,1,1,1,1},{0,2,1,1,1},{0,3,1,1,0},{0,4,1,1,1},{0,5,1,1,1},{0,6,1,1,0},{0,7,1,1,0},{0,8,1,1,0},{0,9,1,1,0},
	{1,0,1,1,0},{1,1,1,1,0},{1,2,1,1,0},{1,3,1,1,0},{1,4,1,1,0},{1,5,3,1,0},{1,8,4,1,1},
	{2,0,1,2,1},{2,1,1,2,1},{2,2,1,2,1},{2,3,1,2,2},{2,4,1,2,0},{2,5,1,2,0},{2,6,1,2,0},{2,7,1,2,0},{2,8,1,2,0},{2,9,1,2,0},{2,10,1,2,2},
	{3,0,1,3,1},{3,1,1,3,1},{3,2,1,3,3},{3,3,1,6,1},
	{4,0,1,13,0},{4,1,1,13,0},{4,2,1,13,0},{4,3,1,13,0},{4,4,1,13,0},{4,5,1,13,0},{4,6,1,13,0},{4,7,1,13,0},{4,8,1,13,0},{4,9,1,13,0},{4,10,1,13,0},{4,11,1,13,0},{4,12,1,13,0},{4,13,1,13,0},{4,14,1,13,0},{4,15,1,13,0}
};

enum ext_mahjong {
	EXT_HORA_PLAYER, //和了プレイヤ 1 なら 1P
	EXT_HORA_METHOD, //和了タイプ ツモなら1 ロンなら2
	EXT_SCORE, // 上がりそうなプレイヤの得点 和了形になっている場合非ゼロ
	EXT_CAN_TUMO_PLAYER, //ツモ和了の権利があるプレイヤ 1 なら 1P
	EXT_CAN_RON_PLAYER_BIT, //ロンできるプレイヤー 1の位:1P 2の位:2P 4の位:3P 8の位:4P
	EXT_RONED_PLAYER, //ロンされそうなプレイヤー 1 なら 1P
	EXT_RONED_TILE, //ロン対象牌(koma_type)
	EXT_INSUFFICIENT_SCORE_RON, //ロンするには点が足りない [n:形は揃っているがn点であるためロンするには点が足りない]
	EXT_YAKU_RECORD1, // 役まとめ1
	EXT_YAKU_RECORD2, // 役まとめ2  ------------- ここから上は安定動作するまで suzume雀との互換のため変更しない！--------------------
	EXT_YAKU_RECORD3, // 役まとめ3
	EXT_YAKU_RECORD4, // 役まとめ4
	EXT_YAKU_RECORD5, // 役まとめ5
	EXT_CAN_RIICHI_PLAYER, //立直できるプレイヤ
	EXT_RIICHIED_PLAYER_BIT, //立直中のプレイヤ　1の位:1P 2の位:2P 4の位:3P 8の位:4P 一発・ダブルのフラグも兼用
	EXT_CAN_KAKAN_PLAYER, //加槓できるプレイヤー 1 なら 1P
	EXT_KAKANED_PLAYER, //加槓されたプレイヤ CAN_KAKANと重複するがKANなどの処理と整合性を取るため必要
	//EXT_KAKANED_TILE, //加槓対象牌(koma_type) RON対象なので RONED_TILE と兼用
	EXT_CAN_ANKAN_PLAYER, //暗槓できるプレイヤー 1 なら 1P
	EXT_ANKANED_PLAYER, //暗槓されたプレイヤー ANKANEDと重複するがKANなどの処理と整合性を取るため必要
	EXT_ANKANED_TILE, //暗槓対象牌(koma_type) RON対象ではないので独立したパラメータ
	EXT_CAN_KAN_PLAYER, //槓できるプレイヤー 1 なら 1P
	EXT_KANED_PLAYER, //カンされそうなプレイヤー 1 なら 1P
	EXT_CAN_PON_PLAYER, //ポンできるプレイヤー 1 なら 1P
	EXT_PONED_PLAYER, //ポンされそうなプレイヤー 1 なら 1P
	EXT_CAN_CHI_PLAYER, //チーできるプレイヤー 1 なら 1P
	EXT_CHIED_PLAYER, //チーされそうなプレイヤー 1 なら 1P
	EXT_TOTAL //EXT総数
};

// koma_data_ext の PLAYER フラグに関するあれこれ
bool is_player_bit(int ext_data, int player) { return (ext_data & (1 << player)) != 0; };
int  set_player_bit(int ext_data, int player) { return ext_data | (1 << player); }; //直接変更できないので更新値を返す
int  clear_player_bit(int ext_data, int player) { return ext_data & ~(1 << player); };//直接変更できないので更新値を返す

bool is_player_sp_bit(int ext_data, int player) { return (ext_data & (16 << player)) != 0; }; //立直一発用
int  set_player_sp_bit(int ext_data, int player) { return ext_data | (16 << player); };//直接変更できないので更新値を返す
int  clear_player_sp_bit(int ext_data, int player) { return ext_data & ~(16 << player); }; //直接変更できないので更新値を返す

bool is_player_db_bit(int ext_data, int player) { return (ext_data & (256 << player)) != 0; }; //ダブル立直用
int  set_player_db_bit(int ext_data, int player) { return ext_data | (256 << player); };//直接変更できないので更新値を返す
int  clear_player_db_bit(int ext_data, int player) { return ext_data & ~(256 << player); }; //直接変更できないので更新値を返す

void clear_ippatsu(RULES_and_MAKE_MOVE& rmm) 
{
	for(int pn=_1P; pn<rmm.get_player_num(); ++pn){
		if (is_player_sp_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), pn)) {
			rmm.change_koma_data_ext(EXT_RIICHIED_PLAYER_BIT, clear_player_sp_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), pn)); //立直一発フラグの解除
		}
	}
}


void set_pn_to_data_ext(RULES_and_MAKE_MOVE& rmm, int idx, int player) {
	rmm.change_koma_data_ext(idx, rmm.pn_to_disppn(player));
}

int get_pn_from_data_ext(RULES_and_MAKE_MOVE& rmm, int idx) {
	return rmm.disppn_to_pn(rmm.get_koma_data_ext(idx));
}

bool exist_player(RULES_and_MAKE_MOVE& rmm, int idx) {
	return (rmm.get_koma_data_ext(idx) != 0) ? true : false;
}

//鳴きに関する状態のセット・フラグ取得・解除 後日リファクタリングで実施

// ドラ用
int next_koma_type(int koma_type) {
	int dora;
	switch (koma_type) {
	case KYUMAN:
		dora = IMAN;
		break;
	case KYUPIN:
		dora = IPIN;
		break;
	case KYUSO:
		dora = ISO;
		break;
	case PE:
		dora = TON;
		break;
	case CHUN:
		dora = HAKU;
		break;
	default:
		dora = koma_type + 1;
	}

	return dora;
}

//副露は [5:0] がkoma_type [9:6] がCallingState  [11:10] がArrangeState
int set_furo(int koma_type, CallingState cs, ArrangeState as) {
	return (koma_type & 0x3f) | (((int)cs & 0xf) << 6) | (((int)as & 0x3) << 10);
}

int get_furo_koma_type(int koma_type_ext) {
	return koma_type_ext & 0x3f;
}

int get_furo_calling_state(int koma_type_ext) {
	return (koma_type_ext >> 6) & 0xf;
}

int get_furo_arrange_state(int koma_type_ext) {
	return (koma_type_ext >> 10) & 0x3;
}

bool enable_kan(RULES_and_MAKE_MOVE& rmm) {
	return rmm.get_koma_data_size(WANPAI) >= 7; //7枚未満はカン4回済
}

//数牌処理
int get_supai_type(int koma_type) {
	return (koma_type - 1) / 9;
}

int get_supai_num(int koma_type) {
	return ((koma_type - 1) % 9)+1;
}

#define ISOR 35
#define RED_TO_REGULAR(koma_type) ( (koma_type)-(ISOR-ISO) )
#define REGULAR_TO_RED(koma_type) ( (koma_type)+(ISOR-ISO) )
#define is_red(koma_type) ((koma_type)>=ISOR)

int tiles_max = 136;
int initial_hand_tiles = 13;

#define TILES_MAX_MJ 136 //麻雀においての牌の最大枚数
#define INITIAL_HAND_TILES_MJ 13 //麻雀の初期配牌枚数
#define WANPAI_TILES 14 //王牌の枚数
#define DORA_INIT_TILES 1 //初期のドラ枚数
#define LEN_KAN 4 //槓は同種を四枚
#define LEN_KOTSU 3 //刻子は同種を三枚
#define LEN_JANTOU 2 //雀頭は同種を二枚


#define ASSIST_NEAR_COMPLETE_YAKU1 0
#define ASSIST_NEAR_COMPLETE_YAKU2 1
#define ASSIST_NEAR_COMPLETE_YAKU3 2
#define ASSIST_NEAR_COMPLETE_YAKU4 3
#define ASSIST_NEAR_COMPLETE_YAKU5 4
#define ASSIST_NEAR_COMPLETE_YAKU6 5
#define ASSIST_NEAR_COMPLETE_YAKU7 6
#define ASSIST_NEAR_COMPLETE_YAKU8 7

#define ASSIST_COMPLETE_YAKU1 8
#define ASSIST_COMPLETE_YAKU2 9
#define ASSIST_COMPLETE_YAKU3 10
#define ASSIST_COMPLETE_YAKU4 11
#define ASSIST_COMPLETE_YAKU5 12
#define ASSIST_COMPLETE_YAKU6 13
#define ASSIST_COMPLETE_YAKU7 14
#define ASSIST_COMPLETE_YAKU8 15

extern int suzumejong_score_calculation(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld);
extern int hora_min_score;

bool full_handed(RULES_and_MAKE_MOVE& rmm, int player, int waiting_tile, int& score, bool tumo_flag);
int get_furo_size(RULES_and_MAKE_MOVE& rmm, int player);


//プレイヤーを受け取り、その河を返す関数
int kawa_player_name(int mov_player) {
	if (mov_player == _1P) return KAWA_1P;
	else if (mov_player == _2P) return KAWA_2P;
	else if (mov_player == _3P) return KAWA_3P;
	else if (mov_player == _4P) return KAWA_4P;
	return -1;
}

//プレイヤーを受け取り、その副露を返す関数
int furo_player_name(int mov_player) {
	if (mov_player == _1P) return FURO_1P;
	else if (mov_player == _2P) return FURO_2P;
	else if (mov_player == _3P) return FURO_3P;
	else if (mov_player == _4P) return FURO_4P;
	return -1;
}


void check_haipai_mj(RULES_and_MAKE_MOVE& rmm) {
	int km_num[TOTAL];
	bool normal_flag = true;
	for (int i = 0; i < TOTAL; i++)
		km_num[i] = 0;
	for (int pn = 0; pn < rmm.get_max_player_num(); pn++) {
		for (int koma_size = 0; koma_size < rmm.get_koma_data_size(pn); koma_size++) {
			km_num[rmm.get_koma_data(pn, koma_size)]++;
		}
	}
	for (int i = 1; i < TOTAL; i++) { // 0 は使わない
		if (km_num[i] != 4) {
			int idx;
			for (idx = 0; idx < TOTAL; idx++) {
				if (koma_board_object_number_mahjong[idx] == i)
					break;
			}

			std::cerr << koma_display_object_mahjong[idx] << km_num[i] << "\n";
			normal_flag = false;
		}
	}
	if(!normal_flag)
		exit(1);
}


void set_mahjong_yaku2ext(RULES_and_MAKE_MOVE& rmm, Yaku_M yaku, int value = 1)
{
	int data = rmm.get_koma_data_ext(EXT_YAKU_RECORD1 + ym_param[(int)yaku][0]);
	data |= value << ym_param[(int)yaku][1];
	rmm.change_koma_data_ext(EXT_YAKU_RECORD1 + ym_param[(int)yaku][0], data);
}

bool is_menzen(RULES_and_MAKE_MOVE& rmm, int player) {
	int num = rmm.get_koma_data_size(player);
	for (int idx = 0; idx < rmm.get_koma_data_size(furo_player_name(player)); ++idx) {
		if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::ANKAN)
			num += LEN_KOTSU;
	}

	return num >= initial_hand_tiles; // 暗槓は未考慮 聴牌でも使うので13枚でもOKにしている
}

bool is_tenpai(RULES_and_MAKE_MOVE& rmm, int player) { // 14枚の場合は未実装
	if (rmm.get_koma_data_size(player) % 3 == 2) {
		fprintf(stderr, "Error: tenpai checking after draw is not yet implemented.\n");
	}

	int score;
	for (int km : rmm.koma_board_object_number) { //ゴリ押し。もうちょっと高速な判定ができるはず
		rmm.add_koma_data(km, player);
		if (full_handed(rmm, player, km, score, true)) { //ツモで上がれる場合を聴牌とみなす
			rmm.del_koma_data(km, player); // add した直後なので del できるはず
			return true;
		}
		rmm.del_koma_data(km, player); // add した直後なので del できるはず
	}
	return false;
}

bool is_supai(int koma_type) {
		return (koma_type <= KYUSO); //すずめ雀のR牌は考慮していない
}

bool have_up2(RULES_and_MAKE_MOVE& rmm, int player, int koma_type) {
	if (rmm.count_koma_type(koma_type + 1, player) >= 1 && rmm.count_koma_type(koma_type + 2, player) >= 1)
		return true;
	else
		return false;
}

bool have_up_down(RULES_and_MAKE_MOVE& rmm, int player, int koma_type) {
	if (rmm.count_koma_type(koma_type - 1, player) >= 1 && rmm.count_koma_type(koma_type + 1, player) >= 1)
		return true;
	else
		return false;
}

bool have_down2(RULES_and_MAKE_MOVE& rmm, int player, int koma_type) {
	if (rmm.count_koma_type(koma_type - 1, player) >= 1 && rmm.count_koma_type(koma_type - 2, player) >= 1)
		return true;
	else
		return false;
}

bool check_tatsu(RULES_and_MAKE_MOVE& rmm, int player, int koma_type) {

	switch (get_supai_num(koma_type)) {
	case 1:
		if (have_up2(rmm, player, koma_type)) return true;
		break;
	case 2:
		if (have_up2(rmm, player, koma_type) || have_up_down(rmm, player, koma_type)) return true;
		break;
	case 9:
		if (have_down2(rmm, player, koma_type)) return true;
		break;
	case 8:
		if (have_down2(rmm, player, koma_type) || have_up_down(rmm, player, koma_type)) return true;
		break;
	default:
		if (have_down2(rmm, player, koma_type) || have_up_down(rmm, player, koma_type) || have_up2(rmm, player, koma_type)) return true;
	}
	return false;
}

int shimocha(RULES_and_MAKE_MOVE& rmm, int player) {
	return (player + 1) % rmm.get_player_num();
}

int kamicha(RULES_and_MAKE_MOVE& rmm, int player) {
	return (player + rmm.get_player_num() - 1) % rmm.get_player_num();
}


vector<int> set_yaopai = { IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN };//要ソート済み
vector<int> seq_yaopai = { IMAN, TIMAN, IPIN, TIPIN, ISO, TISO };//要ソート済み
vector<int> set_tanyaopai = { RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,
							RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN,	
							RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO };//要ソート済み
vector<int> set_junyaopai = { IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO };//要ソート済み
vector<int> set_jipai = { TON, NANN, SHA, PE, HAKU, HATSU, CHUN };//要ソート済み

void set_yaku(RULES_and_MAKE_MOVE& rmm, int player, int& score, Yaku_M ym) {
	score += ym_param[(int)ym][YP_NUMHAN];
	if (!is_menzen(rmm, player))
		score -= ym_param[(int)ym][YP_C_DOWN];
	set_mahjong_yaku2ext(rmm, ym);
}


//点数計算する関数 full_handed で実行
#define YAKUMAN_SCORE 13
int mahjong_score_calculation(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld, bool tumo_flag) {

//EXT_YAKU_RECORD1: [0]リーチ, [1]一発, [2]門前清自摸和, [3]断么九, [4]:平和, [5]一盃口, [6]嶺上開花, [7]搶槓, [8]海底摸月, [9]河底撈魚, 
//EXT_YAKU_RECORD2: [0]東(場風), [1]役牌(自風), [2]白, [3]發, [4]中, [7:5]ドラ, [13:8]裏ドラ
//EXT_YAKU_RECORD3: [0]三色同順, [1]一気通貫, [2]混全帯么九, [3]七対子, [4]対々和, [5]三暗刻, [6]混老頭, [7]三色同刻, [8]三槓子, [9]小三元, [10]ダブル立直,
//EXT_YAKU_RECORD4: [0]混一色, [1]純全帯么九, [2]二盃口, [3]清一色,
//EXT_YAKU_RECORD5: [0]国士無双, [1]四暗刻, [2]大三元, [3]字一色, [4]小四喜, [5]大四喜, [6]緑一色, [7]清老頭, [8]四槓子, [9]九蓮宝燈,
//					[10,天和, [11],地和, [12]38:流し満貫, [13],国士無双十三面待ち, [14]四暗刻単騎, [15]純正九蓮宝燈

	int score = 0;
	for(int idx = EXT_YAKU_RECORD1; idx <= EXT_YAKU_RECORD5; ++idx)
		rmm.change_koma_data_ext(idx, 0);

	vector<int> all_set_id; //槓子・刻子を集約
	vector<int> all_set_id_with_jt; //槓子・刻子・雀頭を集約
	vector<int> all_seq_id; //順子を集約
	std::sort(mld.seq_id.begin(), mld.seq_id.end()); //面前限定の役はこちらを使う

	if (mld.pair_id.size() == 7) {
		all_set_id_with_jt.insert(all_set_id_with_jt.end(), mld.pair_id.begin(), mld.pair_id.end());
		//all_set_id.insert(all_set_id.end(), mld.pair_id.begin(), mld.pair_id.end());
	}
	else {
		all_set_id.insert(all_set_id.end(), mld.quad_id.begin(), mld.quad_id.end());
		all_set_id.insert(all_set_id.end(), mld.cquad_id.begin(), mld.cquad_id.end());
		all_set_id.insert(all_set_id.end(), mld.set_id.begin(), mld.set_id.end());
		all_set_id.insert(all_set_id.end(), mld.cset_id.begin(), mld.cset_id.end());
		all_set_id_with_jt = all_set_id;
		all_set_id_with_jt.insert(all_set_id_with_jt.end(), mld.jantou);
	}
	std::sort(all_set_id.begin(), all_set_id.end());
	std::sort(all_set_id_with_jt.begin(), all_set_id_with_jt.end());

	/*
	fprintf(stderr, "all_set_id:");
	for (auto id : all_set_id) {
		fprintf(stderr, " %d", id);
	}
	fprintf(stderr, "\n");
	*/

	all_seq_id.insert(all_seq_id.end(), mld.seq_id.begin(), mld.seq_id.end());
	all_seq_id.insert(all_seq_id.end(), mld.cseq_id.begin(), mld.cseq_id.end());
	std::sort(all_seq_id.begin(), all_seq_id.end()); //面前限定の役はこちらを使う

	/*
	fprintf(stderr, "\n");
	fprintf(stderr, "all_seq_id:");
	for (auto id : all_seq_id) {
		fprintf(stderr, " %d", id);
	}
	fprintf(stderr, "\n");
	*/

	//fprintf(stderr, "ri %d %d=%d\n", rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player, is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player));
	//リーチ・ダブル立直
	if (is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player)) {
		if (is_player_db_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player))
			set_yaku(rmm, player, score, Yaku_M::DOUBLE_RIICHI);
		else
			set_yaku(rmm, player, score, Yaku_M::RIICHI);
		if (is_player_sp_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player)) {
			set_yaku(rmm, player, score, Yaku_M::IPPATSU);
		}
	}
	//門前清自摸和
	if (is_menzen(rmm, player) && tumo_flag ) {
		set_yaku(rmm, player, score, Yaku_M::MENZEN_TSUMO);
	}

	//断么九
	vector<int> intersection;
	std::set_intersection(all_set_id_with_jt.begin(), all_set_id_with_jt.end(), set_yaopai.begin(), set_yaopai.end(), std::back_inserter(intersection));
	std::set_intersection(all_seq_id.begin(), all_seq_id.end(), seq_yaopai.begin(), seq_yaopai.end(), std::back_inserter(intersection));
	if ( intersection.empty() ) {
		set_yaku(rmm, player, score, Yaku_M::TANYAO);
	}

	//平和
	if (is_menzen(rmm, player) && is_supai(mld.jantou) && all_seq_id.size() == 4 && mld.waiting_state == Waiting::RYANMEN) {
		set_yaku(rmm, player, score, Yaku_M::PINFU);
	}

	//一盃口・二盃口
	int num_iipeiko = 0; //七対子と二盃口は両立しない　七対子のチェックにも利用
	if ( is_menzen(rmm, player) && mld.seq_id.size() >= 2) { // size_t は負にならないので注意
		for (size_t idx = 0; idx < mld.seq_id.size() - 1; ++idx) {
			if (mld.seq_id[idx] == mld.seq_id[idx + 1]) {
				++num_iipeiko;
				idx++; //一色三順をダブルカウントしないように
			}
		}
		if (num_iipeiko == 2) {
			set_yaku(rmm, player, score, Yaku_M::RYANPEIKOU);
		}
		else if (num_iipeiko == 1) {
			set_yaku(rmm, player, score, Yaku_M::IIPEIKOU);
		}
	}

	//嶺上開花
	if ( (exist_player(rmm, EXT_CAN_KAN_PLAYER) && !exist_player(rmm, EXT_KANED_PLAYER) ) ||
		 (exist_player(rmm, EXT_CAN_ANKAN_PLAYER) && !exist_player(rmm, EXT_ANKANED_PLAYER)) ||
		 (exist_player(rmm, EXT_CAN_KAKAN_PLAYER) && !exist_player(rmm, EXT_KAKANED_PLAYER) && !exist_player(rmm, EXT_RONED_PLAYER)) )
	{
		set_yaku(rmm, player, score, Yaku_M::RINSHAN_KAIHOU);
	}

	//搶槓
	if (exist_player(rmm, EXT_CAN_KAKAN_PLAYER) && !exist_player(rmm, EXT_KAKANED_PLAYER) && exist_player(rmm, EXT_RONED_PLAYER)) { //加槓した直後のロン
		set_yaku(rmm, player, score, Yaku_M::CHANKAN);
	}

	//海底摸月・河底撈魚
	if (rmm.get_koma_data_size(YAMA) == 0) {
		if ( !exist_player(rmm, EXT_RONED_PLAYER) ) {
			set_yaku(rmm, player, score, Yaku_M::HAITEI_RAOYUE);
		}
		else {
			set_yaku(rmm, player, score, Yaku_M::HOUTEI_RAOYUI);
		}
	}

	//三色同順・一気通貫
	if (mld.seq_id.size() >= 3) { // size_t は負にならないので注意
		for (size_t idx = 0; idx < mld.seq_id.size() - 2; ++idx) {
			if ( ( get_supai_num(mld.seq_id[idx]) == get_supai_num(mld.seq_id[idx + 1]) ) && ( get_supai_num(mld.seq_id[idx+1]) == get_supai_num(mld.seq_id[idx + 2]) ) ) {
				set_yaku(rmm, player, score, Yaku_M::SANSHOKU_DOUJUN);
				break; //一気通貫とは両立しない
			}
			if ((mld.seq_id[idx] == IMAN && mld.seq_id[idx + 1] == SUMAN && mld.seq_id[idx + 2] == TIMAN) ||
				(mld.seq_id[idx] == IPIN && mld.seq_id[idx + 1] == SUPIN && mld.seq_id[idx + 2] == TIPIN) ||
				(mld.seq_id[idx] == ISO && mld.seq_id[idx + 1] == SUSO && mld.seq_id[idx + 2] == TISO)) {
				set_yaku(rmm, player, score, Yaku_M::IKKI_TSUUKAN);
				break; //三色同順とは両立しない
			}
		}
	}

	//純全帯么九・清老頭
	//混全帯么九・混老頭
	if (std::includes(set_junyaopai.begin(), set_junyaopai.end(), all_set_id_with_jt.begin(), all_set_id_with_jt.end())) {
		if (all_seq_id.size() == 0 && mld.pair_id.size() != 7) { //順子がない・七対子形じゃない
			set_yaku(rmm, player, score, Yaku_M::CHINROUTOU);
		}
		else if (std::includes(seq_yaopai.begin(), seq_yaopai.end(), all_seq_id.begin(), all_seq_id.end())) {
			set_yaku(rmm, player, score, Yaku_M::JUNCHANTAIYAO);
		}
	} else if (std::includes(set_yaopai.begin(), set_yaopai.end(), all_set_id_with_jt.begin(), all_set_id_with_jt.end())) {
		if (all_seq_id.size() == 0) { //順子がない
			set_yaku(rmm, player, score, Yaku_M::HONROUTOU);
		}
		else if (std::includes(seq_yaopai.begin(), seq_yaopai.end(), all_seq_id.begin(), all_seq_id.end())) {
			set_yaku(rmm, player, score, Yaku_M::HONCHANTAIYAO);
		}
	}

	//七対子
	if (mld.pair_id.size() == 7 && num_iipeiko != 2) {
		set_yaku(rmm, player, score, Yaku_M::CHIITOITSU);
	}

	//対々和
	if (all_set_id.size() == 4) {
		set_yaku(rmm, player, score, Yaku_M::TOITOIHOU);
	}

	//三暗刻・四暗刻
	int num_ankou = (int)mld.set_id.size();
	for (int idx = 0; idx < rmm.get_koma_data_size(furo_player_name(player)); ++idx) {
		if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::ANKAN)
			num_ankou += 1;
	}
	if (num_ankou == 3) {
		set_yaku(rmm, player, score, Yaku_M::SANANKOU);
	}
	else if (num_ankou == 4) {
		if(mld.waiting_state == Waiting::TANKI)
			set_yaku(rmm, player, score, Yaku_M::SUUANKOU_TANKI);
		else
			set_yaku(rmm, player, score, Yaku_M::SUUANKOU);
	}

	//三色同刻
	vector<int> essential_elements;
	if (mld.pair_id.size() != 7) { //七対子型はNG
		for (int idx = 0; idx < 9; ++idx) {
			essential_elements.clear();
			essential_elements.push_back(IMAN + idx);
			essential_elements.push_back(IPIN + idx);
			essential_elements.push_back(ISO + idx);
			if (std::includes(all_set_id.begin(), all_set_id.end(), essential_elements.begin(), essential_elements.end())) {
				set_yaku(rmm, player, score, Yaku_M::SANSHOKU_DOUKOU);
				break;
			}
		}
	}

	//三槓子・四槓子
	if ((mld.quad_id.size() + mld.cquad_id.size()) == 3) {
		set_yaku(rmm, player, score, Yaku_M::SANKANTSU);
	} else if ((mld.quad_id.size() + mld.cquad_id.size()) == 4) {
		set_yaku(rmm, player, score, Yaku_M::SUUKANTSU);
	}

	//大三元・小三元・白・發・中・東(将来的には場風)
	bool haku_flag = false;
	bool hatsu_flag = false;
	bool chun_flag = false;
	bool ton_flag = false;

	for (auto kt : all_set_id) {
		if (kt == HAKU) haku_flag = true;
		if (kt == HATSU) hatsu_flag = true;
		if (kt == CHUN) chun_flag = true;
		if (kt == TON) ton_flag = true;
	}
	int hhc_num = haku_flag + hatsu_flag + chun_flag;
	if (hhc_num == 3) {
		set_yaku(rmm, player, score, Yaku_M::DAISANGEN);
	}
	else {
		if (hhc_num == 2 && (mld.jantou == HAKU || mld.jantou == HATSU || mld.jantou == CHUN)) {
			set_yaku(rmm, player, score, Yaku_M::SHOUSANGEN);
		}
		if (haku_flag) {
			set_yaku(rmm, player, score, Yaku_M::HAKU);
		}
		if (hatsu_flag) {
			set_yaku(rmm, player, score, Yaku_M::HATSU);
		}
		if (chun_flag) {
			set_yaku(rmm, player, score, Yaku_M::CHUN);
		}
	}
	if (ton_flag) {
		set_yaku(rmm, player, score, Yaku_M::TON);
	}

	//混一色・清一色
	vector<int> all_elements;
	vector<int> all_id;
	all_id = all_set_id_with_jt;
	all_id.insert(all_id.end(), all_seq_id.begin(), all_seq_id.end());
	std::sort(all_id.begin(), all_id.end());
	auto new_end = std::unique(all_id.begin(), all_id.end()); //includesを正常稼働させるため重複要素を削除
	all_id.erase(new_end, all_id.end()); //新しい終端を有効に

	int chiniso_type = 0; //あとで九蓮宝燈の判定に利用

	vector<int> supai_list = { IMAN, IPIN, ISO };
	for (auto st_kt : supai_list) {
		all_elements.clear();
		for (int idx = 0; idx < 9; ++idx) {
			all_elements.push_back(st_kt + idx);
		}
		if (std::includes(all_elements.begin(), all_elements.end(), all_id.begin(), all_id.end())) {
			set_yaku(rmm, player, score, Yaku_M::CHINISO);
			chiniso_type = st_kt;
			break;
		}
		else {
			all_elements.insert(all_elements.end(), set_jipai.begin(), set_jipai.end());
			if (std::includes(all_elements.begin(), all_elements.end(), all_id.begin(), all_id.end())) {
				set_yaku(rmm, player, score, Yaku_M::HONISO);
				break;
			}
		}
	}

	//国士無双
	if (mld.num_yaopai == (int)set_yaopai.size()) {
		if(mld.waiting_state == Waiting::TANKI)
			set_yaku(rmm, player, score, Yaku_M::KOKUSHI_MUSOU);
		else
			set_yaku(rmm, player, score, Yaku_M::KOKUSHI_MUSOU13);
	}

	//字一色・対々和
	if (all_set_id.size() == 4) {
		bool is_tuiisou = true;
		for (int pai_id : all_set_id_with_jt) {
			if (std::find(set_jipai.begin(), set_jipai.end(), pai_id) == set_jipai.end()) {
				is_tuiisou = false;
				break;
			}
		}
		if (is_tuiisou) {
			set_yaku(rmm, player, score, Yaku_M::TSUIISO);
		}
		//set_yaku(rmm, player, score, Yaku_M::TOITOIHOU);
	}

	//小四喜・大四喜
	bool nann_flag = false;
	bool sha_flag = false;
	bool pe_flag = false;

	vector<int> set_fengpai = { TON, NANN, SHA, PE };

	for (auto kt : all_set_id) {
		if (kt == TON) ton_flag = true;
		if (kt == NANN) nann_flag = true;
		if (kt == SHA) sha_flag = true;
		if (kt == PE) pe_flag = true;
	}

	int feng_set_num = ton_flag + nann_flag + sha_flag + pe_flag;

	bool is_fengpai_jantou = (mld.jantou == TON || mld.jantou == NANN || mld.jantou == SHA || mld.jantou == PE);


	// 大四喜 
	if (feng_set_num == 4) {
		set_yaku(rmm, player, score, Yaku_M::DAISUUSHII);
	}

	// 小四喜 
	else if (feng_set_num == 3 && is_fengpai_jantou == 1) {
		set_yaku(rmm, player, score, Yaku_M::SHOUSUUSHII);
	}

	//緑一色
	vector<int> set_ryuuisopai = { RYANSO, SANSO, SUSO, ROSO, PASO, HATSU };

	for (int pai_id : all_set_id) {
		if (pai_id == HATSU) hatsu_flag = true;
	}

	vector<int> all_pai_id;

	all_pai_id.insert(all_pai_id.end(), all_set_id_with_jt.begin(), all_set_id_with_jt.end());

	for (int seq_start_id : all_seq_id) {
		all_pai_id.push_back(seq_start_id);
		all_pai_id.push_back(seq_start_id + 1);
		all_pai_id.push_back(seq_start_id + 2);
	}

	bool is_ryuuisou = true;
	for (int pai_id : all_pai_id) {
		if (std::find(set_ryuuisopai.begin(), set_ryuuisopai.end(), pai_id) == set_ryuuisopai.end()) {
			is_ryuuisou = false;
			break;
		}
	}

	if (is_ryuuisou) {
		set_yaku(rmm, player, score, Yaku_M::RYUUIISO);
	}

	//九蓮宝燈
	bool churen_flag = true;
	bool pure_churen_flag = true;
	if (chiniso_type != 0) {
		for (int supai_idx = 0; supai_idx < 9; supai_idx++) {
			int kmnum = rmm.count_koma_type(chiniso_type + supai_idx, player);
			if (supai_idx == 0 || supai_idx == 8) {
				if (kmnum < 3) {
					pure_churen_flag = false;
					churen_flag = false;
					break;
				}
				if((mld.waiting_tile == chiniso_type + supai_idx) && kmnum < 4)
					pure_churen_flag = false;
			}
			else{
				if (kmnum < 1) {
					pure_churen_flag = false;
					churen_flag = false;
					break;
				}
				if ((mld.waiting_tile == chiniso_type + supai_idx) && kmnum < 2)
					pure_churen_flag = false;
			}
		}
		if (pure_churen_flag)
			set_yaku(rmm, player, score, Yaku_M::JUNSEI_CHUUREN_POUTOU);
		else if(churen_flag)
			set_yaku(rmm, player, score, Yaku_M::CHUUREN_POUTOU);
	}

	//天和・地和
	if (rmm.get_koma_data_size(kawa_player_name(player)) == 0) {
		if (!rmm.assist_hand_flag) {
			if (rmm.first_move_player_name == player) {
				set_yaku(rmm, player, score, Yaku_M::TENHOU);
			}
			else if ((rmm.get_koma_data_size(furo_player_name(_1P)) == 0) ||
				(rmm.get_koma_data_size(furo_player_name(_2P)) == 0) ||
				(rmm.get_koma_data_size(furo_player_name(_3P)) == 0) ||
				(rmm.get_koma_data_size(furo_player_name(_4P)) == 0))
			{
				set_yaku(rmm, player, score, Yaku_M::CHIIHOU);
			}
		}
	}

	//ドラ(ドラの得点はあとで加算する)
	int dora_num = 0;
	for (int idx = 0; idx < rmm.get_koma_data_size(DORA); ++idx) {
		dora_num += rmm.count_koma_type(next_koma_type(rmm.get_koma_data(DORA, idx)), player);
		dora_num += rmm.count_koma_type(next_koma_type(rmm.get_koma_data(DORA, idx)), furo_player_name(player));
	}
	set_mahjong_yaku2ext(rmm, Yaku_M::DORA, dora_num);
	//裏ドラ(裏ドラの得点はあとで加算する)
	dora_num = 0;
	if (is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), player)) {
		//1 3 5 7 d0 10 12 ->1 3 5 d1 d0 9    ->1 3 d2 d1 d0 8 -> 1 d3 d2 d1 d0   -> d4 d3 d2 d1 d0  
		//0 2 4 6  8  9 11   0 2 4  6  7 8 10   0 2  4  5  6 7    0  2  3  4  5 6     0  1  2  3  4
		// 追加ドラは 9 - (追加前の)doraの牌数*2 が WANPI idx
		// 裏ドラは 9 - doraの牌数 - dora_idx が WANPAI idx
		for (int idx = 0; idx < rmm.get_koma_data_size(DORA); ++idx) {
			//fprintf(stderr, "裏ドラ：%d %d\n", rmm.get_koma_data(WANPAI, 9 - rmm.get_koma_data_size(DORA) - idx), next_koma_type(rmm.get_koma_data(WANPAI, 9 - rmm.get_koma_data_size(DORA) - idx)));
			dora_num += rmm.count_koma_type(next_koma_type(rmm.get_koma_data(WANPAI, 9 - rmm.get_koma_data_size(DORA) - idx)), player);
			dora_num += rmm.count_koma_type(next_koma_type(rmm.get_koma_data(WANPAI, 9 - rmm.get_koma_data_size(DORA) - idx)), furo_player_name(player));
		}
	}
	set_mahjong_yaku2ext(rmm, Yaku_M::URA_DORA, dora_num);

	if (score >= YAKUMAN_SCORE)
		score = YAKUMAN_SCORE;

	return score;
}

bool check_jipai(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld, int st_koma_type, int ed_koma_type)
{
	for (int kt = st_koma_type; kt <= ed_koma_type; ++kt) { //字牌の刻子チェック
		switch (rmm.count_koma_type(kt, player)) {
		case LEN_KOTSU:
			mld.set_id.push_back(kt);
			if (kt == mld.waiting_tile)
				mld.waiting_state = Waiting::SHANPON;
			break;
		case LEN_JANTOU:
			if (mld.jantou != 0) { //すでに雀頭がある場合はNG
				mld.waiting_state = Waiting::NONE;
				return false;
			}
			else {
				mld.jantou = kt;
				if (kt == mld.waiting_tile)
					mld.waiting_state = Waiting::TANKI;
			}
			break;
		case 1:
			mld.waiting_state = Waiting::NONE;
			return false;
			break;
		default:
			break;
		}
	}

	return true;
}

bool check_supai_wo_jantou(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld, int base_koma_type, vector<int>& kt_num)
{
	for (int idx = 0; idx < 9; ++idx) {
		if (kt_num[idx] >= LEN_KOTSU) { // これ以下がない場合刻子確定
			mld.set_id.push_back(base_koma_type + idx);
			if (base_koma_type + idx == mld.waiting_tile)
				mld.waiting_state = Waiting::SHANPON;
			kt_num[idx] -= LEN_KOTSU;
		}
		if (kt_num[idx] > 0 && idx < 7) { //数値の分だけ順子
			if (kt_num[idx + 1] >= kt_num[idx] && kt_num[idx + 2] >= kt_num[idx]) {
#if DEBUG_FULLHANDED
				fprintf(stderr, "push %d(%d)\n", base_koma_type + idx, kt_num[idx]);
#endif
				for (int i = kt_num[idx]; i > 0; --i) {
					mld.seq_id.push_back(base_koma_type + idx);
					if (base_koma_type + idx == mld.waiting_tile) {
						if (idx == 6)
							mld.waiting_state = Waiting::PENCHAN;
						else
							mld.waiting_state = Waiting::RYANMEN;
					}
					else if (base_koma_type + idx + 1 == mld.waiting_tile) {
						mld.waiting_state = Waiting::KANCHAN;
					}
					else if (base_koma_type + idx + 2 == mld.waiting_tile) {
						if (idx == 0)
							mld.waiting_state = Waiting::PENCHAN;
						else
							mld.waiting_state = Waiting::RYANMEN;
					}
				}
				kt_num[idx + 2] -= kt_num[idx];
				kt_num[idx + 1] -= kt_num[idx];
				kt_num[idx + 0] = 0;//最後に引く
			}
			else {
#if DEBUG_FULLHANDED
				fprintf(stderr, "%d+%d(%d)a\n", base_koma_type, idx, kt_num[idx]);
#endif
				mld.waiting_state = Waiting::NONE;
				return false;
			}
		}
		else if (kt_num[idx] > 0) {
#if DEBUG_FULLHANDED
			fprintf(stderr, "%d+%d(%d)b\n", base_koma_type, idx, kt_num[idx]);
#endif
			mld.waiting_state = Waiting::NONE;
			return false;
		}
	}
	return true;
}

bool check_supai(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld, int base_koma_type)
{
	vector<int> kt_num;
	kt_num.resize(9);
	for (int idx = 0; idx < 9; ++idx) {
		kt_num[idx] = rmm.count_koma_type(base_koma_type + idx, player);
		if (rmm.game_select == GM_SUZUMEJONG)
			kt_num[idx] += rmm.count_koma_type(REGULAR_TO_RED(base_koma_type + idx), player);
	}

#if DEBUG_FULLHANDED
	fprintf(stderr, "base=%d:", base_koma_type);
	for (int idx = 0; idx < 9; ++idx) {
		fprintf(stderr, " %d", kt_num[idx]);
	}
	fprintf(stderr, "\n");
	fprintf(stderr, "jt=%d, %d\n", mld.jantou, rmm.game_select);
#endif
	if (mld.jantou != 0 || rmm.game_select == GM_SUZUMEJONG)
		return check_supai_wo_jantou(rmm, player, mld, base_koma_type, kt_num);
	else {
		for (int idx = 0; idx < 9; ++idx) {
			if (kt_num[idx] >= 2) { // 2枚以上あればそれを仮雀頭としてtenpaiチェック
				vector<int> tmp_kt_num = kt_num;
				Meld tmp_mld = mld;
				tmp_kt_num[idx] -= 2;
				tmp_mld.jantou = base_koma_type + idx;
				if (check_supai_wo_jantou(rmm, player, tmp_mld, base_koma_type, tmp_kt_num)) {
					mld = tmp_mld;
					if (base_koma_type + idx == mld.waiting_tile)
						mld.waiting_state = Waiting::TANKI;
					return true;
				}
			}
		}
		return check_supai_wo_jantou(rmm, player, mld, base_koma_type, kt_num);
	}
}

void check_furo(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld) { // 副露の組み合わせチェック

	if (rmm.game_select == GM_SUZUMEJONG) {
		fprintf(stderr, "Error: すずめ麻雀では check_furo()呼び出し禁止");
		return;
	}

	int prev_idx = 0;
	for (int idx = 0; idx < rmm.get_koma_data_size(furo_player_name(player)); ++idx) {
		if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::KAN) {
			mld.cquad_id.push_back(get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx)));
			prev_idx += 4;
		}
		else if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::KAKAN) {
			mld.cquad_id.push_back(get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx)));
			prev_idx += 4;
		}
		else if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::ANKAN) {
			mld.quad_id.push_back(get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx)));
			prev_idx += 4;
		}
		else if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::PON) {
			if (idx >= prev_idx) { // KAKAN とダブルカウントしないように
				mld.cset_id.push_back(get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx)));
				prev_idx += 3;
			}
		}
		else if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) == (int)CallingState::CHI) {
			int min_km = TON; //数牌より大きな値
			for (int idx = prev_idx; idx < prev_idx + 3; ++idx) {
				if (min_km > get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx)))
					min_km = get_furo_koma_type(rmm.get_koma_data(furo_player_name(player), idx));
			}
			mld.cseq_id.push_back(min_km);
			prev_idx += 3;
		}
	}
}

//和了れる形に揃っているか判定する関数・揃っていればポイントも計算
bool full_handed(RULES_and_MAKE_MOVE& rmm, int player, int waiting_tile, int& score, bool tumo_flag) {
	//int hai_count = 0;
	//int hantei = 0;
	std::vector<int> suzumejong_tehai;

	Meld mld;

	int jantou_num;
	jantou_num = (rmm.game_select == GM_MAHJONG) ? 2 : 0;

	//fprintf(stderr, "DEBUG: game_select=%d, jantou_num=%d, hand_size=%d\n", rmm.game_select, jantou_num, rmm.get_koma_data_size(player));

	if (rmm.get_koma_data_size(player) % 3 != jantou_num) {
		// 手牌サイズが不正な場合にのみ実行される
		//fprintf(stderr, "ERROR: Invalid hand size: %d\n", rmm.get_koma_data_size(player));
		return false; // ここで false になっていないか確認
	}

	int meld_num = rmm.get_koma_data_size(player) / 3;
	mld.waiting_tile = (waiting_tile>=ISOR)?RED_TO_REGULAR(waiting_tile):waiting_tile;

	bool kokushi_flag = false;
	bool chitoitsu_flag = false;
	//七対子・国士チェック
	if (is_menzen(rmm, player)) {
		for (auto km : set_yaopai) {
			if (rmm.count_koma_type(km, player) == 2) {
				mld.pair_id.push_back(km);
				mld.num_yaopai += 1;
			}
			else if (rmm.count_koma_type(km, player) == 1){
				mld.num_yaopai += 1;
			}
		}
		for (auto km : set_tanyaopai) {
			if(rmm.count_koma_type(km, player) == 2)
				mld.pair_id.push_back(km);
		}
	}
	if (mld.num_yaopai == (int)set_yaopai.size() && mld.pair_id.size() == 1) {
#if DEBUG_FULLHANDED
		fprintf(stderr, "国士の上がり形(%zd)\n", set_yaopai.size());
#endif
		kokushi_flag = true; //国士の上がり形
		if ((int)mld.pair_id.size() == waiting_tile)
			mld.waiting_state = Waiting::RYANMEN;
		else
			mld.waiting_state = Waiting::TANKI;
	}
	else if (mld.pair_id.size() == 7) {
#if DEBUG_FULLHANDED
		fprintf(stderr, "七対子の上がり形\n");
#endif
		chitoitsu_flag = true;
		mld.waiting_state = Waiting::TANKI;
	}

#if DEBUG_FULLHANDED
	for (int i = 0; i < rmm.get_koma_data_size(player); ++i) {
		fprintf(stderr, "%d ", rmm.get_koma_data(player, i));
	}
	fprintf(stderr, "\n");
#endif

	if (!kokushi_flag) { //七対子は通常の上がり型(主に二盃口)である可能性もあるのでチェック
		while (true) { //ループはせずbreakで抜けるために利用
			//字牌のチェック
			if (!check_jipai(rmm, player, mld, (rmm.game_select == GM_MAHJONG) ? TON : HATSU, CHUN)) {
				if (chitoitsu_flag) break;
				return false;
			}

			//数牌のチェック
			if (rmm.game_select == GM_MAHJONG) {
				if (!check_supai(rmm, player, mld, IMAN)) {
					if (chitoitsu_flag) break;
					return false;
				}
				if (!check_supai(rmm, player, mld, IPIN)) {
					if (chitoitsu_flag) break;
					return false;
				}
			}
			if (!check_supai(rmm, player, mld, ISO)) {
				if (chitoitsu_flag) break;
				return false;
			}

#if DEBUG_FULLHANDED
			fprintf(stderr, "(%d:%zu %zu %d ws=%d)\n", meld_num, mld.set_id.size(), mld.seq_id.size(), mld.jantou, mld.waiting_state);
#endif
			if (((int)mld.set_id.size() + (int)mld.seq_id.size()) != meld_num) {
				if (chitoitsu_flag) break;
				return false;
			}
			if (rmm.game_select == GM_MAHJONG && mld.jantou == 0) {
				if (chitoitsu_flag) break;
				return false;
			}

			if (rmm.game_select == GM_MAHJONG) { // meld_num チェック後に RON対象牌の場合 set->cset, seq->cseq に移動させてから副露をカウント

				//ロン牌は set->cset seq->cseq
				if (!tumo_flag) {
					bool set_flag = false;

					auto it = std::find(mld.set_id.begin(), mld.set_id.end(), waiting_tile);
					if (it != mld.set_id.end()) {
						set_flag = true; // 当たり牌が set に見つかった
						// 見つかった要素を削除
						mld.cset_id.push_back(*it);
						mld.set_id.erase(it);
					}
					if (!set_flag) {
						//bool seq_flag = false;
						for (int wt = waiting_tile; wt >= waiting_tile - 2; wt--) {
							auto it2 = std::find(mld.seq_id.begin(), mld.seq_id.end(), wt);
							if (it2 != mld.seq_id.end()) {
								//seq_flag = true; // 当たり牌が seq に見つかった
								// 見つかった要素を削除
								mld.cseq_id.push_back(*it2);
								mld.seq_id.erase(it2);
								break;
							}
						}
					}
				}

				check_furo(rmm, player, mld);
			}
#if DEBUG_FULLHANDED
			fprintf(stderr, "furo(%zu %zu %zu %zu)\n", mld.quad_id.size(), mld.cquad_id.size(), mld.cset_id.size(), mld.cseq_id.size());
#endif
			break;
		}
	}

	if (rmm.game_select == GM_MAHJONG)
		score = mahjong_score_calculation(rmm, player, mld, tumo_flag);
	else
		score = suzumejong_score_calculation(rmm, player, mld);

#if DEBUG_FULLHANDED
	fprintf(stderr, "score = %d\n", score);
#endif

	if (mld.waiting_state == Waiting::NONE) {
		if(chitoitsu_flag)
			mld.waiting_state = Waiting::TANKI;
		else
			fprintf(stderr, "Error: 上がり状態なのに待ち状態が確定していない\n");
	}

	return true;
}

//山からツモり、和了形なら得点計算する関数
void DrawTile(RULES_and_MAKE_MOVE& rmm, int draw_player, bool kan_flag = false) {

	if ((rmm.get_koma_data_size(draw_player) + get_furo_size(rmm, draw_player) != initial_hand_tiles) ) {
		fprintf(stderr,"Error: %dP illegal draw (%d %d)\n", rmm.pn_to_disppn(draw_player), rmm.get_koma_data_size(draw_player), get_furo_size(rmm, draw_player));
		rmm.print_koma_data_ext_mahjong(stderr);
		exit(1);
	}

	int drawn_tile;

	if (kan_flag) {
		if (rmm.get_koma_data_size(WANPAI) < 7) {
			fprintf(stderr, "Error: Lack of WANPAI (%d)\n", rmm.get_koma_data_size(WANPAI));
			return;
		}
		// 追加ドラは 9 - (追加前の)doraの牌数*2 が WANPI idx
		drawn_tile = rmm.get_koma_type(WANPAI, rmm.get_koma_data_size(WANPAI) - 1);
		rmm.add_koma_data(drawn_tile, draw_player);
		rmm.del_koma_data(drawn_tile, WANPAI);
		int addede_dora = rmm.get_koma_type(WANPAI, 9-rmm.get_koma_data_size(DORA)*2);
		rmm.add_koma_data(addede_dora, DORA);
		rmm.del_koma_data(addede_dora, WANPAI);
	}
	else
	{
		if (rmm.get_koma_data_size(YAMA) == 0) {
			//fprintf(stderr, "Warning: YAMA0 (%d %d)\n", rmm.get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), rmm.get_koma_data_ext(EXT_CAN_TUMO_PLAYER) );
			rmm.ed.set_draw();
			return;
		}
		drawn_tile = rmm.get_koma_type(YAMA, rmm.get_koma_data_size(YAMA) - 1);
		rmm.add_koma_data(drawn_tile, draw_player);
		rmm.del_koma_data(drawn_tile, YAMA);
	}

	//draw_playerがツモ和了りできるならポイント計算
	int score;
	if (full_handed(rmm, draw_player, drawn_tile, score, true)) { //ツモ上がりでの判定
		rmm.change_koma_data_ext(EXT_SCORE, score);
		if (rmm.get_koma_data_ext(EXT_SCORE) >= hora_min_score)
			set_pn_to_data_ext(rmm, EXT_CAN_TUMO_PLAYER, draw_player);
	}
	else if(rmm.game_select == GM_MAHJONG){
		rmm.change_koma_data_ext(EXT_RIICHIED_PLAYER_BIT, clear_player_sp_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT),draw_player) ); //立直一発フラグの解除

		if (enable_kan(rmm)) {
			//加槓できるかチェック
			for (int idx = 0; idx < rmm.get_koma_data_size(furo_player_name(draw_player)); ++idx) {
				if (get_furo_calling_state(rmm.get_koma_data(furo_player_name(draw_player), idx)) == (int)CallingState::PON) {
					int target_kt = get_furo_koma_type(rmm.get_koma_data(furo_player_name(draw_player), idx));
					if (rmm.count_koma_type(target_kt, draw_player) != 0) { // 加槓はツモしたタイミングであれば手牌からでもできる
						set_pn_to_data_ext(rmm, EXT_CAN_KAKAN_PLAYER, draw_player);
						set_pn_to_data_ext(rmm, EXT_KAKANED_PLAYER, draw_player);
						rmm.change_koma_data_ext(EXT_RONED_TILE, target_kt);
					}
				}
			}
			//暗槓できるかチェック
			for (int idx = 0; idx < rmm.get_koma_data_size(draw_player); ++idx) {
				int target_kt = rmm.get_koma_type(draw_player, idx);
				if (rmm.count_koma_type(target_kt, draw_player) == LEN_KAN) {
					set_pn_to_data_ext(rmm, EXT_CAN_ANKAN_PLAYER, draw_player);
					set_pn_to_data_ext(rmm, EXT_ANKANED_PLAYER, draw_player);
					rmm.change_koma_data_ext(EXT_ANKANED_TILE, target_kt);
				}
			}
		}
	}
}

//ロン等の鳴きが発生するかチェックする関数
bool check_calling(RULES_and_MAKE_MOVE& rmm, int koma_type, int discarding_player, bool only_ron_flag) {

	bool result = false;

	if ( exist_player(rmm, EXT_CAN_RON_PLAYER_BIT) ) {
		fprintf(stderr, "Error:RON処理が解消されていないのに通常処理に移っている\n");
		exit(1);
	}

#if DEBUG_MAHJONG
		fprintf(stderr, "DEBUG: calling check()\n");
#endif

	for (int pn = _1P; pn < rmm.get_player_num(); ++pn) {

		if (pn == discarding_player)
			continue;
		//フリテンでない場合、捨て牌を一度addしてロンできるか確認　同順フリテンは未実装
		else if (rmm.count_koma_type(koma_type, kawa_player_name(pn)) == 0 &&
			((koma_type <= CHUN) ||
				(is_red(koma_type) && rmm.count_koma_type(RED_TO_REGULAR(koma_type), kawa_player_name(pn)) == 0)))
		{
			int score = 0;
			rmm.add_koma_data(koma_type, pn);

			if (full_handed(rmm, pn, koma_type, score, false)) { //ロン上がりでの判定
				//fprintf(stderr, " full");
				if (score >= hora_min_score) {
					rmm.change_koma_data_ext(EXT_CAN_RON_PLAYER_BIT, set_player_bit(rmm.get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT),pn));
					set_pn_to_data_ext(rmm, EXT_RONED_PLAYER, discarding_player);
					rmm.change_koma_data_ext(EXT_RONED_TILE, koma_type);
					result = true;
				}
				else if (pn == _1P)
					rmm.change_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON, score); // GUI用
			}
			rmm.del_koma_data(koma_type, pn);
		}
		//fprintf(stderr, "\n");
	}

	if (only_ron_flag) //槍槓チェックはロンのみ
		return result;

	if (rmm.game_select == GM_MAHJONG) {

		for (int pn = _1P; pn < rmm.get_player_num(); ++pn) {
			if (pn == discarding_player) //捨てた本人はポンできない
				continue;
			else if (is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), pn)) //立直中のプレイヤはポンできない
				continue;

			else {
				if (rmm.count_koma_type(koma_type, pn) == 3 && enable_kan(rmm)) {
					set_pn_to_data_ext(rmm, EXT_CAN_KAN_PLAYER, pn);
					set_pn_to_data_ext(rmm, EXT_KANED_PLAYER, discarding_player);
					set_pn_to_data_ext(rmm, EXT_CAN_PON_PLAYER, pn); //カンできるときはポンも可能
					set_pn_to_data_ext(rmm, EXT_PONED_PLAYER, discarding_player);
					rmm.change_koma_data_ext(EXT_RONED_TILE, koma_type);
					result = true; //ツモを行わない
				}
				else if (rmm.count_koma_type(koma_type, pn) >= 2) {
					set_pn_to_data_ext(rmm, EXT_CAN_PON_PLAYER, pn);
					set_pn_to_data_ext(rmm, EXT_PONED_PLAYER, discarding_player);
					rmm.change_koma_data_ext(EXT_RONED_TILE, koma_type);
					result = true; //ツモを行わない
				}
			}
		}

		if (is_supai(koma_type)) {
			if (!is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), shimocha(rmm, discarding_player))) { //立直中ではないプレイヤがチーできる
				if (check_tatsu(rmm, shimocha(rmm, discarding_player), koma_type)) {
					set_pn_to_data_ext(rmm, EXT_CAN_CHI_PLAYER, shimocha(rmm, discarding_player) );
					set_pn_to_data_ext(rmm, EXT_CHIED_PLAYER, discarding_player);
					rmm.change_koma_data_ext(EXT_RONED_TILE, koma_type);

					result = true; //ツモを行わない
				}
			}
		}

		//立直のチェックの前に他の鳴きフラグは立てておく(立直選択後は鳴きチェックしない)
		if (rmm.get_koma_data_ext(EXT_CAN_RIICHI_PLAYER) != 0) {
			fprintf(stderr, "Error:立直フラグが解消されていなのに鳴きチェック処理がなされている\n");
			for (int idx = 0; idx < (int)rmm.get_koma_data_ext_size(); idx++) {
				fprintf(stderr, " %d", rmm.get_koma_data_ext(idx));
			}
			fprintf(stderr, "\n");
			exit(0);
		}
		if ( !is_player_bit(rmm.get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), discarding_player)) { // 立直中ではないプレイヤが立直できる
			if (is_menzen(rmm, discarding_player) && is_tenpai(rmm, discarding_player)) {
				set_pn_to_data_ext(rmm, EXT_CAN_RIICHI_PLAYER, discarding_player); //立直判断を行うプレイヤ
				rmm.change_koma_data_ext(EXT_RONED_TILE, koma_type); // 鳴き対象牌は暗槓を除き共通で使う

				result = true; //ツモを行わない
			}
		}
	}
	return result;
}

string yaku_to_string(Yaku_M yaku_id) {
	switch (yaku_id) {
		case Yaku_M::RIICHI:		return "立直";
		case Yaku_M::IPPATSU:		return "一発";
		case Yaku_M::MENZEN_TSUMO:	return "門前清自摸和";
		case Yaku_M::TANYAO:		return "断么九";
		case Yaku_M::PINFU:			return "平和";
		case Yaku_M::IIPEIKOU:		return "一盃口";
		case Yaku_M::RINSHAN_KAIHOU: return "嶺上開花";
		case Yaku_M::CHANKAN:		return "搶槓";
		case Yaku_M::HAITEI_RAOYUE: return "海底摸月";
		case Yaku_M::HOUTEI_RAOYUI: return "河底撈魚";
		case Yaku_M::TON:			return "東";//場風
		case Yaku_M::YAKUHAI:		return "役牌";//自風
		case Yaku_M::HAKU:			return "白";
		case Yaku_M::HATSU:			return "發";
		case Yaku_M::CHUN:			return "中";
		case Yaku_M::DORA:			return "ドラ";
		case Yaku_M::URA_DORA:		return "裏ドラ";
		case Yaku_M::SANSHOKU_DOUJUN: return "三色同順";
		case Yaku_M::IKKI_TSUUKAN:	return "一気通貫";
		case Yaku_M::HONCHANTAIYAO: return "混全帯么九";
		case Yaku_M::CHIITOITSU:	return "七対子";
		case Yaku_M::TOITOIHOU:		return "対々和";
		case Yaku_M::SANANKOU:		return "三暗刻";
		case Yaku_M::HONROUTOU:		return "混老頭";
		case Yaku_M::SANSHOKU_DOUKOU: return "三色同刻";
		case Yaku_M::SANKANTSU:		return "三槓子";
		case Yaku_M::SHOUSANGEN:	return "小三元";
		case Yaku_M::DOUBLE_RIICHI:	return "ダブル立直";
		case Yaku_M::HONISO: return "混一色";
		case Yaku_M::JUNCHANTAIYAO:	return "純全帯么九";
		case Yaku_M::RYANPEIKOU:	return "二盃口";
		case Yaku_M::CHINISO:		return "清一色";
		case Yaku_M::KOKUSHI_MUSOU: return "国士無双";
		case Yaku_M::SUUANKOU:		return "四暗刻";
		case Yaku_M::DAISANGEN:		return "大三元";
		case Yaku_M::TSUIISO:		return "字一色";
		case Yaku_M::SHOUSUUSHII:	return "小四喜";
		case Yaku_M::DAISUUSHII:	return "大四喜";
		case Yaku_M::RYUUIISO:		return "緑一色";
		case Yaku_M::CHINROUTOU:	return "清老頭";
		case Yaku_M::SUUKANTSU:		return "四槓子";
		case Yaku_M::CHUUREN_POUTOU: return "九蓮宝燈";
		case Yaku_M::TENHOU:		return "天和";
		case Yaku_M::CHIIHOU:		return "地和";
		case Yaku_M::NAGASHI_MANGAN: return "流し満貫";
		case Yaku_M::KOKUSHI_MUSOU13: return "国士無双十三面待ち";
		case Yaku_M::SUUANKOU_TANKI: return "四暗刻単騎";
		case Yaku_M::JUNSEI_CHUUREN_POUTOU: return "純正九蓮宝燈";
		default: return "Unknown";
	}
}

void RULES_and_MAKE_MOVE::print_koma_data_ext_mahjong(FILE* fp) {
	if ( exist_player(*this, EXT_HORA_PLAYER) ) {
		if (get_koma_data_ext(EXT_HORA_METHOD) == 1)
			fprintf(fp, "%dP ツモ和了\n", get_koma_data_ext(EXT_HORA_PLAYER));
		else if (get_koma_data_ext(EXT_HORA_METHOD) == 2)
			fprintf(fp, "%dP ロン和了\n", get_koma_data_ext(EXT_HORA_PLAYER));
		else
			fprintf(fp, "Error:%dP の和了方法が不明\n", get_koma_data_ext(EXT_HORA_PLAYER));
	}

	int scored_pn = _1P;

	if (exist_player(*this, EXT_CAN_TUMO_PLAYER)) {
		fprintf(fp, "ツモ可能なプレイヤ% dP\n", get_koma_data_ext(EXT_CAN_TUMO_PLAYER));
		scored_pn = get_pn_from_data_ext(*this, EXT_CAN_TUMO_PLAYER);
	}
	if ( exist_player(*this, EXT_CAN_RON_PLAYER_BIT) ) {
		fprintf(fp, "ロン可能なプレイヤ");
		for (int pn = _1P; pn < get_player_num(); ++pn) {
			if (is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), pn)) {
				fprintf(fp, " P%d", pn_to_disppn(pn));
				scored_pn = pn;
			}
		}
		fprintf(fp, ":ロン牌 P%d %s \n", get_koma_data_ext(EXT_RONED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
	}
	if ( exist_player(*this, EXT_CAN_RIICHI_PLAYER) ) {
		fprintf(fp, "立直可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_RIICHI_PLAYER));
		fprintf(fp, ":立直牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
	}
	if ( exist_player(*this, EXT_RIICHIED_PLAYER_BIT) ) {
		fprintf(fp, "立直中のプレイヤ ");
		for (int pn = _1P; pn < get_player_num(); ++pn) {
			if ( is_player_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT),pn) ) {
				fprintf(fp, " P%d", pn_to_disppn(pn));
				if ( is_player_sp_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), pn) )
					fprintf(fp, "!"); //一発フラグが立っている
				if (is_player_db_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), pn))
					fprintf(fp, "D"); //ダブルフラグが立っている
			}
		}
		fprintf(fp, "\n");
	}
	if (exist_player(*this, EXT_CAN_KAKAN_PLAYER) || exist_player(*this, EXT_KAKANED_PLAYER)) {
		if (exist_player(*this, EXT_CAN_KAKAN_PLAYER) && exist_player(*this, EXT_KAKANED_PLAYER)) {
			fprintf(fp, "加槓可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_KAKAN_PLAYER));
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_KAKANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else if (exist_player(*this, EXT_CAN_KAKAN_PLAYER)) {
			fprintf(fp, "加槓したプレイヤ P%d", get_koma_data_ext(EXT_CAN_KAKAN_PLAYER));
			fprintf(fp, ":対象牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else {
			fprintf(fp, "加槓しなかった");
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_KAKANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
	}
	if (exist_player(*this, EXT_CAN_ANKAN_PLAYER) || exist_player(*this, EXT_ANKANED_PLAYER)) {
		if (exist_player(*this, EXT_CAN_ANKAN_PLAYER) && exist_player(*this, EXT_ANKANED_PLAYER)) {
			fprintf(fp, "暗槓可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_ANKAN_PLAYER));
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_ANKANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_ANKANED_TILE))].c_str());
		}
		else if (exist_player(*this, EXT_CAN_ANKAN_PLAYER)) {
			fprintf(fp, "暗槓したプレイヤ P%d", get_koma_data_ext(EXT_CAN_ANKAN_PLAYER));
			fprintf(fp, ":対象牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_ANKANED_TILE))].c_str());
		}
		else {
			fprintf(fp, "暗槓しなかった");
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_ANKANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_ANKANED_TILE))].c_str());
		}
	}

	if ( exist_player(*this, EXT_CAN_KAN_PLAYER) || exist_player(*this, EXT_KANED_PLAYER) ) {
		if ( exist_player(*this, EXT_CAN_KAN_PLAYER) && exist_player(*this, EXT_KANED_PLAYER) ) {
			fprintf(fp, "カン可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_KAN_PLAYER));
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_KANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else if ( exist_player(*this, EXT_CAN_KAN_PLAYER) ) {
			fprintf(fp, "カンしたプレイヤ P%d", get_koma_data_ext(EXT_CAN_KAN_PLAYER));
			fprintf(fp, ":対象牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else {
			fprintf(fp, "カンしなかった");
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_KANED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
	}
	if (exist_player(*this, EXT_CAN_PON_PLAYER) || exist_player(*this, EXT_PONED_PLAYER) ) {
		if (exist_player(*this, EXT_CAN_PON_PLAYER) && exist_player(*this, EXT_PONED_PLAYER) ) {
			fprintf(fp, "ポン可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_PON_PLAYER));
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_PONED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else if (exist_player(*this, EXT_CAN_PON_PLAYER)) {
			fprintf(fp, "ポンしたプレイヤ P%d", get_koma_data_ext(EXT_CAN_PON_PLAYER));
			fprintf(fp, ":対象牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else {
			fprintf(fp, "ポンしなかった");
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_PONED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
	}
	if (exist_player(*this, EXT_CAN_CHI_PLAYER) || exist_player(*this, EXT_CHIED_PLAYER)) {
		if (exist_player(*this, EXT_CAN_CHI_PLAYER) && exist_player(*this, EXT_CHIED_PLAYER) ) {
			fprintf(fp, "チー可能なプレイヤ P%d", get_koma_data_ext(EXT_CAN_CHI_PLAYER));
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_CHIED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else if (exist_player(*this, EXT_CAN_CHI_PLAYER)) {
			fprintf(fp, "チーしたプレイヤ P%d", get_koma_data_ext(EXT_CAN_CHI_PLAYER));
			fprintf(fp, ":対象牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
		else {
			fprintf(fp, "チーしなかった");
			fprintf(fp, ":対象牌 P%d %s \n", get_koma_data_ext(EXT_CHIED_PLAYER), koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
		}
	}

	bool hora_flag = false;

	if (get_koma_data_ext(EXT_HORA_PLAYER) != 0) {
		hora_flag = true;
		scored_pn = get_pn_from_data_ext(*this, EXT_HORA_PLAYER);
	}

	if (get_koma_data_ext(EXT_SCORE) != 0) {
		fprintf(fp, "上がりそうなプレイヤの得点 %d点\n", get_koma_data_ext(EXT_SCORE));
		for (int yaku_id = (int)Yaku_M::RIICHI; yaku_id < (int)Yaku_M::TOTAL; ++yaku_id) {
			int value = (get_koma_data_ext(EXT_YAKU_RECORD1 + ym_param[yaku_id][YP_OFFSET]) >> ym_param[yaku_id][YP_BITPOS]) & ((1 << ym_param[yaku_id][YP_NUMBIT]) - 1);
			if (value != 0) {
				if (ym_param[yaku_id][2] == 1)
					fprintf(fp, "  %s %d翻\n", yaku_to_string(static_cast<Yaku_M>(yaku_id)).c_str(),
						ym_param[yaku_id][YP_NUMHAN] - (is_menzen(*this, scored_pn) ? 0 : ym_param[yaku_id][YP_C_DOWN]));
				else {
					if(hora_flag)
						fprintf(fp, "  %s %d翻x%d\n", yaku_to_string(static_cast<Yaku_M>(yaku_id)).c_str(), ym_param[yaku_id][YP_NUMHAN], value);
					else //ドラの得点は上がり判断には使わないので参考
						fprintf(fp, "  (%s %d翻x%d)\n", yaku_to_string(static_cast<Yaku_M>(yaku_id)).c_str(), ym_param[yaku_id][YP_NUMHAN], value);
				}
			}
		}
	}
	if (get_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON) != 0)
		fprintf(fp, "ロンするには点数が足りない %d 点\n", get_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON));
}


void RULES_and_MAKE_MOVE::state_board_mahjong(int sb_debug)
{
	/*
	int full_handed_player = -1;
	int point = -1;
	int pinhu = 0;
	int kokusi = 0;
	int titoitu = 0;
	int menzentumo = 0;
	int tenho = 1;
	int peko = 0;
	int tyanta = 0;
	int sansyokudojun = 0;
	int ikkitukan = 0;
	int haiteiraoyue = 0;
	int hoteiraoyui = 0;
	int sansyokudoko = 0;
	int sananko = 0;
	int suanko = 0;
	int toitoiho = 0;
	int fu_anko_yaotyu_count = 0;
	int fu_anko_tanyao_count = 0;
	int fu_minko_yaotyu_count = 0;
	int fu_minko_tanyao_count = 0;
	int janto = 0;
	int tumo_ron = 1;
	int yojohai[34];
	for (int i = 0; i < 34; i++)
		yojohai[i] = 0;
	*/
	int index = 0;
	//int index_doubleriti = 0;

	std::vector<int> mahjong_hai_list{
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN
	};
	if (sb_debug == 3) {//カン
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, IMAN, IMAN, RYANMAN, RYANMAN, RYANMAN, SANMAN, SANMAN, SANMAN, SUMAN, SUMAN, TON, NANN,
		SUMAN, ROSO, TISO, PASO, KYUSO, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN,
		SANMAN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, 
		PE, HAKU, HATSU, CHUN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, 
		UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, RYANMAN, SUMAN, 
		UMAN, ROMAN, SHA, PE, HAKU, HATSU, CHUN, KYUSO,
		UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, TIMAN, ROMAN, PAMAN, KYUMAN, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		PASO, TISO, KYUPIN, SHA, UMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, IMAN, PE, HAKU, HATSU, KYUPIN, CHUN
			});
	}
	else if (sb_debug == 11) {//ロンされる
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, RYANPIN, SANPIN,
		SUPIN, UPIN, ROPIN, TIPIN, PAPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO,RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN
			});
	}
	else if (sb_debug == 10) {//天和
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
	   IMAN, RYANMAN, RYANMAN, RYANMAN, RYANMAN, SANMAN, SUMAN, SUMAN, SUMAN, UMAN, ROMAN, PE, PE, TIMAN, PAMAN, KYUMAN, PE, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, 
	   PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
	   IMAN, SANMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, HAKU, HATSU, CHUN,
	   IMAN, SANMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, HAKU, HATSU, CHUN,
	   IMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, HAKU, HATSU, CHUN
			});
	}
	else if (sb_debug == 4) {//国士無双
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
	   IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO,
	   IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
	   IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
	   IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN
			});
	}
	else if (sb_debug == 5) {//地和
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
	   IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, IMAN, KYUMAN, IPIN, KYUPIN, ISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, RYANPIN, 
	   SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO,RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO,
	   IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
	   IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN, PASO
			});
	}
	else if (sb_debug == 1) {//立直
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,  RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
		SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO,   PASO, KYUSO, RYANMAN,CHUN,TISO,IMAN,KYUMAN, IPIN, TON,SUPIN,  NANN, SHA,PE, HAKU, IMAN, HATSU, CHUN
			});
	}
	else if (sb_debug == 2) {//立直2
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN,   RYANPIN,SANPIN,SUPIN,  
		IMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, RYANPIN,SANPIN, SUPIN, UPIN,
		UPIN, ROPIN,   TIPIN,  PAPIN, ISO,  RYANSO,SANSO, SUSO,  USO,    ROSO,   TISO,   PASO,  KYUSO, 
		TON,  NANN,    SHA,    PE,    TON,  NANN,  SHA,   PE,    TON,    NANN,   SHA,    PE,    HAKU, 
		HATSU,HAKU,    HATSU,  CHUN,  HAKU, HATSU, CHUN,  ROPIN, TIPIN,  PAPIN,  KYUPIN, ISO,   RYANSO, SANSO, 
		SUSO, USO, ROSO, TISO, PASO, KYUSO, 		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,  RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
		SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO,   PASO, KYUSO, RYANMAN,CHUN,TISO,IMAN,KYUMAN, IPIN, TON,HAKU, IPIN, SUPIN,  NANN, SHA,PE, IMAN, HATSU, CHUN
			});
	}
	else if (sb_debug == 7) {//七対子、混老頭
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, CHUN, KYUMAN, KYUMAN, IPIN, IPIN, KYUPIN, KYUPIN, ISO, ISO, RYANMAN, KYUSO,KYUSO, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, TON, NANN, SHA, PE, HAKU, HATSU, IMAN,RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		RYANMAN, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, SUMAN, UMAN, RYANPIN, SANPIN, UPIN, ROPIN, TIPIN, PAPIN, PAMAN, KYUMAN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, SUPIN, TON, NANN, SHA, PE, HAKU, HATSU,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,  RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, TIMAN, IPIN, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, SANPIN,
		SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, SANMAN, ROMAN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO,   PASO, KYUSO, TON,CHUN,TISO,IMAN,KYUMAN, IPIN, RYANPIN,SUPIN,  NANN, SHA,PE, HAKU, IMAN, HATSU, CHUN
			});
	}
	else if (sb_debug == 8) {//役牌、混一色、小三元、対々和、四暗刻
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		RYANMAN, RYANMAN, RYANMAN, TON, TON, TON, HAKU, HAKU, HAKU, HATSU, HATSU, HATSU,CHUN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, ROMAN, NANN, SHA, PE, HAKU, IPIN, CHUN,RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, KYUMAN, RYANPIN, SUPIN,
		IMAN, IMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,UMAN, NANN, SHA, PE, PAMAN, HATSU,
		SANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,  RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
		SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO,   PASO, KYUSO, RYANMAN,CHUN,TISO,IMAN,KYUMAN, IPIN, SUMAN,SUPIN,  NANN, SHA,PE, TIMAN, CHUN,IMAN, SANPIN
			});
	}
	else if (sb_debug == 9) {//二盃口、混全帯么九
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, RYANMAN, SANMAN, IMAN, RYANMAN, SANMAN, NANN, SANPIN, IPIN, IPIN, RYANPIN, SANPIN,RYANPIN, SANPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, SANPIN, PAMAN, SHA, PE, HAKU, HATSU, CHUN,RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		SUMAN, UMAN, ROMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, KYUMAN, SUPIN, UPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, TIMAN, SHA, PE, HAKU, HATSU,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN,  RYANPIN, TON,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
		SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, IMAN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO,   PASO, KYUSO, RYANMAN,CHUN,TISO,IMAN,KYUMAN, IPIN, TON,SUPIN,  NANN, SHA,PE, HAKU, NANN, HATSU, CHUN
			});
	}
	else {
		mahjong_hai_list.clear();
		mahjong_hai_list.assign({
		IMAN, IMAN, PAMAN,RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, KYUMAN, KYUMAN, IPIN, RYANPIN, SANPIN,TIPIN, PAPIN, SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE, HAKU, HATSU, CHUN,
		RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, IPIN, RYANPIN, SANPIN,SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, TON, NANN, SHA, PE,IMAN,  HATSU,IMAN,  CHUN, HAKU
			});

		random_device get_rand_dev;
		mt19937_64 get_rand_mt(get_rand_dev());
		shuffle(mahjong_hai_list.begin(), mahjong_hai_list.end(), get_rand_mt);
	}

	hora_min_score = 1;
	tiles_max = TILES_MAX_MJ;
	initial_hand_tiles = INITIAL_HAND_TILES_MJ;

	//配牌
	if (sb_debug != SD_SETBD) {
		clear_koma_data_ext();
		for (int i = 0; i < EXT_TOTAL; i++)
			set_koma_data_ext(0);//今後はchange_koma_data_extを扱うため一旦、全てに0を入れている
		//for (int i = EXT_RITI_TIMING_KAWA_1P; i <= EXT_RITI_TIMING_KAWA_2P; i++)
		//	change_koma_data_ext(i, -1);

		for (int player = _1P; player < get_player_num(); player++) {
			for (int i = 0; i < initial_hand_tiles; i++)
				add_koma_data(mahjong_hai_list[index++], player);
		}
		for (int i = 0; i < WANPAI_TILES - DORA_INIT_TILES; i++)
			add_koma_data(mahjong_hai_list[index++], WANPAI);
		add_koma_data(mahjong_hai_list[index++], DORA);
		for (int i = 0; i < tiles_max - (get_player_num() * initial_hand_tiles + WANPAI_TILES); i++)
			add_koma_data(mahjong_hai_list[index++], YAMA);
	}
	else
	{ //配牌しない
		for (int i = (int)get_koma_data_ext_size(); i < EXT_TOTAL; i++)
			set_koma_data_ext(0);//今後はchange_koma_data_extを扱うため一旦、全てに0を入れている
		//for (int i = EXT_RITI_TIMING_KAWA_1P; i <= EXT_RITI_TIMING_KAWA_2P; i++a)
		//	change_koma_data_ext(i, -1);
		check_haipai_mj(*this);

		// 副露がある場合は適当なArrnge情報を付与 ※現状は初期にカンがある場合は想定外
		for (int pn = _1P; pn < get_player_num(); ++pn) {
			for (int idx = 0; idx < get_koma_data_size(furo_player_name(pn)); idx+=3) {
				if (get_koma_data(furo_player_name(pn), idx) == get_koma_data(furo_player_name(pn), idx + 1)) {
					if ((idx + 3) < get_koma_data_size(furo_player_name(pn))){					
						if(get_koma_data(furo_player_name(pn), idx) == get_koma_data(furo_player_name(pn), idx + 3)) {
							set_koma_data(furo_player_name(pn), idx, set_furo(get_koma_data(furo_player_name(pn), idx), CallingState::ANKAN, ArrangeState::FACE_DOWN));
							set_koma_data(furo_player_name(pn), idx + 3, set_furo(get_koma_data(furo_player_name(pn), idx), CallingState::NONE, ArrangeState::FACE_DOWN));
							idx++;
						}
						else {
							set_koma_data(furo_player_name(pn), idx, set_furo(get_koma_data(furo_player_name(pn), idx), CallingState::PON, ArrangeState::LANDSCAPE));
						}
					}
					else
						set_koma_data(furo_player_name(pn), idx, set_furo(get_koma_data(furo_player_name(pn), idx), CallingState::PON, ArrangeState::LANDSCAPE));
				}
				else
					set_koma_data(furo_player_name(pn), idx, set_furo(get_koma_data(furo_player_name(pn), idx), CallingState::CHI, ArrangeState::LANDSCAPE));
			}
		}

	}

	if (get_koma_data_size(first_move_player_name) != initial_hand_tiles + 1) // 先手プレイヤがすでにツモ済みの場合は理牌・ツモは行わない arena モードを想定
	{
		//理牌
		for (int i = _1P; i < get_player_num(); i++)sort_koma_type(i);

		//先手プレイヤのツモ
		DrawTile(*this, first_move_player_name);
	}
}

int get_furo_size(RULES_and_MAKE_MOVE& rmm, int player) { //カンの場合は3枚扱いで副露の牌数を返す

	int result = 0;

	if (rmm.game_select == GM_SUZUMEJONG) //すずめ雀に鳴きはない　存在しないプレイヤのアクセスを防ぐ狙いもある
		return result;

	for (int idx = 0; idx < rmm.get_koma_data_size(furo_player_name(player)); ++idx) {
		if( get_furo_calling_state(rmm.get_koma_data(furo_player_name(player), idx)) != (int)CallingState::NONE )
			result += 3;
	}

	/*
	//カンを実装するまでの暫定チェック用
	if ( result != rmm.get_koma_data_size(furo_player_name(player)) ) {
		fprintf(stderr,"Error: Arrange不足(%d %d)\n", result, rmm.get_koma_data_size(furo_player_name(player)));
		exit(0);
	}
	*/

	return result;
}


std::string RULES_and_MAKE_MOVE::mahjong_public_observation(int observer)
{
	if (game_select != GM_MAHJONG || get_player_num() != 4 || observer < 0 || observer >= 4
		|| ed.is_end() || get_koma_data_size(DORA) == 0) {
		return {};
	}

	// Read only the visible sizes of other hands, and only the observer's tile types.
	std::ostringstream out;
	auto tiles = [&](int zone) {
		out << '[';
		for (int i = 0; i < get_koma_data_size(zone); ++i) {
			if (i) out << ',';
			out << get_furo_koma_type(get_koma_type(zone, i));
		}
		out << ']';
	};
	out << "{\"schema\":\"pifw-mahjong-observation-v2\",\"observer\":" << observer << ",\"own_hand\":";
	tiles(observer);
	out << ",\"rivers\":[";
	for (int seat = 0; seat < 4; ++seat) {
		if (seat) out << ',';
		tiles(kawa_player_name(seat));
	}
	out << "],\"meld_tiles\":[";
	for (int seat = 0; seat < 4; ++seat) {
		if (seat) out << ',';
		tiles(furo_player_name(seat));
	}
	out << "],\"meld_counts\":[";
	for (int seat = 0; seat < 4; ++seat) {
		if (seat) out << ',';
		out << get_furo_size(*this, seat) / 3;
	}
	out << "],\"concealed_sizes\":[";
	for (int seat = 0; seat < 4; ++seat) {
		if (seat) out << ',';
		out << get_koma_data_size(seat);
	}
	out << "],\"riichi\":[";
	const int declared = get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT);
	for (int seat = 0; seat < 4; ++seat) {
		if (seat) out << ',';
		out << (is_player_bit(declared, seat) ? 1 : 0);
	}
	out << "],\"dora_indicators\":";
	tiles(DORA);
	out << '}';
	return out.str();
}

#define OMT_UP1 1
#define OMT_UP2 2
#define OMT_DOWN1 -1
#define OMT_DOWN2 -2

bool check_same_supai_type(int anchor_koma_type, int check_koma_type) {
	if (!is_supai(check_koma_type))
		return false;
	else if(get_supai_type(anchor_koma_type) != get_supai_type(check_koma_type))
		return false;
	return true;
}

int shuntu_type(RULES_and_MAKE_MOVE& rmm, TE& mov) { //0:順子ができない 1～4 のOMT_XXX はkoma_type基準
	// koma_type を player が持っていることが前提(非合法手チェックではじけるはず)
	if (!is_supai(mov.get_koma_type()))
		return 0;
	if ( !check_same_supai_type(mov.get_koma_type(), rmm.get_koma_data_ext(EXT_RONED_TILE) ) ) // 数牌の種類違い
		return 0;
	int diff = mov.get_koma_type() - rmm.get_koma_data_ext(EXT_RONED_TILE);
	switch (diff) {
		case -2:
			if ( (rmm.count_koma_type(mov.get_koma_type() + 1, mov.get_player_name()) > 0) && check_same_supai_type(mov.get_koma_type(), mov.get_koma_type() + 1) ) 
				return OMT_UP1;
			else return 0;
			break;
		case -1:
			if ( (rmm.count_koma_type(mov.get_koma_type() + 2, mov.get_player_name()) > 0) && check_same_supai_type(mov.get_koma_type(), mov.get_koma_type() + 2) )
				return OMT_UP2;
			else return 0;
			break;
		case 1:
			if ( (rmm.count_koma_type(mov.get_koma_type() - 2, mov.get_player_name()) > 0) && check_same_supai_type(mov.get_koma_type(), mov.get_koma_type() - 2) )
				return OMT_DOWN2;
			else return 0;
			break;
		case 2:
			if ( (rmm.count_koma_type(mov.get_koma_type() - 1, mov.get_player_name()) > 0) && check_same_supai_type(mov.get_koma_type(), mov.get_koma_type() - 1) )
				return OMT_DOWN1;
			else return 0;
			break;
		default:
			return 0;
			break;
	}
	return 0;
}

CallingState get_calling_state(RULES_and_MAKE_MOVE& rmm) { //(注：Mahjongのみで使用可能)
	if (rmm.game_select != GM_MAHJONG) {
		fprintf(stderr, "Error: 麻雀以外での get_calling_state()呼び出し禁止\n");
		return CallingState::NONE;
	}
	else if (exist_player(rmm, EXT_CAN_TUMO_PLAYER))
		return CallingState::TUMO;
	else if (exist_player(rmm, EXT_CAN_RIICHI_PLAYER))
		return CallingState::RIICHI;
	else if (exist_player(rmm, EXT_RONED_PLAYER) && exist_player(rmm, EXT_CAN_RON_PLAYER_BIT) )
		return CallingState::RON;
	else if (exist_player(rmm, EXT_KANED_PLAYER) && exist_player(rmm, EXT_CAN_KAN_PLAYER) )
		return CallingState::KAN;
	else if (exist_player(rmm, EXT_PONED_PLAYER) && exist_player(rmm, EXT_CAN_PON_PLAYER) )
		return CallingState::PON;
	else if (exist_player(rmm, EXT_CHIED_PLAYER) && exist_player(rmm, EXT_CAN_CHI_PLAYER) )
		return CallingState::CHI;
	else if (exist_player(rmm, EXT_KAKANED_PLAYER) && exist_player(rmm, EXT_CAN_KAKAN_PLAYER))
		return CallingState::KAKAN;
	else if (exist_player(rmm, EXT_ANKANED_PLAYER) && exist_player(rmm, EXT_CAN_ANKAN_PLAYER))
		return CallingState::ANKAN;
	else
		return CallingState::NONE;
}

bool is_not_calling(RULES_and_MAKE_MOVE& rmm) { //判断後あるいは鳴き処理がなければ true (注：Mahjongのみで使用可能)
	if (rmm.game_select != GM_MAHJONG) {
		fprintf(stderr, "Error: 麻雀以外での is_not_calling()呼び出し禁止\n");
		return true;
	}
	else if (get_calling_state(rmm) == CallingState::NONE)
		return true;
	else
		return false;
}


// pass の取り扱い
//   ツモ・ロン　　　　　の場合は pass -> Yes   手牌 -> No (ロンの場合は実際には捨てない)
//   立直・ポン・チー・カの場合は pass -> No    手牌 -> Yes (立直の場合は実際には捨てない)
//   このような仕様にしているのは捨て牌が発生するのが　ツモは No 　ポン・チー・カンは Yes の場合であるため。
//   あとの2つは、上がり->pass がYes  という基準で統一

bool RULES_and_MAKE_MOVE::legal_comjong(TE mov, bool uw_flag)
{
#if PRINT_ILlegal
	illegal_id = 0;
#endif

	if (game_select == GM_MAHJONG) { // ロン以外の鳴きに関する非合法手は GM を限定する
		//fprintf(stderr, "DEBUG %d\n", get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT));

		switch (get_calling_state(*this)) {
		case::CallingState::TUMO:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles + 1) {
#if PRINT_ILlegal
				illegal_id = 21;
#endif
				return false; // ツモ時は副露込みで手牌14
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_TUMO_PLAYER) )  {
#if PRINT_ILlegal
				illegal_id = 31; //ツモできるプレイヤ以外がツモ判断した
#endif
				return false;
			}
			break; // ツモは psss or 手牌ならOK
		case::CallingState::RIICHI:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 22; // 立直時は副露込みで手牌13
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_RIICHI_PLAYER) ) {
#if PRINT_ILlegal
				illegal_id = 32; //立直できるプレイヤ以外が立直判断した
#endif
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			break; // 立直は手牌ならOK
		case::CallingState::RON:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 23;
#endif
				return false; // ロン時は副露込みで手牌13
			}
			else if ( !is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name()) ) {
#if PRINT_ILlegal
				illegal_id = 33; //ロンできるプレイヤ以外がロン判断した
#endif
				return false;
			}
			break; // ロンは psss or 手牌ならOK
		case::CallingState::KAN:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 24; // カン(可否の選択)時は副露込みで手牌13
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_KAN_PLAYER) ) {
#if PRINT_ILlegal
				illegal_id = 34; //カンできるプレイヤ以外が判断した
#endif
				return false;
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			else if (mov.get_koma_type() != get_koma_data_ext(EXT_RONED_TILE)) {
#if PRINT_ILlegal
				illegal_id = 14; //カンの場合はカン対象牌を選ぶ必要がある(持っているはず)
#endif
				return false;

			}
			break;
		case::CallingState::PON:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 25; // ポン(可否の選択)時は副露込みで手牌13
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_PON_PLAYER) ) {
#if PRINT_ILlegal
				illegal_id = 35; //ポンできるプレイヤ以外が判断した
#endif
				return false;
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			else if (mov.get_koma_type() != get_koma_data_ext(EXT_RONED_TILE)) {
#if PRINT_ILlegal
				illegal_id = 15; //ポンの場合はポン対象牌を選ぶ必要がある(持っているはず)
#endif
				return false;

			}
			break;

		case::CallingState::CHI:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 26; // チー(可否の選択)時は副露込みで手牌13
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_CHI_PLAYER) ) {
#if PRINT_ILlegal
				illegal_id = 36; //チーできるプレイヤ以外が判断した
#endif
				return false;
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			else if (shuntu_type(*this, mov) == 0) {
#if PRINT_ILlegal
				illegal_id = 16; //チーの場合はチー対象牌も含めて副露となる順子を構成できる必要がある
#endif
				return false;

			}
			break;

		case::CallingState::KAKAN:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles+1) {
#if PRINT_ILlegal
				illegal_id = 27; // 加槓(可否の選択)時は副露込みで手牌14
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_KAKAN_PLAYER)) {
#if PRINT_ILlegal
				illegal_id = 37; //加槓できるプレイヤ以外が判断した
#endif
				return false;
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			else if (mov.get_koma_type() != get_koma_data_ext(EXT_RONED_TILE)) {
#if PRINT_ILlegal
				illegal_id = 17; //加槓の場合は加槓対象牌を選ぶ必要がある(持っているはず)
#endif
				return false;

			}
			break;

		case::CallingState::ANKAN:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles + 1) {
#if PRINT_ILlegal
				illegal_id = 28; // 暗槓(可否の選択)時は副露込みで手牌14
#endif
				return false;
			}
			else if (mov.get_player_name() != get_pn_from_data_ext(*this, EXT_CAN_ANKAN_PLAYER)) {
#if PRINT_ILlegal
				illegal_id = 38; //暗槓できるプレイヤ以外が判断した
#endif
				return false;
			}
			else if (mov.is_pass()) //上がり以外のパスはここでreturn
				return true;
			else if (mov.get_koma_type() != get_koma_data_ext(EXT_ANKANED_TILE)) {
#if PRINT_ILlegal
				illegal_id = 18; //暗槓の場合は暗槓対象牌を選ぶ必要がある(持っているはず)
#endif
				return false;

			}
			break;

		default:
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles+1) {
#if PRINT_ILlegal
				illegal_id = 29; // 通常時は副露込みで手牌14
#endif
				return false;
			}
			break;
		}

		if (is_player_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), mov.get_player_name())) {
			if (get_koma_data_ext(EXT_CAN_TUMO_PLAYER) != pn_to_disppn(mov.get_player_name()) &&				
				!is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name()) &&
			   (mov.get_koma_type() != get_koma_data(mov.get_player_name(), get_koma_data_size(mov.get_player_name()) - 1))) {
#if PRINT_ILlegal
				illegal_id = 30; // 立直中はロン選択時以外は捨て切りのみ
#endif
				return false;
			}
		}
	}

	if (get_koma_data_ext(EXT_CAN_RIICHI_PLAYER) != pn_to_disppn(mov.get_player_name())) {
		if (exist_player(*this, EXT_CAN_RON_PLAYER_BIT)) { //ロン処理に関する非合法手
			if (!is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name())) {
#if PRINT_ILlegal
				illegal_id = 1; //(立直選択以外で)ロン対象でないのにロン処理が回ってきている
#endif
				return false;
			}
			else {
				// ロン対象ならパスが合法手
				if (mov.is_pass())
					return true;
			} //ロンしない場合は手牌ならOK
		}
	}

	// 上がれる形のときはパスが合法手(ツモ) そうでなければ非合法手
	if (mov.is_pass())
	{
		if (get_koma_data_ext(EXT_SCORE) >= hora_min_score) {
			return true;
		}
		else {
#if PRINT_ILlegal
			illegal_id = 4;
#endif
			return false;
		}
	}

	//指定された牌を持っていない
	if (count_koma_type(mov.get_koma_type(), mov.get_player_name()) == 0) {
#if PRINT_ILlegal
		illegal_id = 3;
#endif
		return false;
	}

	//小牌(すずめ雀)
	if (game_select == GM_SUZUMEJONG) {
		if (is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name())) {
			if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles) {
#if PRINT_ILlegal
				illegal_id = 6;
#endif
				return false;
			}
		}
		else if (get_koma_data_size(mov.get_player_name()) + get_furo_size(*this, mov.get_player_name()) != initial_hand_tiles + 1) {
#if PRINT_ILlegal
			illegal_id = 7;
#endif
			return false;
		}
	}

	return true;
}

/*
// ロンに関する処理
1. ckeck_calling() でロンチェック(ロン可能なら EXT_CAN_RON_PLAYER_BIT / EXT_RONED_PLAYER をセット)
2. next player は EXT_CAN_RON_PLAYER_BIT から順番に選ばれる
3. EXT_CAN_RON_PLAYER_BIT は pass(あがり) と ロン対象のコマを捨てるの 2択以外は 非合法手
4a. あがりの場合は再度役と得点計算(before)
4b. EXT_CAN_RON_PLAYER_BIT を解除(before)
5.  EXT_CAN_RON_PLAYER_BIT が0になったら before の冒頭で EXT_RONED_PLAYER を解除
*/


bool RULES_and_MAKE_MOVE::put_TE_before_process_comjong(TE mov)		//問題なければtrueを返す
{
	if (mov.is_pass()) // pass に関する処理は before で行う
	{
#if DEBUG_MAHJONG
		fprintf(stderr, "PTB pass: CS=%d\n", get_calling_state(*this));
#endif
		if (game_select == GM_MAHJONG) { // ロン以外の鳴きに関する処理は GM を限定する

			switch(get_calling_state(*this)) {
			case::CallingState::TUMO: //ツモ
				//ツモした場合処理は下で行う
				break;
			case::CallingState::RIICHI: //立直しない ツモを除く他の鳴き処理より優先度上(ツモは鳴き処理がない場合にしか発生しない)
				change_koma_data_ext(EXT_CAN_RIICHI_PLAYER, 0);
				if (is_not_calling(*this)) {
					change_koma_data_ext(EXT_RONED_TILE, 0);
					DrawTile(*this, get_next_player_comjong(mov.get_player_name()));
				}
				return true;
				break;
			case::CallingState::RON: //RONする
				//ロンした場合はここでは麻雀固有のフラグだけ解除(ロン処理は下で行う)
				change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
				change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
				break;
			case::CallingState::KAN: //カンしない
				change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);
				if (is_not_calling(*this)) {
					DrawTile(*this, get_next_player_comjong(get_pn_from_data_ext(*this, EXT_KANED_PLAYER)) );
				}
				return true;
				break;
			case::CallingState::PON: //ポンしない
				change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
				if (is_not_calling(*this)) {
					DrawTile(*this, get_next_player_comjong(get_pn_from_data_ext(*this, EXT_PONED_PLAYER)) );
				}
				return true;
				break;
			case::CallingState::CHI: //チーしない
				change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
				if (is_not_calling(*this)) {
					DrawTile(*this, get_next_player_comjong(get_pn_from_data_ext(*this, EXT_CHIED_PLAYER)) );
				}
				return true;
				break;
			case::CallingState::KAKAN: //加槓しない
				change_koma_data_ext(EXT_CAN_KAKAN_PLAYER, 0);
				//if (is_not_calling(*this)) {
				//	DrawTile(*this, get_next_player_comjong(get_pn_from_data_ext(*this, EXT_KAKANED_PLAYER)));
				//}
				return true;
				break;
			case::CallingState::ANKAN: //暗槓しない
				change_koma_data_ext(EXT_CAN_ANKAN_PLAYER, 0);
				//if (is_not_calling(*this)) {
				//	DrawTile(*this, get_next_player_comjong(get_pn_from_data_ext(*this, EXT_ANKANED_PLAYER)));
				//}
				return true;
				break;
			default:
				fprintf(stderr, "ERROR:鳴き状態でないのにpassが選択された");
				break;
			}
		}

		if ( !exist_player(*this, EXT_CAN_RON_PLAYER_BIT) ) // ロンしない場合のロンフラグ解除はここでやっておく
		{
			// ロンに関するフラグ解除
			change_koma_data_ext(EXT_RONED_PLAYER, 0);
			change_koma_data_ext(EXT_RONED_TILE, 0);
		}

		change_koma_data_ext(EXT_HORA_PLAYER, pn_to_disppn(mov.get_player_name()) );
		if ( is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name()) ) {
			del_koma_data(get_koma_data_ext(EXT_RONED_TILE), kawa_player_name(disppn_to_pn(get_koma_data_ext(EXT_RONED_PLAYER))));
			add_koma_data(get_koma_data_ext(EXT_RONED_TILE), mov.get_player_name());
			int score;
			if (!full_handed(*this, mov.get_player_name(), get_koma_data_ext(EXT_RONED_TILE), score, false)) { // 得点計算はEXT_RONED_PLAYER 解除前に行う・ロン上がりでの判定
				fprintf(stderr, "Error: 和了れる形ではないのにロンしました(%dP )\n", pn_to_disppn(mov.get_player_name()));
				exit(1);
			}
			change_koma_data_ext(EXT_SCORE, score);
			change_koma_data_ext(EXT_HORA_METHOD, 2);
		}
		else
		{
			change_koma_data_ext(EXT_HORA_METHOD, 1);
		}

		int final_score = get_koma_data_ext(EXT_SCORE);
		final_score += (get_koma_data_ext(EXT_YAKU_RECORD1 + ym_param[(int)Yaku_M::DORA][YP_OFFSET]) >> ym_param[(int)Yaku_M::DORA][YP_BITPOS]) & ((1 << ym_param[(int)Yaku_M::DORA][YP_NUMBIT]) - 1);
		final_score += (get_koma_data_ext(EXT_YAKU_RECORD1 + ym_param[(int)Yaku_M::URA_DORA][YP_OFFSET]) >> ym_param[(int)Yaku_M::URA_DORA][YP_BITPOS]) & ((1 << ym_param[(int)Yaku_M::URA_DORA][YP_NUMBIT]) - 1);
		if (final_score >= YAKUMAN_SCORE && game_select == GM_MAHJONG)
			final_score = YAKUMAN_SCORE;
		change_koma_data_ext(EXT_SCORE, final_score);

		/* 必須ではないが print_koma_ext の見栄え上和了したのでフラグ解除 */
		change_koma_data_ext(EXT_CAN_RON_PLAYER_BIT, 0);
		change_koma_data_ext(EXT_CAN_TUMO_PLAYER, 0);
		if (game_select == GM_MAHJONG) { // ロン以外の鳴きに関する処理は GM を限定する
			change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);
			change_koma_data_ext(EXT_KANED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
			change_koma_data_ext(EXT_PONED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_KAKAN_PLAYER, 0);
			change_koma_data_ext(EXT_KAKANED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_ANKAN_PLAYER, 0);
			change_koma_data_ext(EXT_ANKANED_PLAYER, 0);
		}

		return true;
	}

#if DEBUG_MAHJONG
	fprintf(stderr, "PTB: CS=%d\n", get_calling_state(*this));
#endif

	// 鳴き処理が変わるようなフラグ変更はNG
	// 鳴き処理が終わったフラグの解除 （next_player が途中で変化しないようこのタイミングで XXED_PLAYER のフラグは解除）

	if ( !exist_player(*this, EXT_CAN_RON_PLAYER_BIT)  )
	{
		// ロンに関するフラグ解除
		change_koma_data_ext(EXT_RONED_PLAYER, 0);
		if (game_select == GM_SUZUMEJONG) {		// すずめ雀は鳴き処理はロンのみ
			change_koma_data_ext(EXT_RONED_TILE, 0);
		}
	}

	if (game_select == GM_MAHJONG) { // ロン以外の鳴きに関する処理は GM を限定する

		// どちらかが解除されていればフラグ解除
		if (!exist_player(*this, EXT_CAN_KAN_PLAYER) || !exist_player(*this, EXT_KANED_PLAYER)) {
			// カンに関するフラグ解除
			change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);
			change_koma_data_ext(EXT_KANED_PLAYER, 0);
		}
		if (!exist_player(*this, EXT_CAN_PON_PLAYER) || !exist_player(*this, EXT_PONED_PLAYER)) {
			// ポンに関するフラグ解除
			change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
			change_koma_data_ext(EXT_PONED_PLAYER, 0);
		}
		if (!exist_player(*this, EXT_CAN_CHI_PLAYER) || !exist_player(*this, EXT_CHIED_PLAYER)) {
			// チーに関するフラグ解除
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
		}

		if (!exist_player(*this, EXT_CAN_KAKAN_PLAYER)) {
			// 加槓しなかった場合のみフラグ解除
			change_koma_data_ext(EXT_KAKANED_PLAYER, 0);
		}
		if (!exist_player(*this, EXT_CAN_ANKAN_PLAYER) || !exist_player(*this, EXT_ANKANED_PLAYER)) {
			// 暗槓に関するフラグ解除
			change_koma_data_ext(EXT_CAN_ANKAN_PLAYER, 0);
			change_koma_data_ext(EXT_ANKANED_PLAYER, 0);
			change_koma_data_ext(EXT_ANKANED_TILE, 0);
		}


		if (!exist_player(*this, EXT_CAN_RON_PLAYER_BIT)) {
			if (!exist_player(*this, EXT_KAKANED_PLAYER)) {
				// 加槓した場合のフラグ解除はロン処理が終わってから
				change_koma_data_ext(EXT_CAN_KAKAN_PLAYER, 0);
			}
		}

	}

	change_koma_data_ext(EXT_CAN_TUMO_PLAYER, 0);

	if (mov.get_player_name() == _1P) {
		change_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON, 0);
	}
	return true;
}

bool RULES_and_MAKE_MOVE::put_TE_after_process_comjong(TE mov)		//問題なければtrueを返す
{
	change_koma_data_ext(EXT_SCORE, 0); //上がりでない場合得点をリセット

	//麻雀特有の鳴きの処理
	if (game_select == GM_MAHJONG) {
#if DEBUG_MAHJONG
		fprintf(stderr, "PTA: CS=%d\n", get_calling_state(*this));
#endif
		bool arrange_flag = false; //暗槓を除きアレンジする牌は1つ

		switch (get_calling_state(*this)) {
		case::CallingState::TUMO: //ツモしない場合は通常処理を下で行う
			break;
		case::CallingState::RIICHI: //立直する場合
			change_koma_data_ext(EXT_RIICHIED_PLAYER_BIT, set_player_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), mov.get_player_name()));
			change_koma_data_ext(EXT_RIICHIED_PLAYER_BIT, set_player_sp_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), mov.get_player_name())); //一発用フラグ
			if(get_koma_data_size(kawa_player_name(mov.get_player_name())) == 1) //最初の捨て牌
				change_koma_data_ext(EXT_RIICHIED_PLAYER_BIT, set_player_db_bit(get_koma_data_ext(EXT_RIICHIED_PLAYER_BIT), mov.get_player_name())); //ダブル立直
			change_koma_data_ext(EXT_CAN_RIICHI_PLAYER, 0);
			if (is_not_calling(*this)) {
				change_koma_data_ext(EXT_RONED_TILE, 0);
				DrawTile(*this, get_next_player_comjong(mov.get_player_name()));
			}
			return true;
			break;
		case::CallingState::RON: //ロンしない場合は通常処理を下で行う
			break;
		case::CallingState::KAN: //KANする場合
			if (shimocha(*this, mov.get_player_name()) == get_pn_from_data_ext(*this, EXT_KANED_PLAYER) && !arrange_flag) {
				add_koma_data(set_furo(get_koma_data_ext(EXT_RONED_TILE), CallingState::KAN, ArrangeState::LANDSCAPE), furo_player_name(mov.get_player_name()));
				arrange_flag = true;
			}
			else {
				add_koma_data(get_koma_data_ext(EXT_RONED_TILE), furo_player_name(mov.get_player_name()));
			}
			del_koma_data(get_koma_data_ext(EXT_RONED_TILE), kawa_player_name(get_pn_from_data_ext(*this, EXT_KANED_PLAYER)));
			for (int i = 1; i < LEN_KAN; ++i) {
				if ((kamicha(*this, mov.get_player_name()) == get_pn_from_data_ext(*this, EXT_KANED_PLAYER) && i == 3 && !arrange_flag) ||
					(kamicha(*this, mov.get_player_name()) != get_pn_from_data_ext(*this, EXT_KANED_PLAYER) && i == 1 && !arrange_flag))
				{
					add_koma_data(set_furo(get_koma_data_ext(EXT_RONED_TILE), CallingState::KAN, ArrangeState::LANDSCAPE), furo_player_name(mov.get_player_name()));
					arrange_flag = true;
				}
				else {
					add_koma_data(get_koma_data_ext(EXT_RONED_TILE), furo_player_name(mov.get_player_name()));
				}
				if (!del_koma_data(get_koma_data_ext(EXT_RONED_TILE), mov.get_player_name()))
					fprintf(stderr, "Error: カンした時に手元にない牌を副露した\n");
			}
			//change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);// カンしたあと next_player = player にするためここではCANフラグ解除しない
			change_koma_data_ext(EXT_KANED_PLAYER, 0);
			change_koma_data_ext(EXT_PONED_PLAYER, 0); //カンしたらポン・チーは解除
			change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);			
			if(exist_player(*this, EXT_RIICHIED_PLAYER_BIT)){ //一発フラグ解除
				clear_ippatsu(*this);
			}
			DrawTile(*this, mov.get_player_name(), true); //カンの場合は嶺上牌をツモる
			return true;
			break;
		case::CallingState::PON: //ポンする場合
			if ( shimocha(*this, mov.get_player_name()) == get_pn_from_data_ext(*this, EXT_PONED_PLAYER) && !arrange_flag ) {
				add_koma_data(set_furo(get_koma_data_ext(EXT_RONED_TILE), CallingState::PON, ArrangeState::LANDSCAPE), furo_player_name(mov.get_player_name()));
				arrange_flag = true;
			}
			else {
				add_koma_data(get_koma_data_ext(EXT_RONED_TILE), furo_player_name(mov.get_player_name()));
			}
			del_koma_data(get_koma_data_ext(EXT_RONED_TILE), kawa_player_name(get_pn_from_data_ext(*this, EXT_PONED_PLAYER)));
			for (int i = 1; i < LEN_KOTSU; ++i) {
				if ( (kamicha(*this, mov.get_player_name()) == get_pn_from_data_ext(*this, EXT_PONED_PLAYER) && i == 2 && !arrange_flag) ||
					 (kamicha(*this, mov.get_player_name()) != get_pn_from_data_ext(*this, EXT_PONED_PLAYER) && i == 1 && !arrange_flag))
				{
					add_koma_data(set_furo(get_koma_data_ext(EXT_RONED_TILE), CallingState::PON, ArrangeState::LANDSCAPE), furo_player_name(mov.get_player_name()));
					arrange_flag = true;
				}
				else {
					add_koma_data(get_koma_data_ext(EXT_RONED_TILE), furo_player_name(mov.get_player_name()));
				}
				if (!del_koma_data(get_koma_data_ext(EXT_RONED_TILE), mov.get_player_name()))
					fprintf(stderr, "Error: ポンした時に手元にない牌を副露した\n");
			}
			//change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);// ポンしたあと next_player = player にするためここではCANフラグ解除しない
			change_koma_data_ext(EXT_PONED_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0); //ポンしたらチーは解除
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
			if (exist_player(*this, EXT_RIICHIED_PLAYER_BIT)) { //一発フラグ解除
				clear_ippatsu(*this);
			}
			return true;
			break;
		case::CallingState::CHI: //チーする場合
			// shuntu_tpye が変化するので addしてからdel する
			add_koma_data(mov.get_koma_type() + shuntu_type(*this, mov), furo_player_name(mov.get_player_name()));
			if (!del_koma_data(mov.get_koma_type() + shuntu_type(*this, mov), mov.get_player_name()))
				fprintf(stderr, "Error: チーした時に手元にない牌 %s を副露した\n", koma_command_name[get_object_idx(mov.get_koma_type() + shuntu_type(*this, mov))].c_str());

			add_koma_data(mov.get_koma_type(), furo_player_name(mov.get_player_name()));
			if(!del_koma_data(mov.get_koma_type(), mov.get_player_name()))
				fprintf(stderr, "Error: チーした時に手元にない牌 %s を副露した\n", koma_command_name[get_object_idx(mov.get_koma_type())].c_str());

			add_koma_data(set_furo(get_koma_data_ext(EXT_RONED_TILE), CallingState::CHI, ArrangeState::LANDSCAPE), furo_player_name(mov.get_player_name()));
			del_koma_data(get_koma_data_ext(EXT_RONED_TILE), kawa_player_name(get_pn_from_data_ext(*this, EXT_CHIED_PLAYER)));

			//change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);//チーしたあと next_player = player にするためここではCANフラグ解除しない
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
			if (exist_player(*this, EXT_RIICHIED_PLAYER_BIT)) { //一発フラグ解除
				clear_ippatsu(*this);
			}
			return true;
		case::CallingState::KAKAN: //加槓する場合

			check_calling(*this, mov.get_koma_type(), mov.get_player_name(), true); //trueはロンのみチェック

			for (int idx = 0; idx < get_koma_data_size(furo_player_name(mov.get_player_name())); ++idx) {
				if (get_furo_calling_state(get_koma_data(furo_player_name(mov.get_player_name()), idx)) == (int)CallingState::PON &&
					get_furo_koma_type(get_koma_data(furo_player_name(mov.get_player_name()), idx)) == mov.get_koma_type()) {
					int kt = set_furo(get_koma_data(furo_player_name(mov.get_player_name()), idx), CallingState::KAKAN, ArrangeState::LANDSCAPE);
					change_koma_data(kt, furo_player_name(mov.get_player_name()), idx);// CallinStateを PON から KAKAN に変更
					kt = set_furo(mov.get_koma_type(), CallingState::NONE, ArrangeState::LANDSCAPE); //csはなしで横向きで追加(この条件でGUI側は小明槓の対象牌であることを判断)
					insert_koma_data(kt, furo_player_name(mov.get_player_name()), idx+1); //KAKAN sattus のある牌の次
					break;
				}
			}

			if (!del_koma_data(mov.get_koma_type(), mov.get_player_name())) {
				fprintf(stderr, "Error: 加槓した時に手元にない牌を副露した\n");
			}
			//change_koma_data_ext(EXT_CAN_KAKAN_PLAYER, 0);// 加槓したあと next_player = player にするためここではCANフラグ解除しない
			change_koma_data_ext(EXT_KAKANED_PLAYER, 0);
			/* 加槓の時点でカン・ポン・チーフラグは立っていないはずだが念のため解除 */
			change_koma_data_ext(EXT_KANED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);
			change_koma_data_ext(EXT_PONED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
			if (exist_player(*this, EXT_RIICHIED_PLAYER_BIT)) { //一発フラグ解除
				clear_ippatsu(*this);
			}
			DrawTile(*this, mov.get_player_name(), true); //加槓の場合は嶺上牌をツモる
			return true;
			break;
		case::CallingState::ANKAN: //暗槓する場合
			for (int i = 0; i < LEN_KAN; ++i) {
				if(i==0) //最初の牌は裏返し・フラグ付け
					add_koma_data(set_furo(get_koma_data_ext(EXT_ANKANED_TILE), CallingState::ANKAN, ArrangeState::FACE_DOWN), furo_player_name(mov.get_player_name()));
				else if (i == LEN_KAN - 1) //最後の牌は裏返し
					add_koma_data(set_furo(get_koma_data_ext(EXT_ANKANED_TILE), CallingState::NONE, ArrangeState::FACE_DOWN), furo_player_name(mov.get_player_name()));
				else
					add_koma_data(get_koma_data_ext(EXT_ANKANED_TILE), furo_player_name(mov.get_player_name()));
				if (!del_koma_data(get_koma_data_ext(EXT_ANKANED_TILE), mov.get_player_name())) {
					fprintf(stderr, "Error: 暗槓した時に手元にない牌を副露した\n");
					Past_Print_Board(5);
				}
			}
			//change_koma_data_ext(EXT_CAN_ANKAN_PLAYER, 0);// 暗槓したあと next_player = player にするためここではCANフラグ解除しない
			change_koma_data_ext(EXT_ANKANED_PLAYER, 0);
			/* 暗槓の時点でカン・ポン・チーフラグは立っていないはずだが念のため解除 */
			change_koma_data_ext(EXT_KANED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_KAN_PLAYER, 0);
			change_koma_data_ext(EXT_PONED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_PON_PLAYER, 0);
			change_koma_data_ext(EXT_CHIED_PLAYER, 0);
			change_koma_data_ext(EXT_CAN_CHI_PLAYER, 0);
			if (exist_player(*this, EXT_RIICHIED_PLAYER_BIT)) { //一発フラグ解除
				clear_ippatsu(*this);
			}
			DrawTile(*this, mov.get_player_name(), true); //暗槓の場合は嶺上牌をツモる
			return true;
			break;
		default: //通常処理
			break;
		}
	}

	change_koma_data_ext(EXT_CAN_RON_PLAYER_BIT, clear_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), mov.get_player_name()));

	//(ロンの絡まない)通常ケース
	if ( !exist_player(*this, EXT_RONED_PLAYER) ) {

		//新たな捨て牌が発生するので以前の鳴き対象牌を解除
		change_koma_data_ext(EXT_RONED_TILE, 0);

		//選んだ牌を手番のプレイヤーからdeleteして、その河にaddし、手番のプレイヤーをsort

		del_koma_data(mov.get_koma_type(), mov.get_player_name());
		add_koma_data(mov.get_koma_type(), kawa_player_name(mov.get_player_name()));
		sort_koma_type(mov.get_player_name());

		//リーチもふくめて鳴きが発生しない場合ば次のプレイヤーが山から順にツモってくる
		if (!check_calling(*this, mov.get_koma_type(), mov.get_player_name(), false)) { //falseは全鳴きチェック
			DrawTile(*this, get_next_player_comjong(mov.get_player_name()));
		}
	}
	else if ( !exist_player(*this, EXT_CAN_RON_PLAYER_BIT) ) // 最後のロン可能プレイヤだった場合
	{
		if (game_select == GM_MAHJONG) {
			if ( ! (!exist_player(*this, EXT_KAKANED_PLAYER) && exist_player(*this, EXT_CAN_KAKAN_PLAYER)) ) { //加槓直後のロン処理が終わったあとはすでに嶺上牌をツモっているのでツモ処理なし
				if (is_not_calling(*this)) {//他に鳴きが処理なければ鳴きチェック済みなのでチェックなしで次プレイヤが山からツモる
					change_koma_data_ext(EXT_RONED_TILE, 0);
					DrawTile(*this, get_next_player_comjong(get_koma_data_ext(EXT_RONED_PLAYER)));
				}
			}
		}
		else { //すずめ雀の場合は他の鳴き処理はないので次プレイヤがツモる
			change_koma_data_ext(EXT_RONED_TILE, 0);
			DrawTile(*this, get_next_player_comjong(get_koma_data_ext(EXT_RONED_PLAYER)));
		}
	}
	// else は最後ではないロン可能プレイヤがロンしなかったケース

	return true;
}



void RULES_and_MAKE_MOVE::check_game_end_comjong()
{
	if (ed.is_draw()) // YAMAがない状態で DrawTile() を実行すると status が draw になる
	{
		end_id.push_back(0);
		return;
	}

	ed.init(get_player_num());

	if ( exist_player(*this, EXT_HORA_PLAYER) )
	{
		int pn = get_pn_from_data_ext(*this, EXT_HORA_PLAYER);
		int score = get_koma_data_ext(EXT_SCORE);
		ed.set_win_player(pn);
		ed.set_info(pn, score);
		end_id.push_back(score);
		return;
	}

	return;
}


int RULES_and_MAKE_MOVE::get_next_player_comjong(int player_name)
{

	//鳴きがある場合
	if (game_select == GM_MAHJONG) {
#if DEBUG_MAHJONG
		fprintf(stderr, "GNP: CS=%d\n", get_calling_state(*this));
#endif
		switch (get_calling_state(*this)) {
		case::CallingState::TUMO: //ツモの場合は通常処理
			break;
		case::CallingState::RIICHI: //立直の場合は同プレイヤが判断フェーズ
			return get_pn_from_data_ext(*this, EXT_CAN_RIICHI_PLAYER);
			break;
		case::CallingState::RON: //ロンの場合はすずめ雀と共有の処理を以下で行う
			break;
		case::CallingState::KAN: //カンの場合
			return get_pn_from_data_ext(*this, EXT_CAN_KAN_PLAYER);
			break;
		case::CallingState::PON: //ポンの場合
			return get_pn_from_data_ext(*this, EXT_CAN_PON_PLAYER);
			break;
		case::CallingState::CHI: //チーの場合
			return get_pn_from_data_ext(*this, EXT_CAN_CHI_PLAYER);
			break;
		case::CallingState::KAKAN: //加槓の場合
			return get_pn_from_data_ext(*this, EXT_CAN_KAKAN_PLAYER);
			break;
		case::CallingState::ANKAN: //暗槓の場合
			return get_pn_from_data_ext(*this, EXT_CAN_ANKAN_PLAYER);
			break;
		default:
			break;
		}

		if (!exist_player(*this, EXT_KANED_PLAYER) && exist_player(*this, EXT_CAN_KAN_PLAYER)) // カン直後
			return player_name;
		else if (exist_player(*this, EXT_KANED_PLAYER) && !exist_player(*this, EXT_CAN_KAN_PLAYER)) //カンしなかった
			return get_koma_data_ext(EXT_KANED_PLAYER) % get_player_num(); //すでに+1されている
		else if (!exist_player(*this, EXT_PONED_PLAYER) && exist_player(*this, EXT_CAN_PON_PLAYER)) // ポン直後
			return player_name;
		else if (exist_player(*this, EXT_PONED_PLAYER) && !exist_player(*this, EXT_CAN_PON_PLAYER)) //ポンしなかった
			return get_koma_data_ext(EXT_PONED_PLAYER) % get_player_num(); //すでに+1されている
		else if (!exist_player(*this, EXT_CHIED_PLAYER) && exist_player(*this, EXT_CAN_CHI_PLAYER)) // チー直後
			return player_name;
		else if (exist_player(*this, EXT_CHIED_PLAYER) && !exist_player(*this, EXT_CAN_CHI_PLAYER)) //チーしなかった
			return get_koma_data_ext(EXT_CHIED_PLAYER) % get_player_num(); //すでに+1されている
		/* カン・ポン・チー はロンと同時にフラグ立てが行われるが　加槓・暗槓は違うタイミングなのでロンより優先度低くするため下で処理する
		else if (!exist_player(*this, EXT_KAKANED_PLAYER) && exist_player(*this, EXT_CAN_KAKAN_PLAYER)) // 加槓直後
			return player_name;
		else if (exist_player(*this, EXT_KAKANED_PLAYER) && !exist_player(*this, EXT_CAN_KAKAN_PLAYER)) //加槓しなかった
			//return get_koma_data_ext(EXT_KAKANED_PLAYER) % get_player_num(); //すでに+1されている
			return player_name;
		else if (!exist_player(*this, EXT_ANKANED_PLAYER) && exist_player(*this, EXT_CAN_ANKAN_PLAYER)) // 暗槓直後
			return player_name;
		else if (exist_player(*this, EXT_ANKANED_PLAYER) && !exist_player(*this, EXT_CAN_ANKAN_PLAYER)) //暗槓しなかった
			//return get_koma_data_ext(EXT_ANKANED_PLAYER) % get_player_num(); //すでに+1されている
			return player_name;
		*/
	}

	if (exist_player(*this, EXT_CAN_RON_PLAYER_BIT) ) {
		int np = (player_name + 1) % get_player_num();
		for (int count = 0; count < get_player_num(); count++) {
			if ( is_player_bit(get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT), np) )
				return np;
			np = (np + 1) % get_player_num();
		}
	}
	else if(exist_player(*this, EXT_RONED_PLAYER)) { //最後のロン対象プレイヤの処理が終わったあと

		if (game_select == GM_MAHJONG) {
			if (!exist_player(*this, EXT_KAKANED_PLAYER) && exist_player(*this, EXT_CAN_KAKAN_PLAYER)) // 加槓直後
				//return player_name; ロン処理が入る可能性があるので player_nameじゃだめ
				return get_pn_from_data_ext(*this, EXT_CAN_KAKAN_PLAYER);
			else if (exist_player(*this, EXT_KAKANED_PLAYER) && !exist_player(*this, EXT_CAN_KAKAN_PLAYER)) //加槓しなかった
				return player_name;
			else if (!exist_player(*this, EXT_ANKANED_PLAYER) && exist_player(*this, EXT_CAN_ANKAN_PLAYER)) // 暗槓直後
				return player_name;
			else if (exist_player(*this, EXT_ANKANED_PLAYER) && !exist_player(*this, EXT_CAN_ANKAN_PLAYER)) //暗槓しなかった
				return player_name;
		}
		return get_koma_data_ext(EXT_RONED_PLAYER) % get_player_num(); //すでに+1されている
	}

	if (game_select == GM_MAHJONG) {
		if (!exist_player(*this, EXT_KAKANED_PLAYER) && exist_player(*this, EXT_CAN_KAKAN_PLAYER)) // 加槓直後
			return player_name;
		else if (exist_player(*this, EXT_KAKANED_PLAYER) && !exist_player(*this, EXT_CAN_KAKAN_PLAYER)) //加槓しなかった
			return player_name;
		else if (!exist_player(*this, EXT_ANKANED_PLAYER) && exist_player(*this, EXT_CAN_ANKAN_PLAYER)) // 暗槓直後
			return player_name;
		else if (exist_player(*this, EXT_ANKANED_PLAYER) && !exist_player(*this, EXT_CAN_ANKAN_PLAYER)) //暗槓しなかった
			return player_name;
	}


	return (player_name + 1) % get_player_num();
}

#define ASI_PN 0  //assist_in の idx はコードが読みやすいように define したマクロを使う
#define ASI_MODE 1  //assist_in の idx はコードが読みやすいように define したマクロを使う
#define AS_XX 0   //assist_param の idx はコードが読みやすいように define したマクロを使う

#define ASSIST_DEBUG 0

int have_koma_mahjong(RULES_and_MAKE_MOVE& org, RULES_and_MAKE_MOVE& cand, int* have)
{
	int pn = _1P;
	int result = 0;
	for (int i = 0; i < 14; i++) {
		have[i] = 0;
	}
	for (int kt = IMAN; kt <= CHUN; kt += 1) {
		if (org.count_koma_type(kt, pn) >= cand.count_koma_type(kt, pn)) {
			for (int i = 0; i < 14; i++) {
				if (cand.get_koma_type(pn, i) == kt) {
					have[i] = 1;
				}
			}

			result += cand.count_koma_type(kt, pn);
		}
		else if (org.count_koma_type(kt, pn) < cand.count_koma_type(kt, pn)) {
			int num = 0;
			for (int i = 0; i < 14; i++) {
				if ((cand.get_koma_type(pn, i) == kt) && (num < org.count_koma_type(kt, pn))) {
					have[i] = 1;
					num++;
				}
			}
			result += org.count_koma_type(kt, pn);
		}

	}
	return result;
}
void update_best_assist_hand_mahjong(
	RULES_and_MAKE_MOVE& org_rmm,
	RULES_and_MAKE_MOVE& ckm,
	int score,
	int min_score,
	int match,
	const int have_flags[14],
	int& best_match,
	std::vector<int>& assist_info,
	std::vector<int>& assist_info2,
	std::vector<int>& assist_info3,
	int param_num)
{
	if ((score >= min_score) && (match >= best_match))
	{
		best_match = match;

		for (int idx = 0; idx < ckm.get_koma_data_size(_1P); idx++) {
			assist_info[idx] = ckm.get_koma_type(_1P, idx);
		}
		for (int idx = 0; idx < param_num; idx++) {
			assist_info2[idx] = have_flags[idx];
		}
		for (int idx = 0; idx < param_num; idx++) {
			assist_info3[idx] = 0;
		}

		std::vector<int> required_koma_flags = assist_info2; // 候補手牌のどの牌が揃っているか

		for (int hand_idx = 0; hand_idx < param_num; hand_idx++) { 
			int hand_koma_type = org_rmm.get_koma_type(_1P, hand_idx);

			for (int match_idx = 0; match_idx < param_num; match_idx++) { 
				int matched_koma_type = assist_info[match_idx];

				int is_required = required_koma_flags[match_idx];
				if ((hand_koma_type == matched_koma_type) && (is_required == 1)) {
					assist_info3[hand_idx] = 1;
					required_koma_flags[match_idx] = 0; // マッチした牌を消費済みとする
					break;
				}
			}
		}
	}
}

struct SetCandidate {
	int type;      // 0: 刻子 (Kotsu), 1: 順子 (Shuntsu)
	int base_koma; // 刻子の場合はその牌、順子の場合は最小の牌 (例: 3s4s5sなら3s)
	std::vector<int> get_koma_types() const {
		std::vector<int> tiles;
		if (type == 0) { // 刻子
			for (int k = 0; k < 3; ++k) tiles.push_back(base_koma);
		}
		else { // 順子
			for (int k = 0; k < 3; ++k) tiles.push_back(base_koma + k);
		}
		return tiles;
	}
};

void make_yakulist_mahjong(
	RULES_and_MAKE_MOVE& org_rmm,
	RULES_and_MAKE_MOVE& ckm,
	const std::vector<SetCandidate>& all_sets,
	int current_index,
	int num_remaining,
	int head_needed, // 1: 雀頭が必要, 0: 雀頭は選択済み（面子探索中）
	int min_score,
	int& best_match,
	std::vector<int>& assist_info,
	std::vector<int>& assist_info2,
	std::vector<int>& assist_info3,
	int param_num,
	int& total_combinations
)
{
	int pn = _1P;
	if (num_remaining == 0) {

		if (ckm.get_koma_data_size(pn) == 14) {
			total_combinations++; // 14枚の形が完成するたびにカウント
			ckm.sort_koma_type(pn);

			// 和了牌は手牌の最後の牌 (最後のインデックス) と想定
			int drawn_tile_idx = ckm.get_koma_data_size(pn) - 1;
			int drawn_tile = ckm.get_koma_data(pn, drawn_tile_idx);

			int score;
			ckm.assist_hand_flag = true;

			// 14枚の時のみ役の判定を行う
			full_handed(ckm, pn, drawn_tile, score, false);

			//score = score - 13;

			// have/match の取得（必要なら adopted_rmm を使ってもよい）
			int have[14];
			int match = have_koma_mahjong(org_rmm, ckm, have);

			update_best_assist_hand_mahjong(org_rmm, ckm, score, min_score, match, have,
				best_match, assist_info, assist_info2, assist_info3, param_num);

#if ASSIST_DEBUG
			fprintf(stderr, "score=%d match=%d    ", score, match);
			for (int idx = 0; idx < ckm.get_koma_data_size(pn); ++idx)
			{
				fprintf(stderr, "%s ", org_rmm.koma_display_object[org_rmm.get_object_idx(ckm.get_koma_type(pn, idx))].c_str());
			}
			for (int idx = 0; idx < param_num; ++idx)
			{
				fprintf(stderr, "%d ", have[idx]);
			}
			fprintf(stderr, "\n");
#endif
		}
		// 14枚でない場合は、役の評価を行わない
		return;
	}
	//雀頭を選択するロジック (head_needed == 1 の場合のみ実行)

	if (head_needed == 1) {
		// 雀頭候補の牌タイプリストを生成（元のコードから流用）
		std::vector<int> kcand{ IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN };
		std::vector<int> effective_head_cand;
		for (int HEAD_KOMA : kcand) {
			// 通常牌の枚数のみをカウント
			int count = org_rmm.count_koma_type(HEAD_KOMA, pn);

			// 【限定条件】1枚以上持っている牌のみを雀頭候補とする
			if (count >= 1) {
				effective_head_cand.push_back(HEAD_KOMA);
			}
		}

		// 雀頭の選択と再帰呼び出し
		for (int HEAD_KOMA : effective_head_cand) {
			// 雀頭の牌を ckm に追加
			ckm.add_koma_data(HEAD_KOMA, pn);
			ckm.add_koma_data(HEAD_KOMA, pn);

			// 雀頭を選択したので、head_needed=0 で面子探索へ移行 (num_remaining はまだ4のまま)
			make_yakulist_mahjong(
				org_rmm, ckm, all_sets, current_index, num_remaining,
				0, // ★ head_needed を 0 にして再帰呼び出し ★
				min_score, best_match, assist_info, assist_info2, assist_info3, param_num, total_combinations
			);

			// バックトラック: 雀頭の牌を ckm から削除
			ckm.del_koma_data(HEAD_KOMA, pn);
			ckm.del_koma_data(HEAD_KOMA, pn);
		}
		return;
	}

	//面子探索のロジック (head_needed == 0 のときのみ実行)
	for (size_t i = current_index; i < all_sets.size(); ++i) {
		const SetCandidate& current_set = all_sets[i];

		std::vector<int> tiles = current_set.get_koma_types();
		bool can_add = true;

		//4枚制限チェック
		for (int tile : tiles) {
			int regular_tile = tile;
			int current_count = (int)ckm.count_koma_type(regular_tile, pn);
			int count_in_set = (int)std::count(tiles.begin(), tiles.end(), tile);
			// org_rmm の牌との合計枚数が4枚を超えないかチェック
			int total_count_in_original_hand = org_rmm.count_koma_type(regular_tile, pn);
			if (current_count + count_in_set > total_count_in_original_hand) {
				// これは誤ったチェックの可能性が高い
				// 既にckmに追加済みの牌と、今回追加する牌の合計が4枚を超えないかチェックすべき
				if (current_count + count_in_set > 4) {
					can_add = false;
					break;
				}
			}
		}
		// 元の4枚制限チェック
		for (int tile : tiles) {
			int current_count = (int)ckm.count_koma_type(tile, pn); // ckm に既に入っている数
			int count_in_set = (int)std::count(tiles.begin(), tiles.end(), tile); // 今回のセットに含まれる数
			if (current_count + count_in_set > 4) {
				can_add = false;
				break;
			}
		}

		if (!can_add) continue;

		// 候補の牌を ckm に追加
		for (int tile : tiles) {
			ckm.add_koma_data(tile, pn);
		}

		// 再帰
		make_yakulist_mahjong(
			org_rmm, ckm, all_sets, (int)i + 1, num_remaining - 1,
			0, //head_needed = 0 を維持
			min_score, best_match, assist_info, assist_info2, assist_info3, param_num, total_combinations
		);

		// 追加した牌を削除（バックトラック）
		for (int tile : tiles) {
			ckm.del_koma_data(tile, pn);
		}
	}
}


void RULES_and_MAKE_MOVE::set_assist_param_mahjong(const vector<int>& assist_in)
{
	auto start = std::chrono::high_resolution_clock::now();

	//初心者支援としてGUIに伝えるべき情報を assist_param に代入する
	for (int idx = 0; idx < B_ASSIST_NUM; idx++) {
		assist_param[idx] = 0;
	}

	int param_num = 14;
	vector<int> assist_info;
	assist_info.resize(param_num);

	vector<int> assist_info2;
	assist_info2.resize(param_num);

	vector<int> assist_info3;
	assist_info3.resize(param_num);

	int total_combinations = 0; // 追加：最終的な完成形の数

	if (assist_in[ASI_MODE] == 0) { //テスト用ランダム牌
		vector<int> mahjong_hai_list{
			IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN,
			IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN,
			IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN,
			IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN
		};
		random_device get_rand_dev;
		mt19937_64 get_rand_mt(get_rand_dev());
		shuffle(mahjong_hai_list.begin(), mahjong_hai_list.end(), get_rand_mt);

		for (int idx = 0; idx < param_num; idx++) {
			assist_info[idx] = mahjong_hai_list[idx];
		}
	}
	else {
		int pn = 0;
		RULES_and_MAKE_MOVE ckm; //必要なのは KOMA_DATA
		ckm.Clear_koma_data(PN_TOTAL);
		for (int i = 0; i < EXT_TOTAL; i++) ckm.set_koma_data_ext(0);
		ckm.add_koma_data(get_koma_type(DORA, 0), DORA); //ドラをコピー

		ckm.game_select = game_select;

		vector<int> kcand{ IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,PAMAN,KYUMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,PAPIN,KYUPIN,ISO,RYANSO,SANSO,SUSO,USO,ROSO,TISO,PASO,KYUSO,TON,NANN,SHA,PE,HAKU,HATSU,CHUN };	//r牌以外 mahjongなら連番なのでもっとシンプルに実装できる
		vector<int> scand{ IMAN,RYANMAN,SANMAN,SUMAN,UMAN,ROMAN,TIMAN,IPIN,RYANPIN,SANPIN,SUPIN,UPIN,ROPIN,TIPIN,ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO };

		int best_match = -1;
		int min_score = 1;//翻数

		if (assist_in[ASI_MODE] == 1)
		{
			min_score = 1;
		}
		else if (assist_in[ASI_MODE] == 2)
		{
			min_score = 5;
		}
		else if (assist_in[ASI_MODE] == 3)
		{
			min_score = 8;
		}
		fprintf(stderr, "minscore=%d\n", min_score);


		//全ての単独の刻子/順子候補を生成し、リストに格納する
		std::vector<SetCandidate> all_sets;

		// 刻子 (Type 0) 候補の生成
		for (int KOTSU : kcand) {
			// 通常牌の枚数のみをカウント
			int count = this->count_koma_type(KOTSU, pn); 

			// 【限定条件】3枚中1枚以上持っている牌のみ、刻子候補に追加
			if (count >= 1) {
				all_sets.push_back({ 0, KOTSU });
			}
		}

		// 順子 (Type 1) 候補の生成
		for (int SYUNTU : scand) {
			int have_count = 0;
			for (int k = 0; k < 3; ++k) {
				int SYUNTU_koma = SYUNTU + k;
				// 通常牌の枚数のみをカウント
				int count = this->count_koma_type(SYUNTU_koma, pn); 

				if (count > 0) {
					have_count++;
				}
			}
			// 【限定条件】3枚中2枚以上手牌にある順子のみを候補に追加
			if (have_count >= 2) {
				all_sets.push_back({ 1, SYUNTU });
			}
		}
		

		// 雀頭の探索と面子 (Set: 4組) の探索を再帰で開始
		make_yakulist_mahjong(
			*this, ckm, all_sets, 0, 4, // 0から始め、4つの面子セットを選ぶ
			1, //head_needed = 1 で呼び出し、雀頭の選択から開始させる
			min_score, best_match, assist_info, assist_info2, assist_info3, param_num,total_combinations
		);

		// 表示
		fprintf(stderr, "Total Completed Hands Evaluated: %d\n", total_combinations);
	}

	/*fprintf(stderr, "--- assist_info2 の内容 ---\n");
	for (int idx = 0; idx < param_num; idx++) {
		// 各要素のインデックスと値を表示
		printf("assist_info2[%d] = %d\n", idx, assist_info2[idx]);
	}

	fprintf(stderr,"\n--- assist_info3 の内容 ---\n");
	for (int idx = 0; idx < param_num; idx++) {
		// 各要素のインデックスと値を表示
		printf("assist_info3[%d] = %d\n", idx, assist_info3[idx]);
	}*/

	for (int idx = 0; idx < param_num; idx++) {
		assist_param[idx] = assist_info[idx] - 1; // koma_type 1 が GUI 側で 0 になるよう調整
	}
	int encoded_have_flags = 0;
	for (int idx = 0; idx < param_num; idx++) {
		encoded_have_flags = (encoded_have_flags << 1) | assist_info2[idx];
	}
	assist_param[14] = encoded_have_flags;

	int encoded_have_flags2 = 0;

	for (int idx = 0; idx < param_num; idx++) {
		encoded_have_flags2 = (encoded_have_flags2 << 1) | assist_info3[idx];
	}
	assist_param[15] = encoded_have_flags2;

	auto end = std::chrono::high_resolution_clock::now();

	std::chrono::duration<double, std::milli> elapsed = end - start;

	// --- ここからエクセル用CSV出力 ---
	const char* filename = "results.csv";
	std::ifstream check_file(filename);
	bool exists = check_file.good();
	check_file.close();

	std::ofstream ofs(filename, std::ios::app); // 追記モード(app)で開く
	if (ofs) {
		// 初めてファイルを作る時だけヘッダー（列名）を書く
		if (!exists) {
			// TotalCombinations を列に追加
			ofs << "Mode,MinScore,TotalCombinations,Time(ms)" << std::endl;
		}

		// データをカンマ区切りで書き出す
		int mode = assist_in[ASI_MODE];
		int min_score_val = (mode == 2) ? 5 : (mode == 3) ? 8 : 1;

		ofs << mode << ","
			<< min_score_val << ","
			<< total_combinations << "," // ★ ここで合計組み合わせ数を出力
			<< std::fixed << std::setprecision(3) << elapsed.count()
			<< std::endl;
	}
	// --- ここまで ---

	// デバッグ出力も残しておく
	fprintf(stderr, "--- Execution Time: %.3f ms ---\n", elapsed.count());
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

bool is_isolation(int kt1, int kt2) {
	if (kt1 == kt2)
		return false;
	else if (kt1 <= KYUSO && kt2 <= KYUSO) {
		if ((kt1 - 1) / 9 == (kt2 - 1) / 9 && abs(kt1 - kt2) <= 2)
			return false;
	}
	return true;
}

void RULES_and_MAKE_MOVE::Value_mahjong(int level)
{
	//敗北なら最低値、勝利なら最高値を返す
	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}
	else {
		for (int pn = _1P; pn < get_player_num(); ++pn) {
			int value = 0;
			for (int idx = 0; idx < get_koma_data_size(pn); ++idx) {
				if (idx != 0) {
					if (!is_isolation(get_koma_data(pn, idx), get_koma_data(pn, idx - 1))) {
						value += 1;
						continue;
					}
				}
				else if (idx != get_koma_data_size(pn)-1) {
					if (!is_isolation(get_koma_data(pn, idx), get_koma_data(pn, idx + 1))) {
						value += 1;
						continue;
					}
				}
			}
			ed.set_value(pn, (initial_hand_tiles - get_koma_data_size(pn))/2 + value);
		}
	}

	return;
}
