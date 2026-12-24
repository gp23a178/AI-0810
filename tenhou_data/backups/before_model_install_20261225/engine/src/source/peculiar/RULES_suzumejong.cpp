#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	IMAN = 1, RYANMAN, SANMAN, SUMAN, UMAN, ROMAN, TIMAN, PAMAN, KYUMAN,
	IPIN, RYANPIN, SANPIN, SUPIN, UPIN, ROPIN, TIPIN, PAPIN, KYUPIN,
	ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
	TON, NANN, SYA, PE, HAKU, HATSU, CHUN,
	ISOR, RYANSOR, SANSOR, SUSOR, USOR, ROSOR, TISOR, PASOR, KYUSOR,
	TOTAL
} KTS;

vector<int> koma_board_object_number_suzumejong = { ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, HATSU, CHUN,
													ISOR, RYANSOR, SANSOR, SUSOR, USOR, ROSOR, TISOR, PASOR, KYUSOR };	//処理における駒の名前
string koma_display_object_suzumejong[] = { "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "發", "中",
											"1r", "2r", "3r", "4r", "5r", "6r", "7r", "8r", "9r" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_suzumejong[] = { "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "ht", "ty",
											"1r", "2r", "3r", "4r", "5r", "6r", "7r", "8r", "9r" };	//コマンドを使う際の駒の名称 ※半角全角2文字(boardを使用しないゲームの場合)
int player_access_privileges_suzumejong[] = { _TSV, _TSV, _TSV, _TSV, _AA, _AA, _AA, _AA, _ANA, _ANA, _AA, _AP_TOTAL };

void RULES_and_MAKE_MOVE::init_koma_array_suzumejong() {

	koma_board_object_number = koma_board_object_number_suzumejong;
	koma_display_object = koma_display_object_suzumejong;
	koma_command_name = koma_command_name_suzumejong;
	player_access_privileges = player_access_privileges_suzumejong;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = false; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

enum class Yaku_S {
	KOTSU, SHUNTSU, RED, DORA,
	TANYAO, CHANTA, ALL_GREEN, CHINYAO, SUPER_RED, TOTAL
};

//EXT_YAKU_RECORD1: [1:0]刻子 [3:2]順子 赤ドラ[6:4] ドラ[8:7]
//EXT_YAKU_RECORD2: [0]タンヤオ [1]チャンタ [2]オールグリーン [3]チンヤオ [4]スーパーレッド

#define YP_OFFSET 0
#define YP_BITPOS 1
#define YP_NUMBIT 2

int ys_param[(int)Yaku_S::TOTAL][3] = { // YAKU_RECORD, bit_pos, num_bits
	{0,0,2},{0,2,2},{0,4,3},{0,7,2},
	{1,0,1},{1,1,1},{1,2,1},{1,3,1},{1,4,1}
};

// pass -> 牌を捨てない≒上がれる時に選択可能にする
//  ツモあがり　ロンあがり
//  ロンできる状況であがらない場合はロン牌のみを捨てられる(捨てた牌は本来の河に移動)


extern int tiles_max;
extern int initial_hand_tiles;

#define TILES_MAX_SJ 44 //すずめ雀においての牌の最大枚数
#define INITIAL_HAND_TILES_SJ 5 //すずめ雀の初期配牌枚数

int hora_min_score = 5;

//koma_data_ext基本的には0、0以外の時フラグなどで機能する
enum ext_suzume {
	EXT_HORA_PLAYER, //和了プレイヤ 1 なら 1P
	EXT_HORA_METHOD, //和了タイプ ツモなら1 ロンなら2
	EXT_SCORE, // 上がりそうなプレイヤの得点 和了形になっている場合非ゼロ
	EXT_CAN_TUMO_PLAYER, //ツモ和了の権利があるプレイヤ 1 なら 1P(GUI用)
	EXT_CAN_RON_PLAYER_BIT, //ロンできるプレイヤー 1の位:1P 2の位:2P 4の位:3P 8の位:4P
	EXT_RONED_PLAYER, //ロンされそうなプレイヤー 1 なら 1P
	EXT_RONED_TILE, //ロン対象牌(koma_type)
	EXT_INSUFFICIENT_SCORE_RON, //ロンするには点が足りない [n:形は揃っているがn点であるためロンするには点が足りない]
	EXT_YAKU_RECORD1, // 役まとめ1 [1:0]刻子 [3:2]順子 赤ドラ[6:4] ドラ[8:7]
	EXT_YAKU_RECORD2, // 役まとめ2 [0]タンヤオ [1]チャンタ [2]オールグリーン [3]チンヤオ [4]スーパーレッド
	EXT_DUMMY0,
	EXT_DUMMY1,
	EXT_DUMMY2,
	EXT_DUMMY3,
	EXT_DUMMY4,
	EXT_TOTAL //EXT総数
};

#define RED_TO_REGULAR(koma_type) ( (koma_type)-(ISOR-ISO) )
#define REGULAR_TO_RED(koma_type) ( (koma_type)+(ISOR-ISO) )
#define is_red(koma_type) ((koma_type)>=ISOR)

void check_haipai_sj(RULES_and_MAKE_MOVE& rmm) {
	int km_num[TOTAL];
	bool normal_flag = true;
	for (int i = 0; i < TOTAL; i++)
		km_num[i] = 0;
	for (int pn = 0; pn < rmm.get_max_player_num(); pn++) {
		for (int koma_size = 0; koma_size < rmm.get_koma_data_size(pn); koma_size++) {
			km_num[rmm.get_koma_data(pn, koma_size)]++;
		}
	}
	for (int i = ISO; i < TOTAL; i++) { // 0 は使わない
		int max_num;
		if (i >= ISO && i <= KYUSO)
			max_num = 3;
		else if (i >= HATSU && i <= CHUN)
			max_num = 4;
		else if (i >= ISOR && i <= KYUSOR)
			max_num = 1;
		else
			max_num = 0;
		if (km_num[i] != max_num) {
			std::cerr << koma_display_object_suzumejong[rmm.get_object_idx(i)] << km_num[i] << "\n";
			normal_flag = false;
		}
	}
	if (!normal_flag)
		exit(1);
}

void set_suzume_yaku2ext(RULES_and_MAKE_MOVE& rmm, Yaku_S yaku, int value = 1)
{
	int data = rmm.get_koma_data_ext(EXT_YAKU_RECORD1 + ys_param[(int)yaku][YP_OFFSET]);
	data |= value << ys_param[(int)yaku][YP_BITPOS];
	rmm.change_koma_data_ext(EXT_YAKU_RECORD1 + ys_param[(int)yaku][YP_OFFSET], data);
}

extern void DrawTile(RULES_and_MAKE_MOVE& rmm, int draw_player, bool kan_flag = false);
extern bool full_handed(RULES_and_MAKE_MOVE& rmm, int player, int drawn_tile, int& score, bool tumo_flag);


//点数計算する関数 full_handed で実行
int suzumejong_score_calculation(RULES_and_MAKE_MOVE& rmm, int player, Meld& mld) {
	int score = 0;
	bool yakuman_check = false;

	rmm.change_koma_data_ext(EXT_YAKU_RECORD1, 0);
	rmm.change_koma_data_ext(EXT_YAKU_RECORD2, 0);

	//順子、刻子
	score += (int)mld.set_id.size() * 2;
	score += (int)mld.seq_id.size();

	set_suzume_yaku2ext(rmm, Yaku_S::KOTSU, (int)mld.set_id.size());
	set_suzume_yaku2ext(rmm, Yaku_S::SHUNTSU, (int)mld.seq_id.size());

	//オールグリーン
	if (rmm.count_koma_type(ISO, player) == 0 && rmm.count_koma_type(ISOR, player) == 0 &&
		rmm.count_koma_type(RYANSOR, player) == 0 && rmm.count_koma_type(SANSOR, player) == 0 &&
		rmm.count_koma_type(SUSOR, player) == 0 && rmm.count_koma_type(USO, player) == 0 &&
		rmm.count_koma_type(USOR, player) == 0 && rmm.count_koma_type(ROSOR, player) == 0 &&
		rmm.count_koma_type(TISO, player) == 0 && rmm.count_koma_type(TISOR, player) == 0 &&
		rmm.count_koma_type(PASOR, player) == 0 && rmm.count_koma_type(KYUSO, player) == 0 &&
		rmm.count_koma_type(KYUSOR, player) == 0 && rmm.count_koma_type(CHUN, player) == 0) {
		score += 10;
		yakuman_check = true;
		set_suzume_yaku2ext(rmm, Yaku_S::ALL_GREEN);
	}

	//チンヤオ
	bool chinyao_flag = true;
	if (mld.set_id.size() != 2)
		chinyao_flag = false;
	for (const auto& id : mld.set_id) {
		if (id != ISO && id != KYUSO && id != HATSU && id != CHUN)
			chinyao_flag = false;
	}
	if (chinyao_flag) {
		score += 15;
		yakuman_check = true;
		set_suzume_yaku2ext(rmm, Yaku_S::CHINYAO);
	}

	//スーパーレッド
	bool super_red_flag = true;
	for (int i = ISO; i <= HATSU; ++i) {
		if (rmm.count_koma_type(i, player) != 0) {
			super_red_flag = false;
			break;
		}
	}
	if (super_red_flag) {
		score += 20;
		yakuman_check = true;
		set_suzume_yaku2ext(rmm, Yaku_S::SUPER_RED);
	}

	//ボーナス役(役満と両立しない)
	if (!yakuman_check) {
		//赤ドラ
		int red_num = 0;
		for (int i = CHUN; i <= KYUSOR; ++i) { // CHUN と ISOR が連続していることが前提
			red_num += (rmm.count_koma_type(i, player));
		}
		score += red_num;
		set_suzume_yaku2ext(rmm, Yaku_S::RED, red_num);

		//ドラ
		int dora_num = 0;
		dora_num += rmm.count_koma_type(rmm.get_koma_type(DORA, 0), player);
		if (is_red(rmm.get_koma_type(DORA, 0))) {
			dora_num += rmm.count_koma_type(RED_TO_REGULAR(rmm.get_koma_type(DORA, 0)), player);
		}
		if (rmm.get_koma_type(DORA, 0) <= KYUSO) {
			dora_num += rmm.count_koma_type(REGULAR_TO_RED(rmm.get_koma_type(DORA, 0)), player);
		}
		score += dora_num;
		set_suzume_yaku2ext(rmm, Yaku_S::DORA, dora_num);

		//タンヤオ
		if (rmm.count_koma_type(ISO, player) == 0 && rmm.count_koma_type(ISOR, player) == 0 &&
			rmm.count_koma_type(KYUSO, player) == 0 && rmm.count_koma_type(KYUSOR, player) == 0 &&
			rmm.count_koma_type(HATSU, player) == 0 && rmm.count_koma_type(CHUN, player) == 0) {
			score += 1;
			set_suzume_yaku2ext(rmm, Yaku_S::TANYAO);
		}

		//チャンタ
		bool chanta_flag = true;
		for (const auto& setid : mld.set_id) {
			if (RYANSO <= setid && setid <= PASO)
				chanta_flag = false;
		}
		for (const auto& seqid : mld.seq_id) {
			if (RYANSO <= seqid && seqid <= ROSO) {
				chanta_flag = false;
				break;
			}
		}
		if (chanta_flag) {
			score += 2;
			set_suzume_yaku2ext(rmm, Yaku_S::CHANTA);
		}
	}

	return score;
}

void RULES_and_MAKE_MOVE::print_koma_data_ext_suzume(FILE* fp) {
	if (get_koma_data_ext(EXT_HORA_PLAYER) != 0) {
		if (get_koma_data_ext(EXT_HORA_METHOD) == 1)
			fprintf(fp, "%dP ツモ和了\n", get_koma_data_ext(EXT_HORA_PLAYER));
		else if (get_koma_data_ext(EXT_HORA_METHOD) == 2)
			fprintf(fp, "%dP ロン和了\n", get_koma_data_ext(EXT_HORA_PLAYER));
		else
			fprintf(fp, "Error:%dP の和了方法が不明\n", get_koma_data_ext(EXT_HORA_PLAYER));
	}

	if (get_koma_data_ext(EXT_CAN_TUMO_PLAYER) != 0)
		fprintf(fp, "ツモ可能なプレイヤ% dP\n", get_koma_data_ext(EXT_CAN_TUMO_PLAYER));
	if (get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT) != 0) {
		fprintf(fp, "ロン可能なプレイヤ");
		for (int pn = _1P; pn < get_player_num(); ++pn) {
			if ((get_koma_data_ext(EXT_CAN_RON_PLAYER_BIT) & (1 << pn)) != 0)
				fprintf(fp, " P%d", pn + 1);
		}
		fprintf(fp, "ロン牌 %s \n", koma_command_name[get_object_idx(get_koma_data_ext(EXT_RONED_TILE))].c_str());
	}
	if (get_koma_data_ext(EXT_SCORE) != 0)
		fprintf(fp, "上がりそうなプレイヤの得点 %d点\n", get_koma_data_ext(EXT_SCORE));
	if (get_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON) != 0)
		fprintf(fp, "ロンするには点数が足りない %d 点\n", get_koma_data_ext(EXT_INSUFFICIENT_SCORE_RON));
}

void RULES_and_MAKE_MOVE::state_board_suzumejong(int sb_debug)
{
	std::vector<int> suzumejong_hai_list{
	   ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
	   ISOR, RYANSOR, SANSOR, SUSOR, USOR, ROSOR, TISOR, PASOR, KYUSOR, HATSU, CHUN, HATSU, CHUN, HATSU, CHUN, HATSU, CHUN
	};
	if (sb_debug == 1) {//ロン
		suzumejong_hai_list.clear();
		suzumejong_hai_list.assign({ SANSOR, SUSOR, USOR, ROSOR, TISOR, RYANSO, RYANSO, USO, USO, PASO, HATSU, SANSO, HATSU, SUSO, ROSO, TISO, KYUSO, SANSO, SUSO, ROSO, TISO, KYUSO, SANSO, SUSO,
			USO, ROSO, TISO, PASO, KYUSO, ISOR, KYUSOR, HATSU, CHUN, CHUN, HATSU, CHUN, RYANSOR, RYANSO, CHUN, ISO, ISO, PASO, PASOR, ISO });
	}
	else if (sb_debug == 2) {//ロンされる
		suzumejong_hai_list.clear();
		suzumejong_hai_list.assign({ RYANSO, SANSO, SUSOR, USOR, ROSO, SANSOR, SUSO, USO, ROSOR, TISO, ISO, ISO, ISO, HATSU, HATSU, CHUN, CHUN, CHUN, TISO, PASO, SANSO, SUSO, ROSO, KYUSO,
			RYANSO, PASO, KYUSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, RYANSO, ISOR, RYANSOR, SANSO, USO, HATSU, PASOR, KYUSOR, CHUN, TISOR, HATSU });
	}
	else if (sb_debug == 3) {//天和
		suzumejong_hai_list.clear();
		suzumejong_hai_list.assign({ SANSOR, PASOR, USOR, ROSOR, TISOR, SANSO, RYANSO, RYANSO, RYANSO, SANSO, ISO, USO, USO, PASO, HATSU, HATSU, CHUN, RYANSOR, HATSU, SUSO, ROSO, TISO, KYUSO,
			SUSO, ROSO, TISO, PASO, KYUSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISOR, KYUSOR, HATSU, CHUN, CHUN, CHUN, ISO, ISO, SUSOR });
	}
	else if (sb_debug == 4) {//ツモ
		suzumejong_hai_list.clear();
		suzumejong_hai_list.assign({ RYANSO, RYANSO, RYANSO, SANSO, SANSO, SANSOR, CHUN, SUSO, ROSO, TISO, PASO, KYUSO, CHUN, SUSO, USO, ISO, ISO, ISO, HATSU, HATSU, ROSO, TISO, PASO,
			KYUSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISOR, RYANSOR, SUSOR, USOR, ROSOR, SANSO, USO, CHUN, KYUSOR, PASOR, HATSU, HATSU, CHUN, TISOR });
	}
	else {
		random_device get_rand_dev;
		mt19937_64 get_rand_mt(get_rand_dev());
		shuffle(suzumejong_hai_list.begin(), suzumejong_hai_list.end(), get_rand_mt);
	}

	hora_min_score = 5;
	tiles_max = TILES_MAX_SJ;
	initial_hand_tiles = INITIAL_HAND_TILES_SJ;

	//配牌
	if (sb_debug != SD_SETBD) {
		clear_koma_data_ext();
		for (int i = 0; i < EXT_TOTAL; i++)
			set_koma_data_ext(0);//今後はchange_koma_data_extを扱うため一旦、全てに0を入れている

		int index = 0;
		for (int player = _1P; player < get_player_num(); player++) {
			for (int i = 0; i < initial_hand_tiles; i++)
				add_koma_data(suzumejong_hai_list[index++], player);
		}
		add_koma_data(suzumejong_hai_list[index++], DORA);
		for (int i = 0; i < tiles_max - (get_player_num() * initial_hand_tiles + 1); i++)
			add_koma_data(suzumejong_hai_list[index++], YAMA);
	}
	else // setboard 時は配牌なし
	{
		for (int i = (int)get_koma_data_ext_size(); i < EXT_TOTAL; i++)
			set_koma_data_ext(0);//不足分を0補間
		check_haipai_sj(*this);
	}

	if (get_koma_data_size(first_move_player_name) != initial_hand_tiles + 1) // 先手プレイヤがすでにツモ済みの場合は理牌・ツモは行わない arena モードを想定
	{
		//理牌
		for (int i = _1P; i < get_player_num(); i++)sort_koma_type(i);

		//先手プレイヤのツモ
		DrawTile(*this, first_move_player_name);
	}



}


#define ASI_PN 0  //assist_in の idx はコードが読みやすいように define したマクロを使う
#define ASI_MODE 1  //assist_in の idx はコードが読みやすいように define したマクロを使う
#define AS_XX 0   //assist_param の idx はコードが読みやすいように define したマクロを使う

#define ASSIST_DEBUG 0

void change_red(RULES_and_MAKE_MOVE& org, RULES_and_MAKE_MOVE& cand)//手牌に赤牌がある場合に、assistの牌を赤牌に変える
{
	int pn = _1P;

	for (int i = 0; i < org.get_koma_data_size(pn); i++) {
		for (int kt = ISOR; kt <= KYUSOR; ++kt) {

			if ((org.get_koma_type(pn, i) == kt) && (cand.count_koma_type(RED_TO_REGULAR(kt), pn) > 0)) {
				fprintf(stderr, "kt=%d,i=%d,org=%d,count=%d\n", kt, i, org.get_koma_type(pn, i), cand.count_koma_type(kt - 1, pn));
				cand.del_koma_data(RED_TO_REGULAR(kt), pn);
				cand.add_koma_data(kt, pn);
			}

		}

	}
	for (int kt = ISO; kt <= KYUSO; ++kt) {
		if (cand.count_koma_type(kt, pn) == 4)
		{
			cand.del_koma_data(kt, pn);
			cand.add_koma_data(REGULAR_TO_RED(kt), pn);
		}
	}
	cand.sort_koma_type(pn);
}

int have_koma(RULES_and_MAKE_MOVE& org, RULES_and_MAKE_MOVE& cand, int* have)
{
	int pn = _1P;
	int result = 0;
	for (int i = 0; i < 6; i++) {
		have[i] = 0;
	}
	for (int kt = ISO; kt <= KYUSOR; kt += 1) {
		if (org.count_koma_type(kt, pn) >= cand.count_koma_type(kt, pn)) {
			for (int i = 0; i < 6; i++) {
				if (cand.get_koma_type(pn, i) == kt) {
					have[i] = 1;
				}
			}

			result += cand.count_koma_type(kt, pn);
		}
		else if (org.count_koma_type(kt, pn) < cand.count_koma_type(kt, pn)) {
			int num = 0;
			for (int i = 0; i < 6; i++) {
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

void update_best_assist_hand(
	RULES_and_MAKE_MOVE& org_rmm,
	RULES_and_MAKE_MOVE& ckm,
	int score,
	int min_score,
	int match,
	const int have_flags[6],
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
		for (int idx = 0; idx < param_num; idx++) { // param_num は 6
			assist_info2[idx] = have_flags[idx];
		}
		for (int idx = 0; idx < param_num; idx++) {
			assist_info3[idx] = 0;
		}

		std::vector<int> required_koma_flags = assist_info2; // 候補手牌のどの牌が揃っているか

		for (int hand_idx = 0; hand_idx < param_num; hand_idx++) { // プレイヤーの手牌(0〜5)をループ
			int hand_koma_type = org_rmm.get_koma_type(_1P, hand_idx);

			for (int match_idx = 0; match_idx < param_num; match_idx++) { // ベスト候補の牌(0〜5)をループ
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


void make_yakulist_suzumejong(
	RULES_and_MAKE_MOVE& org_rmm,
	RULES_and_MAKE_MOVE& ckm,
	const std::vector<SetCandidate>& all_sets,
	int current_index,
	int num_remaining,
	int min_score,
	int& best_match,
	std::vector<int>& assist_info,
	std::vector<int>& assist_info2,
	std::vector<int>& assist_info3,
	int param_num
)
{
	int pn = _1P;
	if (num_remaining == 0) {

		// ---- 現在のckm状態バックアップ ----
		std::vector<int> org_tiles;
		for (int i = 0; i < ckm.get_koma_data_size(pn); ++i)
			org_tiles.push_back(ckm.get_koma_type(pn, i));

		std::vector<int> org_ext(EXT_TOTAL);
		for (int i = EXT_YAKU_RECORD1; i < EXT_TOTAL; ++i)
			org_ext[i] = ckm.get_koma_data_ext(i);

		// ---- (1) 赤牌化 change_red を直接 ckm に適用 ----
		change_red(org_rmm, ckm);

		// ---- 正規化処理のためのバックアップ（赤牌状態） ----
		std::vector<int> red_tiles;
		for (int i = 0; i < ckm.get_koma_data_size(pn); ++i)
			red_tiles.push_back(ckm.get_koma_type(pn, i));

		// ---- (2) 正規化（赤 → 通常牌に差し替える：ckm 上で直接） ----

		ckm.Clear_player(pn);
		for (int tile : red_tiles) {
			if (is_red(tile))
				ckm.add_koma_data(RED_TO_REGULAR(tile), pn);
			else
				ckm.add_koma_data(tile, pn);
		}
		ckm.sort_koma_type(pn);

		// ---- (3) 役判定 full_handed ----
		int score = 0;
		int drawn = ckm.get_koma_data(pn, 0);
		full_handed(ckm, pn, drawn, score, false);

		// ---- 役判定の結果は ckm の EXT 内に格納されたまま ----

		// ---- (4) match計算 & アシスト手処理 ----
		int have[6];
		int match = have_koma(org_rmm, ckm, have);

		update_best_assist_hand(
			org_rmm, ckm, score, min_score, match, have,
			best_match, assist_info, assist_info2, assist_info3, param_num
		);

#if ASSIST_DEBUG
		fprintf(stderr, "%2d %2d ", score, match);
		for (int idx = 0; idx < ckm.get_koma_data_size(pn); ++idx)
			fprintf(stderr, "%s ", org_rmm.koma_display_object[
				org_rmm.get_object_idx(ckm.get_koma_type(pn, idx))
			].c_str());
		for (int idx = 0; idx < param_num; ++idx)
			fprintf(stderr, "%d ", have[idx]);
		fprintf(stderr, "\n");
#endif

		// ---- (5) ckm を完全に元の状態へ復元 ----

		ckm.Clear_player(pn);
		for (int tile : org_tiles)
			ckm.add_koma_data(tile, pn);
		ckm.sort_koma_type(pn);

		for (int i = EXT_YAKU_RECORD1; i < EXT_TOTAL; ++i)
			ckm.change_koma_data_ext(i, org_ext[i]);

		return;
	}

	// ---- 再帰部分（変更なし） ----
	for (size_t i = current_index; i < all_sets.size(); ++i) {
		const SetCandidate& st = all_sets[i];

		std::vector<int> tiles = st.get_koma_types();
		for (int tile : tiles)
			ckm.add_koma_data(tile, pn);

		make_yakulist_suzumejong(
			org_rmm, ckm, all_sets, (int)i + 1, num_remaining - 1,
			min_score, best_match, assist_info, assist_info2, assist_info3, param_num
		);

		for (int tile : tiles)
			ckm.del_koma_data(tile, pn);
	}
}


void RULES_and_MAKE_MOVE::set_assist_param_suzumejong(const vector<int>& assist_in)
{

	//初心者支援としてGUIに伝えるべき情報を assist_param に代入する
	for (int idx = 0; idx < B_ASSIST_NUM; idx++) {
		assist_param[idx] = 0;
	}

	int param_num = 6;
	vector<int> assist_info;
	assist_info.resize(param_num);

	vector<int> assist_info2;
	assist_info2.resize(param_num);

	vector<int> assist_info3;
	assist_info3.resize(param_num);

	if (assist_in[ASI_MODE] == 0) { //テスト用ランダム牌
		vector<int> suzumejong_hai_list{
	   ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO,
	   ISOR, RYANSOR, SANSOR, SUSOR, USOR, ROSOR, TISOR, PASOR, KYUSOR, HATSU, CHUN, HATSU, CHUN, HATSU, CHUN, HATSU, CHUN
		};
		random_device get_rand_dev;
		mt19937_64 get_rand_mt(get_rand_dev());
		shuffle(suzumejong_hai_list.begin(), suzumejong_hai_list.end(), get_rand_mt);

		for (int idx = 0; idx < param_num; idx++) {
			assist_info[idx] = suzumejong_hai_list[idx];
		}
	}
	else {
		int pn = 0;
		RULES_and_MAKE_MOVE ckm; //必要なのは KOMA_DATA
		ckm.Clear_koma_data(PN_TOTAL);
		for (int i = 0; i < EXT_TOTAL; i++) ckm.set_koma_data_ext(0);
		ckm.add_koma_data(get_koma_type(DORA, 0), DORA); //ドラをコピー

		vector<int> kcand{ ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO, PASO, KYUSO, HATSU, CHUN };	//r牌以外 mahjongなら連番なのでもっとシンプルに実装できる
		vector<int> scand{ ISO, RYANSO, SANSO, SUSO, USO, ROSO, TISO };
		//int best_score = 0;
		int best_match = -1;
		int min_score = 5;

		if (assist_in[ASI_MODE] == 1)
		{
			min_score = 5;
		}
		else if (assist_in[ASI_MODE] == 2)
		{
			min_score = 8;
		}
		else if (assist_in[ASI_MODE] == 3)
		{
			min_score = 12;
		}

		fprintf(stderr, "min_score=%d\n", min_score);


		// 1. 全ての単独の刻子/順子候補を生成し、リストに格納する
		std::vector<SetCandidate> all_sets;

		// 刻子 (Type 0) 候補の生成
		for (int KOTSU : kcand) {
			if (this->count_koma_type(KOTSU, pn) == 0 && this->count_koma_type(REGULAR_TO_RED(KOTSU), pn) == 0) {
				continue;
			}
			all_sets.push_back({ 0, KOTSU });
		}

		// 順子 (Type 1) 候補の生成
		for (int SYUNTU : scand) {
			bool have_any_koma = false;
			for (int k = 0; k < 3; ++k) {
				int SYUNTU_koma = SYUNTU + k;
				if (this->count_koma_type(SYUNTU_koma, pn) > 0 || this->count_koma_type(REGULAR_TO_RED(SYUNTU_koma), pn) > 0) {
					have_any_koma = true;
					break;
				}
			}
			if (!have_any_koma) {
				continue;
			}
			all_sets.push_back({ 1, SYUNTU });
		}

		make_yakulist_suzumejong(
			*this, ckm, all_sets, 0, 2, // 0から始め、2つのセットを選ぶ
			min_score, best_match, assist_info, assist_info2, assist_info3, param_num
		);
	}


	for (int idx = 0; idx < param_num; idx++) {
		assist_param[idx] = assist_info[idx] - 1; // koma_type 1 が GUI 側で 0 になるよう調整
	}
	int encoded_have_flags = 0;
	for (int idx = 0; idx < param_num; idx++) {
		encoded_have_flags = (encoded_have_flags << 1) | assist_info2[idx];
	}
	assist_param[6] = encoded_have_flags;

	int encoded_have_flags2 = 0;

	for (int idx = 0; idx < param_num; idx++) {
		encoded_have_flags2 = (encoded_have_flags2 << 1) | assist_info3[idx];
	}
	assist_param[7] = encoded_have_flags2;


}
/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_suzumejong(int level)
{
	//敗北なら最低値、勝利なら最高値を返す
	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}
	return;
}
