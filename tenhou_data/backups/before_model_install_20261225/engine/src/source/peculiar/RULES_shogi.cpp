#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	FU = 1,
	GIN,		//銀
	HISYA,		//飛車
	KAKU,		//角
	KEIMA,		//桂馬
	KYOUSYA,		//香車
	//ならない駒
	KIN,		//金
	OU,		//王
	GYOKU,		//玉
	NARI_CHANGE = 9,	//成るための数
	//成り駒
	NARI_TOKIN = (FU + NARI_CHANGE),		//10 と金
	NARI_GIN = (GIN + NARI_CHANGE),		//11 成銀
	NARI_RYUOU = (HISYA + NARI_CHANGE),	//12 竜王
	NARI_RYUMA = (KAKU + NARI_CHANGE),	//13 竜馬
	NARI_KEIMA = (KEIMA + NARI_CHANGE),	 //14 成桂
	NARI_KYOUSYA = (KYOUSYA + NARI_CHANGE),	 //15 成香
	TOTAL
} KTS;

vector<int> koma_board_object_number_shogi = { FU,	GIN,	HISYA,	KAKU,	KEIMA,	KYOUSYA,KIN,	OU,	GYOKU,	NARI_TOKIN,	NARI_GIN,NARI_RYUOU,NARI_RYUMA,	NARI_KEIMA,	NARI_KYOUSYA };	//処理における駒の名前
string koma_display_object_shogi[] = { "歩",	"銀",	"飛",	"角",	"桂",	"香","金",	"王",	"玉",	"と",	"全",	"龍",	"馬",	"圭",	"杏" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_shogi[] = { "fu",	"gn",	"hi",	"kk",	"ki",	"ky","kn",	"ou",	"gk",	"to",	"zn",	"ry",	"ma",	"ke",	"an" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること


void RULES_and_MAKE_MOVE::init_koma_array_shogi() {

	koma_board_object_number = koma_board_object_number_shogi;
	koma_display_object = koma_display_object_shogi;
	koma_command_name = koma_command_name_shogi;

	play_comand_additional_information.resize(2);
	//play_comand_additional_information[0] = ' ';
	play_comand_additional_information[0] = 'y';
	play_comand_additional_information[1] = 'n';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = true; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

#define KOMA_TYPE_QUANTITY 15

int masu_judge[10 + 10][10 + 10];
int course_judge[10 + 10][10 + 10];
int kizyunti = 10;

int nari_masu_1P;
int nari_masu_2P;


// この define はGUIにおいても各ゲームの cs でのみ定義し，共通コードに持ち込まない
#define EXT_NARI 0 // 成り判定の発生する場合は 1(デフォルト0)
#define ASI_PN 0   // 入力パラメータ
#define AS_OUTE 0  // 王手の場合は 1(デフォルト0)

void set_masu_judge()
{
	for (int i = 0; i < 20; i++)
	{
		for (int j = 0; j < 20; j++)
		{
			masu_judge[i][j] = 10;
		}
	}

	masu_judge[kizyunti - 0][kizyunti - 1] = 0;
	masu_judge[kizyunti - (-1)][kizyunti - 1] = 1;
	masu_judge[kizyunti - (-1)][kizyunti - 0] = 2;
	masu_judge[kizyunti - (-1)][kizyunti - (-1)] = 3;
	masu_judge[kizyunti - 0][kizyunti - (-1)] = 4;
	masu_judge[kizyunti - 1][kizyunti - (-1)] = 5;
	masu_judge[kizyunti - 1][kizyunti - 0] = 6;
	masu_judge[kizyunti - 1][kizyunti - 1] = 7;

	//桂馬用
	masu_judge[kizyunti - 1][kizyunti - 2] = 8;
	masu_judge[kizyunti - (-1)][kizyunti - 2] = 8;

	masu_judge[kizyunti - (-1)][kizyunti - (-2)] = 9;
	masu_judge[kizyunti - (1)][kizyunti - (-2)] = 9;
}

void set_course_judge()
{
	for (int i = 0; i < 20; i++)
	{
		for (int j = 0; j < 20; j++)
		{
			course_judge[i][j] = 8;
		}
	}

	for (int x = -9; x < 10; x++)
	{
		for (int y = -9; y < 10; y++)
		{
			if (x == 0 && y >= 1)
				course_judge[kizyunti - x][kizyunti - y] = 0;


			if ((x < 0 && y >= 1) && (x + y) == 0)
				course_judge[kizyunti - x][kizyunti - y] = 1;


			if (x <= 1 && y == 0)
				course_judge[kizyunti - x][kizyunti - y] = 2;


			if ((x < 0 && y < 0) && (x - y) == 0)
				course_judge[kizyunti - x][kizyunti - y] = 3;


			if (x == 0 && y < 1)
				course_judge[kizyunti - x][kizyunti - y] = 4;


			if ((x >= 1 && y < 0) && (x + y) == 0)
				course_judge[kizyunti - x][kizyunti - y] = 5;


			if (x > 1 && y == 0)
				course_judge[kizyunti - x][kizyunti - y] = 6;


			if ((x >= 1 && y >= 1) && (x - y) == 0)
				course_judge[kizyunti - x][kizyunti - y] = 7;
		}
	}
}


bool kyousei_nari_koma(int koma_type)
{
	if (koma_type == KEIMA || koma_type == KYOUSYA || koma_type == FU)
		return true;
	else
		return false;
}

bool kyousei_narazu_koma(int koma_type)
{
	if (koma_type >= KIN)
		return true;
	else
		return false;
}

/*
bool not_nari_hantei(TE mov) //
{
	if (kyousei_narazu_koma(mov) || kyousei_nari_koma(mov) )
		return true;
	else
		return false;
}
*/

static int can_move_masu[NUMBER_OF_PLAYERS][KOMA_TYPE_QUANTITY + 1][11] =
{//上、右上、右下、下、左下、左、左上の順番 そのあとの2つは桂馬用　最後はそれ以外

//	1P
	{
	{0,0,0,0,0,0,0,0,0,0, 0},	/*空*/
	{1,0,0,0,0,0,0,0,0,0, 0},	/*歩*/
	{1,1,0,1,0,1,0,1,0,0, 0},	/*銀*/
	{1,0,1,0,1,0,1,0,0,0, 0},	/*飛車*/
	{0,1,0,1,0,1,0,1,0,0, 0},	/*角*/
	{0,0,0,0,0,0,0,0,1,0, 0},	/*桂馬*/
	{1,0,0,0,0,0,0,0,0,0, 0},	/*香車*/
	{1,1,1,0,1,0,1,1,0,0, 0},	/*金*/
	{1,1,1,1,1,1,1,1,0,0, 0},	/*王*/
	{0,0,0,0,0,0,0,0,0,0, 0},	/*玉*/
	{1,1,1,0,1,0,1,1,0,0, 0},	/*と金*/
	{1,1,1,0,1,0,1,1,0,0, 0},	/*成り銀*/
	{1,1,1,1,1,1,1,1,0,0, 0},	/*龍王*/
	{1,1,1,1,1,1,1,1,0,0, 0},	/*龍馬*/
	{1,1,1,0,1,0,1,1,0,0, 0},	/*成圭*/
	{1,1,1,0,1,0,1,1,0,0, 0},	/*成香*/
	},

	//	2P
		{
		{0,0,0,0,0,0,0,0,0,0, 0},	/*空*/
		{0,0,0,0,1,0,0,0,0,0, 0},	/*歩*/
		{0,1,0,1,1,1,0,1,0,0, 0},	/*銀*/
		{1,0,1,0,1,0,1,0,0,0, 0},	/*飛車*/
		{0,1,0,1,0,1,0,1,0,0, 0},	/*角*/
		{0,0,0,0,0,0,0,0,0,1, 0},	/*桂馬*/
		{0,0,0,0,1,0,0,0,0,0, 0},	/*香車*/
		{1,0,1,1,1,1,1,0,0,0, 0},	/*金*/
		{0,0,0,0,0,0,0,0,0,0, 0},	/*王*/
		{1,1,1,1,1,1,1,1,0,0, 0},	/*玉*/
		{1,0,1,1,1,1,1,0,0,0, 0},	/*と金*/
		{1,0,1,1,1,1,1,0,0,0, 0},	/*成銀*/
		{1,1,1,1,1,1,1,1,0,0, 0},	/*龍王*/
		{1,1,1,1,1,1,1,1,0,0, 0},	/*龍馬*/
		{1,0,1,1,1,1,1,0,0,0, 0},	/*成圭*/
		{1,0,1,1,1,1,1,0,0,0, 0},	/*成香*/
		},
};

static int can_move_course[NUMBER_OF_PLAYERS][KOMA_TYPE_QUANTITY + 1][9] =
{//上、右上、右下、下、左下、左、左上の順番

//	1P
	{
	{0,0,0,0,0,0,0,0, 0},	/*空*/
	{0,0,0,0,0,0,0,0, 0},	/*歩*/
	{0,0,0,0,0,0,0,0, 0},	/*銀*/
	{1,0,1,0,1,0,1,0, 0},	/*飛車*/
	{0,1,0,1,0,1,0,1, 0},	/*角*/
	{0,0,0,0,0,0,0,0, 0},	/*桂馬*/
	{1,0,0,0,0,0,0,0, 0},	/*香車*/
	{0,0,0,0,0,0,0,0, 0},	/*金*/
	{0,0,0,0,0,0,0,0, 0},	/*王*/
	{0,0,0,0,0,0,0,0, 0},	/*玉*/
	{0,0,0,0,0,0,0,0, 0},	/*と金*/
	{0,0,0,0,0,0,0,0, 0},	/*成り銀*/
	{1,0,1,0,1,0,1,0, 0},	/*龍王*/
	{0,1,0,1,0,1,0,1, 0},	/*龍馬*/
	{0,0,0,0,0,0,0,0, 0},	/*成圭*/
	{0,0,0,0,0,0,0,0, 0},	/*成香*/
	},

	//	2P
		{
		{0,0,0,0,0,0,0,0, 0},	/*空*/
		{0,0,0,0,0,0,0,0, 0},	/*歩*/
		{0,0,0,0,0,0,0,0, 0},	/*銀*/
		{1,0,1,0,1,0,1,0, 0},	/*飛車*/
		{0,1,0,1,0,1,0,1, 0},	/*角*/
		{0,0,0,0,0,0,0,0, 0},	/*桂馬*/
		{0,0,0,0,1,0,0,0, 0},	/*香車*/
		{0,0,0,0,0,0,0,0, 0},	/*金*/
		{0,0,0,0,0,0,0,0, 0},	/*王*/
		{0,0,0,0,0,0,0,0, 0},	/*玉*/
		{0,0,0,0,0,0,0,0, 0},	/*と金*/
		{0,0,0,0,0,0,0,0, 0},	/*成り銀*/
		{1,0,1,0,1,0,1,0, 0},	/*龍王*/
		{0,1,0,1,0,1,0,1, 0},	/*龍馬*/
		{0,0,0,0,0,0,0,0, 0},	/*成圭*/
		{0,0,0,0,0,0,0,0, 0},	/*成香*/
		},
};

//static int value_koma[KOMA_TYPE_QUANTITY + 1] = { 0,1,3,8,5,2,2,3 };
static int value_koma[KOMA_TYPE_QUANTITY + 1]    = { 0, 100, 1000, 2000, 1800, 700, 600, 1200, 0, 0,1200,1200,2200,2000,1200,1200};
static int value_tm_koma[KOMA_TYPE_QUANTITY + 1] = { 0, 105, 1050, 2100, 1890, 735, 630, 1260, 0, 0, 0, 0, 0, 0, 0, 0 };

bool nari_place(TE mov) {

	if (mov.get_player_name() == _1P && (mov.get_to_pos_y() <= nari_masu_1P || mov.get_from_pos_y() <= nari_masu_1P))
		return true;

	if (mov.get_player_name() == _2P && (mov.get_to_pos_y() >= nari_masu_2P || mov.get_from_pos_y() >= nari_masu_2P))
		return true;
	return false;
}

//==========================================処理==========================================
void RULES_and_MAKE_MOVE::state_board_shogi(int sb_debug)
{
	set_masu_judge();
	set_course_judge();
	set_koma_data_ext(0); // koma_data_ext[0] 成り判定が必要な場合1, 通常0

	if (sb_debug == SD_SETBD) { //何もしない
	}
	else if ( width == 5 && height == 5) {
		add_koma_data(xy_to_pos(1, 4), FU, _1P);
		add_koma_data(xy_to_pos(1, 5), OU, _1P);
		add_koma_data(xy_to_pos(2, 5), KIN, _1P);
		add_koma_data(xy_to_pos(3, 5), GIN, _1P);
		add_koma_data(xy_to_pos(4, 5), KAKU, _1P);
		add_koma_data(xy_to_pos(5, 5), HISYA, _1P);
		//TM_add_koma_data(GIN, _1P);
		//add_koma_data(1, 3, HISYA, _1P);

		add_koma_data(xy_to_pos(5, 2), FU, _2P);
		add_koma_data(xy_to_pos(5, 1), GYOKU, _2P);
		add_koma_data(xy_to_pos(4, 1), KIN, _2P);
		add_koma_data(xy_to_pos(3, 1), GIN, _2P);
		add_koma_data(xy_to_pos(2, 1), KAKU, _2P);
		add_koma_data(xy_to_pos(1, 1), HISYA, _2P);

		if(sb_debug == 1)
			add_koma_data(xy_to_pos(1, 2), FU, _1P);
	}

	else if (width == 9 && height == 9)
	{
		for (int i = 1; i <= width; i++)
		{
			add_koma_data(xy_to_pos(i, 7), FU, _1P);
			add_koma_data(xy_to_pos(i, 3), FU, _2P);
		}

		add_koma_data(xy_to_pos(8, 8), HISYA, _1P);
		add_koma_data(xy_to_pos(2, 8), KAKU, _1P);
		add_koma_data(xy_to_pos(1, 9), KYOUSYA, _1P);
		add_koma_data(xy_to_pos(9, 9), KYOUSYA, _1P);
		add_koma_data(xy_to_pos(8, 9), KEIMA, _1P);
		add_koma_data(xy_to_pos(2, 9), KEIMA, _1P);
		add_koma_data(xy_to_pos(7, 9), GIN, _1P);
		add_koma_data(xy_to_pos(3, 9), GIN, _1P);
		add_koma_data(xy_to_pos(6, 9), KIN, _1P);
		add_koma_data(xy_to_pos(4, 9), KIN, _1P);
		add_koma_data(xy_to_pos(5, 9), OU, _1P);

		add_koma_data(xy_to_pos(2, 2), HISYA, _2P);
		add_koma_data(xy_to_pos(8, 2), KAKU, _2P);
		add_koma_data(xy_to_pos(1, 1), KYOUSYA, _2P);
		add_koma_data(xy_to_pos(9, 1), KYOUSYA, _2P);
		add_koma_data(xy_to_pos(8, 1), KEIMA, _2P);
		add_koma_data(xy_to_pos(2, 1), KEIMA, _2P);
		add_koma_data(xy_to_pos(7, 1), GIN, _2P);
		add_koma_data(xy_to_pos(3, 1), GIN, _2P);
		add_koma_data(xy_to_pos(6, 1), KIN, _2P);
		add_koma_data(xy_to_pos(4, 1), KIN, _2P);
		add_koma_data(xy_to_pos(5, 1), GYOKU, _2P);
	}
	//add_koma_data(5, 5, NARI_RYUMA, _2P);


	nari_masu_1P = 1;
	nari_masu_2P = height;

	if (height == 9)
	{
		nari_masu_1P += 2;
		nari_masu_2P -= 2;
	}

}

bool noway_check(const RULES_and_MAKE_MOVE& rmm, const TE& mov)
{
	//進む場所がないのに着手 1P2P分ける
	//fprintf(stderr, "nc(%d %d %d)\n", mov.get_player_name(), mov.get_koma_type(), mov.get_to_pos_y());
	if (mov.get_player_name() == _1P)
	{
		if (mov.get_koma_type() == KEIMA)
			if (mov.get_to_pos_y() <= 2) {
				return true;
			}

		if (mov.get_koma_type() == KYOUSYA || mov.get_koma_type() == FU)
			if (mov.get_to_pos_y() <= 1) {
				return true;
			}
	}
	else
	{
		if (mov.get_koma_type() == KEIMA)
			if (mov.get_to_pos_y() >= rmm.height - 2) {
				return true;
			}

		if (mov.get_koma_type() == KYOUSYA || mov.get_koma_type() == FU)
			if (mov.get_to_pos_y() >= rmm.height) {
				return true;
			}
	}
	return false;
}

bool RULES_and_MAKE_MOVE::legal_shogi(TE mov, bool uw_flag)
{
	change_koma_data_ext(EXT_NARI, 0);

#if PRINT_ILlegal
	illegal_id = -1;
#endif

	if (mov.is_pass()) //パス禁止
	{
#if PRINT_ILlegal
		illegal_id = 100;
#endif
		return false;
	}

	if ( is_tm(mov.get_from_pos()) )
	{
		//いきなり成る
		if (mov.get_additional_info() == 'y') {
#if PRINT_ILlegal
			illegal_id = 0;
#endif
			return false;
		}

		/* 自コマしか動かせない・指定のコマがない は put_te() でチェックするのでここでは不要
		//指定した駒がない
		if (count_koma_type(mov.get_koma_type(), mov.get_player_name()) == 0) {
#if PRINT_ILlegal
			illegal_id = 1;
#endif
			return false;
		}
		*/

		//駒重なる
		if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY) {
#if PRINT_ILlegal
			illegal_id = 2;
#endif
			return false;
		}

		if (noway_check(*this, mov))
		{
#if PRINT_ILlegal
			illegal_id = 3;
#endif
			return false;
		}

		//二歩
		if (mov.get_koma_type() == FU)
		{
			for (int y = 1; y <= height; y++)
			{
				if (get_koma_type_from_board(xy_to_pos(mov.get_to_pos_x(), y)) == FU && 
					get_player_name_from_pnboard(xy_to_pos(mov.get_to_pos_x(), y)) == mov.get_player_name()) {
#if PRINT_ILlegal
					illegal_id = 7;
#endif
					return false;
				}
			}
		}
	}
	else
	{
		/* 自コマしか動かせない・指定のコマがない は put_te() でチェックするのでここでは不要
		if (get_koma_type_from_board(mov.get_from_pos()) != mov.get_koma_type()) {	//指定した駒と座標が合わない
#if PRINT_ILlegal
			illegal_id = 8;
#endif
			return false;
		}

		if (mov.get_player_name() != get_player_name_from_pnboard(mov.get_from_pos())) {	//1Pの駒は1Pしか動かせない
#if PRINT_ILlegal
			illegal_id = 9;
#endif
			return false;
		}
		*/

		if (mov.get_player_name() == _1P)
		{
			if (get_player_name_from_pnboard(mov.get_to_pos()) == _1P) {		//自分の駒の上に置けない
#if PRINT_ILlegal
				illegal_id = 10;
#endif
				return false;
			}
		}
		else
		{
			if (get_player_name_from_pnboard(mov.get_to_pos()) == _2P) {		//自分の駒の上に置けない
#if PRINT_ILlegal
				illegal_id = 11;
#endif
				return false;
			}
		}

		//移動可能範囲を超えてないか
		int sabun_x = mov.get_from_pos_x() - mov.get_to_pos_x();
		int sabun_y = mov.get_from_pos_y() - mov.get_to_pos_y();

		if (can_move_masu[mov.get_player_name()][mov.get_koma_type()][masu_judge[kizyunti - sabun_x][kizyunti - sabun_y]] != 1 &&
			can_move_course[mov.get_player_name()][mov.get_koma_type()][course_judge[kizyunti - sabun_x][kizyunti - sabun_y]] != 1) {
#if PRINT_ILlegal
			illegal_id = 12;
#endif
			return false;
		}

		//駒を飛び超えてないか
		int x = mov.get_from_pos_x();
		int y = mov.get_from_pos_y();

		while (x != mov.get_to_pos_x() || y != mov.get_to_pos_y())
		{
			if (x < mov.get_to_pos_x())
				x++;
			else if (x > mov.get_to_pos_x())
				x--;

			if (y < mov.get_to_pos_y())
				y++;
			else if (y > mov.get_to_pos_y())
				y--;

			if (x == mov.get_to_pos_x() && y == mov.get_to_pos_y())
				break;

			if (get_koma_type_from_board(xy_to_pos(x, y)) != EMPTY) {
#if PRINT_ILlegal
				illegal_id = 13;
#endif
				return false;
			}
		}

		bool nari_flag = nari_place(mov) && !is_tm(mov.get_from_pos());
		//fprintf(stderr, "%d %d %d(%d %d) %d(%d %d) %c\n", mov.get_player_name(), mov.get_koma_type(), mov.get_from_pos(), mov.get_from_pos_x(), mov.get_from_pos_y(), mov.get_to_pos(), mov.get_to_pos_x(), mov.get_to_pos_y(), mov.get_additional_info());
		//fprintf(stderr, "%d %d %d\n", nari_flag, nari_masu_1P, nari_masu_2P);

		//コマの種類別 成り判定
		if (kyousei_narazu_koma(mov.get_koma_type())) {
			if (mov.get_additional_info() == 'y') {
#if PRINT_ILlegal
				illegal_id = 14;
#endif
				return false;
			}
		}
		else if (kyousei_nari_koma(mov.get_koma_type()))
		{
			if (nari_flag)
			{
				if (noway_check(*this, mov)) {
					if (mov.get_additional_info() != 'y') {
						change_koma_data_ext(EXT_NARI, 1);
#if PRINT_ILlegal
						illegal_id = 15;
#endif
						return false;
					}
				}
				else if (mov.get_additional_info() != 'y' && mov.get_additional_info() != 'n')
				{
					change_koma_data_ext(EXT_NARI, 1);
#if PRINT_ILlegal
					illegal_id = 16;
#endif
					return false;
				}
			}
			else if (mov.get_additional_info() == 'y') {
#if PRINT_ILlegal
				illegal_id = 17;
#endif
				return false;
			}
		}
		else
		{
			if (nari_flag)
			{
				if ((mov.get_additional_info() != 'y' && mov.get_additional_info() != 'n'))
				{
					change_koma_data_ext(EXT_NARI, 1);
#if PRINT_ILlegal
					illegal_id = 18;
#endif
					return false;
				}
			}
			else
			{
				if (mov.get_additional_info() == 'y')
				{
#if PRINT_ILlegal
					illegal_id = 19;
#endif
					return false;
				}
			}
		}
		return true;
	}
	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_shogi(TE mov)		//問題なければtrueを返す
{
	int TM_add_koma_type;

	if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY)
	{
		TM_add_koma_type = get_koma_type_from_board(mov.get_to_pos());

		if (TM_add_koma_type > NARI_CHANGE)
			TM_add_koma_type -= NARI_CHANGE;

		add_koma_data(TM_add_koma_type, mov.get_player_name()); // pos がない場合は add_koma_data は TEMOCHI として追加
		del_koma_data(mov.get_to_pos());
	}
	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_after_process_shogi(TE mov)		//問題なければtrueを返す
{
	if (kyousei_narazu_koma(mov.get_koma_type()) == false)
	{
		if (nari_place(mov) && !is_tm(mov.get_from_pos()) && mov.get_additional_info() != 'n') {
				del_koma_data(mov.get_to_pos());
				add_koma_data(mov.get_to_pos(), mov.get_koma_type() + NARI_CHANGE, mov.get_player_name());
		}
	}

	return true;
}

#define ASSIST_PN 0

void RULES_and_MAKE_MOVE::set_assist_param_shogi(const vector<int>& assist_in)
{
	for (int idx = 0; idx < B_ASSIST_NUM; idx++) {
		assist_param[idx] = -1;
	}


	//王手チェック
	TE getou_mov;

	int target_kt = (assist_in[ASI_PN] == _1P) ? GYOKU : OU;
	for (int y = 1; y <= height; y++) {
		for (int x = 1; x <= width; x++) {
			if (get_koma_type_from_board(xy_to_pos(x, y)) == target_kt) {
				getou_mov.set_player_name(assist_in[ASI_PN]);
				getou_mov.set_to_pos(x,y);
				break;
			}
		}
	}

	assist_param[AS_OUTE] = 0;

	for (int y = 1; y <= height; y++) {
		for (int x = 1; x <= width; x++) {
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == getou_mov.get_player_name()) {
				getou_mov.set_koma_type(get_koma_type_from_board(xy_to_pos(x, y)));
				getou_mov.set_from_pos(x, y);
				bool nari_flag = nari_place(getou_mov) && !is_tm(getou_mov.get_from_pos());
				if (kyousei_narazu_koma(getou_mov.get_koma_type())) //成り判定で非合法手にならないように y/n を事前設定
					getou_mov.set_additional_info('n');
				else if(kyousei_nari_koma(getou_mov.get_koma_type()) && nari_flag)
					getou_mov.set_additional_info('y');
				else
					getou_mov.set_additional_info('n');

				//fprintf(stderr, "%d(%d %d)->(%d %d)\n", getou_mov.get_koma_type(), getou_mov.get_from_pos_x(), getou_mov.get_from_pos_y(), getou_mov.get_to_pos_x(), getou_mov.get_to_pos_y());
				if (legal(getou_mov,false)) {
					assist_param[AS_OUTE] = getou_mov.get_to_pos();
					//	std::fprintf(stderr, "王手 %s %c%c -> %c%c %c\n", koma_display_object[getou_mov.get_koma_type()-1],
					//		getou_mov.get_from_pos_x()+'@', getou_mov.get_from_pos_y()+'0', getou_mov.get_to_pos_x() + '@', getou_mov.get_to_pos_y() + '0', getou_mov.get_additional_info());
					break;
				}
				/*
				else 
				{
					std::fprintf(stderr, "%s %c%c -> %c%c %c illegal %d\n", koma_display_object[getou_mov.get_koma_type() - 1],
						getou_mov.get_from_pos_x() + '@', getou_mov.get_from_pos_y() + '0', getou_mov.get_to_pos_x() + '@', getou_mov.get_to_pos_y() + '0', getou_mov.get_additional_info(), illegal_id);

				}
				*/
			}
		}
	}

}

void RULES_and_MAKE_MOVE::check_game_end_shogi()
{
	ed.init(get_player_num());

	if (count_koma_type(GYOKU, _1P) == 1)
	{
		ed.set_win_player(_1P);
	}
	else if (count_koma_type(OU, _2P) == 1)
	{
		ed.set_win_player(_2P);
	}
}



/*========================================================================
機能  盤面を評価する（評価関数）
引数  level 
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト


void RULES_and_MAKE_MOVE::Value_shogi(int level)		//最強AI用の評価値を書く関数
{
	int value = 0;

	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level == 1) {
		for (int idx = 0; idx < get_koma_data_size(_1P); idx++) {
			value -= value_koma[get_koma_type(_1P, idx)];
		}
		for (int idx = 0; idx < get_koma_data_size(_2P); idx++) {
			value += value_koma[get_koma_type(_2P, idx)];
		}
	}
	else if (level == 2){
		for (int idx = 0; idx < get_koma_data_size(_1P); idx++) {
			if ( is_tm(get_pos(idx, _1P)) )
				value -= value_tm_koma[get_koma_type(_1P, idx)];
			else
				value -= value_koma[get_koma_type(_1P, idx)];
		}
		for (int idx = 0; idx < get_koma_data_size(_2P); idx++) {
			if ( is_tm(get_pos(idx, _2P)) )
				value += value_tm_koma[get_koma_type(_2P, idx)];
			else
				value += value_koma[get_koma_type(_2P, idx)];
		}
	}

	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
