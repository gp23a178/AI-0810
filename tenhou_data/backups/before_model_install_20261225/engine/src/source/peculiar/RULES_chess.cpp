#include"RULES_and_MAKE_MOVE.h"

// 注）thread 利用するのでプレイに変化するローカル変数は使わない

//---------------------------------コマ表示・初期化用 ---------------------------------------------//

typedef enum kts {
	PAWN = 1,
	KNIGHT,
	BISHOP, 
	ROOK,
	QUEEN, 
	KING,
	TOTAL
} KTS;

vector<int> koma_board_object_number_chess = { PAWN,	KNIGHT,	BISHOP,	ROOK,	QUEEN,	KING };	//処理における駒の名前
string koma_display_object_chess[] = { "ポ",	"ナ",	"ビ","ル",	"ク",	"キ" };	//表示する際の駒の見た目 ※一個につき全角1文字 or 半角2文字まで
string koma_command_name_chess[] = { "p",	"n",	"b",	"r",	"q","k" };	//コマンドを使う際の駒の名称 ※半角全角何文字でもいいけど、文字数は全て揃えること


void RULES_and_MAKE_MOVE::init_koma_array_chess() {

	koma_board_object_number = koma_board_object_number_chess;
	koma_display_object = koma_display_object_chess;
	koma_command_name = koma_command_name_chess;

	play_comand_additional_information.resize(1);
	play_comand_additional_information[0] = ' ';

	move_te_permission_flag = true; //trueにすると着手による駒の移動が出来るようになる
	tm_put_te_all_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限なし)。オセロや囲碁のようなゲームはこれをonにする。
	tm_put_te_pert_of_permission_flag = false; //trueにすると手持ちからの着手が出来るようになる(持ち駒による制限あり)。将棋のようなゲームはこれをonにする。
	board_usage_flag = true; //trueにすると koma の pos情報を使う
	set_max_phase(1);
	set_max_round(1); //試合数
}

//---------------------------------ここまで ---------------------------------------------//

#define KOMA_TYPE_QUANTITY 6
int masu_judge_ch[10 + 10][10 + 10];
int course_judge_ch[10 + 10][10 + 10];
int kizyunti_ch = 10;

int nari_masu_1P_ch;
int nari_masu_2P_ch;

void set_masu_judge_ch()
{
	for (int i = 0; i < 20; i++)
	{
		for (int j = 0; j < 20; j++)
		{
			masu_judge_ch[i][j] = 9;
		}
	}

	masu_judge_ch[kizyunti_ch - 0][kizyunti_ch - 1] = 0;
	masu_judge_ch[kizyunti_ch - (-1)][kizyunti_ch - 1] = 1;
	masu_judge_ch[kizyunti_ch - (-1)][kizyunti_ch - 0] = 2;
	masu_judge_ch[kizyunti_ch - (-1)][kizyunti_ch - (-1)] = 3;
	masu_judge_ch[kizyunti_ch - 0][kizyunti_ch - (-1)] = 4;
	masu_judge_ch[kizyunti_ch - 1][kizyunti_ch - (-1)] = 5;
	masu_judge_ch[kizyunti_ch - 1][kizyunti_ch - 0] = 6;
	masu_judge_ch[kizyunti_ch - 1][kizyunti_ch - 1] = 7;

	//桂馬用
	masu_judge_ch[kizyunti_ch - 1][kizyunti_ch - 2] = 8;
	masu_judge_ch[kizyunti_ch - (-1)][kizyunti_ch - 2] = 8;

	masu_judge_ch[kizyunti_ch - (-1)][kizyunti_ch - (-2)] = 8;
	masu_judge_ch[kizyunti_ch - (1)][kizyunti_ch - (-2)] = 8;

	masu_judge_ch[kizyunti_ch - 2][kizyunti_ch - (-1)] = 8;
	masu_judge_ch[kizyunti_ch - (-2)][kizyunti_ch - (-1)] = 8;

	masu_judge_ch[kizyunti_ch - (-2)][kizyunti_ch - 1] = 8;
	masu_judge_ch[kizyunti_ch - (2)][kizyunti_ch - 1] = 8;
}

void set_course_judge_ch()
{
	for (int i = 0; i < 20; i++)
	{
		for (int j = 0; j < 20; j++)
		{
			course_judge_ch[i][j] = 8;
		}
	}

	for (int x = -9; x < 10; x++)
	{
		for (int y = -9; y < 10; y++)
		{
			if (x == 0 && y >= 1)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 0;


			if ((x < 0 && y >= 1) && (x + y) == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 1;


			if (x <= 1 && y == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 2;


			if ((x < 0 && y < 0) && (x - y) == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 3;


			if (x == 0 && y < 1)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 4;


			if ((x >= 1 && y < 0) && (x + y) == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 5;


			if (x > 1 && y == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 6;


			if ((x >= 1 && y >= 1) && (x - y) == 0)
				course_judge_ch[kizyunti_ch - x][kizyunti_ch - y] = 7;
		}
	}
}


bool kyousei_nari_koma_ch(int koma_type)
{
	if (koma_type == PAWN)
		return true;
	else
		return false;
}

bool kyousei_narazu_koma_ch(int koma_type)
{
	if (koma_type >= KNIGHT)
		return true;
	else
		return false;
}

/*
bool not_nari_hantei(TE mov) //
{
	if (kyousei_narazu_koma_ch(mov) || kyousei_nari_koma_ch(mov) )
		return true;
	else
		return false;
}
*/

static int can_move_masu_ch[NUMBER_OF_PLAYERS][KOMA_TYPE_QUANTITY + 1][10] =
{//上、右上、右下、下、左下、左、左上の順番 そのあとの2つは桂馬用　最後はそれ以外

//	1P
	{
	{0,0,0,0,0,0,0,0,0,0},	/*空*/
	{1,0,0,0,0,0,0,0,0,0},	/*P*/
	{0,0,0,0,0,0,0,0,1,0},	/*N*/
	{0,1,0,1,0,1,0,1,0,0},	/*B*/
	{1,0,1,0,1,0,1,0,0,0},	/*R*/
	{1,1,1,1,1,1,1,1,0,0},	/*Q*/
	{1,1,1,1,1,1,1,1,0,0}	/*K*/
	},

	//	2P
		{
		{0,0,0,0,0,0,0,0,0,0},	/*空*/
		{0,0,0,0,1,0,0,0,0,0},	/*P*/
		{0,0,0,0,0,0,0,0,1,0},	/*N*/
		{0,1,0,1,0,1,0,1,0,0},	/*B*/
		{1,0,1,0,1,0,1,0,0,0},	/*R*/
		{1,1,1,1,1,1,1,1,0,0},	/*Q*/
		{1,1,1,1,1,1,1,1,0,0}	/*K*/
		},
};

static int can_move_course_ch[NUMBER_OF_PLAYERS][KOMA_TYPE_QUANTITY + 1][9] =
{//上、右上、右下、下、左下、左、左上の順番

//	1P
	{
	{0,0,0,0,0,0,0,0,0},	/*空*/
	{0,0,0,0,0,0,0,0,0},	/*P*/
	{0,0,0,0,0,0,0,0,0},	/*N*/
	{0,1,0,1,0,1,0,1,0},	/*B*/
	{1,0,1,0,1,0,1,0,0},	/*R*/
	{1,1,1,1,1,1,1,1,0},	/*Q*/
	{0,0,0,0,0,0,0,0,0}	/*K*/
	},

	//	2P
		{
		{0,0,0,0,0,0,0,0,0},	/*空*/
		{0,0,0,0,0,0,0,0,0},	/*P*/
		{0,0,0,0,0,0,0,0,0},	/*N*/
		{0,1,0,1,0,1,0,1,0},	/*B*/
		{1,0,1,0,1,0,1,0,0},	/*R*/
		{1,1,1,1,1,1,1,1,0},	/*Q*/
		{0,0,0,0,0,0,0,0,0}	/*K*/
		},
};

//static int value_koma[KOMA_TYPE_QUANTITY + 1] = { 0,1,3,8,5,2,2,3 };
//static int value_koma[KOMA_TYPE_QUANTITY + 1]    = { 0, 100, 1000, 2000, 1800, 700, 600, 1200, 0};
static int value_koma[KOMA_TYPE_QUANTITY + 1] = { 0, 100, 700, 1800, 2000, 3000, 0};

bool nari_place_ch(TE mov) {

	if (mov.get_player_name() == _1P && (mov.get_to_pos_y() <= nari_masu_1P_ch ))
		return true;
	if (mov.get_player_name() == _2P && (mov.get_to_pos_y() >= nari_masu_2P_ch ))
		return true;
	return false;
}

//==========================================処理==========================================
void RULES_and_MAKE_MOVE::state_board_chess(int sb_debug)
{
	set_masu_judge_ch();
	set_course_judge_ch();

	nari_masu_1P_ch = 1;
	nari_masu_2P_ch = height;

	if (sb_debug == SD_SETBD) { //何もしない
		return;
	}

	if (width == 8 && height == 8)
	{
		for (int i = 1; i <= width; i++)
		{
			add_koma_data(xy_to_pos(i, 7), PAWN, _1P);
			add_koma_data(xy_to_pos(i, 2), PAWN, _2P);
		}

		add_koma_data(xy_to_pos(1, 8), ROOK, _1P);
		add_koma_data(xy_to_pos(2, 8), KNIGHT, _1P);
		add_koma_data(xy_to_pos(3, 8), BISHOP, _1P);
		add_koma_data(xy_to_pos(4, 8), KING, _1P);
		add_koma_data(xy_to_pos(5, 8), QUEEN, _1P);
		add_koma_data(xy_to_pos(6, 8), BISHOP, _1P);
		add_koma_data(xy_to_pos(7, 8), KNIGHT, _1P);
		add_koma_data(xy_to_pos(8, 8), ROOK, _1P);

		add_koma_data(xy_to_pos(1, 1), ROOK, _2P);
		add_koma_data(xy_to_pos(2, 1), KNIGHT, _2P);
		add_koma_data(xy_to_pos(3, 1), BISHOP, _2P);
		add_koma_data(xy_to_pos(4, 1), KING, _2P);
		add_koma_data(xy_to_pos(5, 1), QUEEN, _2P);
		add_koma_data(xy_to_pos(6, 1), BISHOP, _2P);
		add_koma_data(xy_to_pos(7, 1), KNIGHT, _2P);
		add_koma_data(xy_to_pos(8, 1), ROOK, _2P);
	}
}

bool RULES_and_MAKE_MOVE::legal_chess(TE mov, bool uw_flag)
{
	if (mov.is_pass()) //パス禁止
	{
#if PRINT_ILlegal
		illegal_id = 100;
#endif
		return false;
	}

	/*
	if (get_koma_type_from_board(mov.get_from_pos()) != mov.get_koma_type()) {	//指定した駒と座標が合わない
#if PRINT_ILlegal
		illegal_id = 1;
#endif
		return false;
	}

	if (mov.get_player_name() != get_player_name_from_pnboard(mov.get_from_pos())) {	//1Pの駒は1Pしか動かせない
#if PRINT_ILlegal
		illegal_id = 2;
#endif
		return false;
	}
	*/

	if (get_player_name_from_pnboard(mov.get_to_pos()) == mov.get_player_name()) {		//自分の駒の上に置けない
#if PRINT_ILlegal
		illegal_id = 3;
#endif
	    return false;
	}

	//移動可能範囲を超えてないか
	int sabun_x = mov.get_from_pos_x() - mov.get_to_pos_x();
	int sabun_y = mov.get_from_pos_y() - mov.get_to_pos_y();

	if (mov.get_koma_type() == PAWN) {
		if (mov.get_player_name() == _1P && ((mov.get_from_pos_y() == 7 && sabun_x == 0 && sabun_y == 2) || (sabun_x == 0 && sabun_y == 1))) { //前進の場合
			if (get_player_name_from_pnboard(mov.get_to_pos()) == _2P) {
#if PRINT_ILlegal
				illegal_id = 4;
#endif
				return false; //PAWNは前進の場合はコマを取れない
			}
			// 暫定的には合法手(間にコマがないなど他のチェックが必要なのでここで return はしない)
		}
		else if (mov.get_player_name() == _1P && ((sabun_x == 1 && sabun_y == 1) || (sabun_x == -1 && sabun_y == 1))) { //斜め移動の場合
			if (get_player_name_from_pnboard(mov.get_to_pos()) != _2P) {
				if (get_koma_data_ext_size() == 2) { // en passant 成立時は直前の手(PAWNが2つ前進)で data_ex が2になっている
					if (get_koma_data_ext(0) == _2P && get_koma_data_ext(1) == mov.get_to_pos_x() && mov.get_to_pos_y() == 3) {
						/*en passant 成立*/
					}
					else {
#if PRINT_ILlegal
						illegal_id = 5;
#endif
						return false; //PAWNは斜めの場合はコマが取れる時のみ
					}
				}
				else {
#if PRINT_ILlegal
					illegal_id = 6;
#endif
					return false; //PAWNは斜めの場合はコマが取れる時のみ
				}
			}
			return true; //コマ飛び越え以外のルールが下に追加された場合はここで retrun して良いか要検討
		}
		else if (mov.get_player_name() == _2P && ((mov.get_from_pos_y() == 2 && sabun_x == 0 && sabun_y == -2) || (sabun_x == 0 && sabun_y == -1))) { //前進の場合
			if(get_player_name_from_pnboard(mov.get_to_pos()) == _1P){
#if PRINT_ILlegal
				illegal_id = 7;
#endif
				return false; //PAWNは前進の場合はコマを取れない
			}
			// 暫定的には合法手(間にコマがないなど他のチェックが必要なのでここで return はしない)
		}
		else if (mov.get_player_name() == _2P && ((sabun_x == 1 && sabun_y == -1) || (sabun_x == -1 && sabun_y == -1))) { //斜め移動の場合
			if (get_player_name_from_pnboard(mov.get_to_pos()) != _1P) {
				if (get_koma_data_ext_size() == 2) { // en passant 成立時は直前の手(PAWNが2つ前進)で data_ex が2になっている
					if (get_koma_data_ext(0) == _1P && get_koma_data_ext(1) == mov.get_to_pos_x() && mov.get_to_pos_y() == 6) {
						/*en passant 成立*/
					}
					else {
#if PRINT_ILlegal
						illegal_id = 8;
#endif
						return false; //PAWNは斜めの場合はコマが取れる時のみ
					}
				}
				else {
#if PRINT_ILlegal
					illegal_id = 9;
#endif
					return false; //PAWNは斜めの場合はコマが取れる時のみ
				}
			}
			return true; //コマ飛び越え以外のルールが下に追加された場合はここで retrun して良いか要検討
		}
		else {
#if PRINT_ILlegal
			illegal_id = 10;
#endif
			return false; //上記以外の PAWN の移動は非合法手
		}
	} else if (can_move_masu_ch[mov.get_player_name()][mov.get_koma_type()][masu_judge_ch[kizyunti_ch - sabun_x][kizyunti_ch - sabun_y]] != 1 &&
		can_move_course_ch[mov.get_player_name()][mov.get_koma_type()][course_judge_ch[kizyunti_ch - sabun_x][kizyunti_ch - sabun_y]] != 1) {
#if PRINT_ILlegal
		illegal_id = 11;
#endif
		return false;
	}

	//駒を飛び超えてないか
	int x = mov.get_from_pos_x();
	int y = mov.get_from_pos_y();

	while (x != mov.get_to_pos_x() || y != mov.get_to_pos_y())
	{
		if (mov.get_koma_type() == KNIGHT)
			break;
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

		if (get_koma_type_from_board(xy_to_pos(x,y)) != EMPTY) {
#if PRINT_ILlegal
			illegal_id = 12;
#endif
			return false;
		}
	}

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_before_process_chess(TE mov)		//問題なければtrueを返す
{
	
	if (get_koma_type_from_board(mov.get_to_pos()) != EMPTY)
	{
		del_koma_data(mov.get_to_pos());
	}
	else if (mov.get_koma_type() == PAWN && mov.get_from_pos_x() != mov.get_to_pos_x() && get_koma_type_from_board(mov.get_to_pos()) == EMPTY) { //アンパサン成立しているはず
		if (get_koma_data_ext_size() == 2) {
			if ((mov.get_player_name() == get_koma_data_ext(0)) || (mov.get_to_pos_x() != get_koma_data_ext(1))) {
				fprintf(stderr, "Error:en_passan(%d %d)(%d %d)\n", mov.get_player_name(), mov.get_to_pos_x(), get_koma_data_ext(0), get_koma_data_ext(1));
			}
			else {
				del_koma_data(xy_to_pos(mov.get_to_pos_x(), (mov.get_player_name()==_1P)?4:5));
			}
			//fprintf(stderr, "Error:en_passan2\n");
		}
		else {
			fprintf(stderr, "Error:en_passan2 %d(%d %d)->(%d %d) %d(%d)\n",mov.get_player_name(), mov.get_from_pos_x(),mov.get_from_pos_y(),mov.get_to_pos_x(),mov.get_to_pos_y(), get_player_name_from_pnboard(mov.get_to_pos()), get_koma_type_from_board(mov.get_to_pos()));
		}
		//del_koma_data(mov.get_to_pos_x(), (mov.get_player_name()==_1P)?4:5);
	}

	return true;
}


bool RULES_and_MAKE_MOVE::put_TE_after_process_chess(TE mov)		//問題なければtrueを返す
{
	if (kyousei_narazu_koma_ch(mov.get_koma_type()) == false)
	{
		if (nari_place_ch(mov)) {
				del_koma_data(mov.get_to_pos());
				add_koma_data(mov.get_to_pos(), QUEEN, mov.get_player_name());
		}
	}

	clear_koma_data_ext();
	if (mov.get_koma_type() == PAWN && (abs(mov.get_from_pos_y() - mov.get_to_pos_y()) == 2)) {
		set_koma_data_ext(mov.get_player_name()); //[0] player
		set_koma_data_ext(mov.get_to_pos_x());    //[1] pos_x
	}

	return true;
}


void RULES_and_MAKE_MOVE::check_game_end_chess()
{
	ed.init(get_player_num());

	if (count_koma_type(KING,_2P) == 0)
	{
		end_id.push_back(0);
		ed.set_win_player(_1P);
	}
	else if (count_koma_type(KING,_1P) == 0)
	{
		end_id.push_back(1);
		ed.set_win_player(_2P);
	}
	return;

}




/*========================================================================
機能  盤面を評価する（評価関数）
引数  level
戻値  なし
========================================================================*/

//各プレイヤ視点による盤面評価値(有利なら高い・不利なら低い)を求め set_value() で END_DATA に格納する
//評価値は-10000(=-WIN_VALUE)以上10000(=WIN_VALUE)以下の範囲で作ること
//level=0 のAIは勝敗のみ使うのがデフォルト

void RULES_and_MAKE_MOVE::Value_chess(int level)
{
	int value = 0;

	check_game_end();
	if (ed.is_end())
	{
		ed.set_win_value();
		return;
	}

	if (level != 2)
		return;

	for (int x = 1; x <= width; x++) {
		for (int y = 1; y <= height; y++) {
			if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _1P)
				value -= value_koma[get_koma_type_from_board(xy_to_pos(x, y))];//盤内が保証されている
			else if (get_player_name_from_pnboard(xy_to_pos(x, y)) == _2P)
				value += value_koma[get_koma_type_from_board(xy_to_pos(x, y))];//盤内が保証されている
		}
	}
	ed.set_value(_1P, -value);
	ed.set_value(_2P, value);

	return;
}
