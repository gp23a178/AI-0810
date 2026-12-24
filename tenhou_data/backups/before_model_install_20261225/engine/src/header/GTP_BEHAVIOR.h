#pragma once

#include <string>
//#include "GO_RULES.h"
//#include "GO_MONTE_CARLO.h"
//#include "GO_BOARD.h"
#include<stdlib.h>
#include<stdio.h>
#include<math.h>

#define INV_NUM 200
#define DEAD_LINE 50
#define MAX_BOARD_SIZE_GO 19

class GTP_BEHAVIOR
{
public :
//	const char *X_CODE = { "-ABCDEFGHJKLMNOPQRST-\0" };
//	const char *(Y_CODE[MAX_BOARD_SIZE_GO + 2]) = { "-",
//		"1",    "2",  "3",   "4",  "5",  "6",  "7",  "8",  "9", "10",  "11",  "12", "13",  "14", "15", "16", "17", "18", "19", "-"
//	};
	//score<0 が白勝ち　score>0が黒勝ち
//	double Final_Score(GO_RULES* board,int stert_col);
private:
//	int Point_Evaluation(GO_RULES *now_board, int sel_x, int sel_y, int sel_col);
	void Set_String(std::string *string, int set_x, int set_y);
};



