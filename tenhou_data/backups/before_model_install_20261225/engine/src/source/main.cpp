
#include"GTP.h"
//#include"TEST_MONTE.h"
//#include <unistd.h>
//#include <Windows.h>

/*
構造はこんな感じ

main
|
GTP		--		GTP_BEHAVIOR
|
GO_MONTE_CARLO		--		GO_PATTERN
|
GO_RULES
|
GO_BOARD

Q:どうゆう意味
上のクラスを下のクラスで#includeできない　例(GO_BOARDでGO_MONTE_CARLOをinclude)

*/

// GTP.cpp
extern bool verbose_flag;
extern bool gui_flag;
extern bool tcp_flag;
extern bool arena_flag;
extern bool tutorial_flag;
extern std::string tutorial_dir[3];

extern int get_player_name(char*& str);
extern void get_gtp_file_name(char* fname, const GTP& gtp, int player_name);

#if IIG_MODE
extern float* nn_data_in;
#endif

void Usage(char *name) {
	fprintf(stderr, "Usage %s [-ncsxah] [arena_player_name] [arena_file_dir]\n", name);
	fprintf(stderr, "  -n: 盤面や入力コマンドの出力なし(デフォルトはあり)\n");
	fprintf(stderr, "  -c: GUIなし TCPなし(デフォルトはあり)\n");
	fprintf(stderr, "  -s: TCPなし(デフォルトはあり)\n");
	fprintf(stderr, "  -x: tutorial無効(デフォルト有効)\n");
	fprintf(stderr, "  -a: ARENA(-ncs強制)\n");
	fprintf(stderr, "  -h: ヘルプ表示\n");
	exit(-1);
}

int main(int argc, char* argv[])
{
	int arg_cnt = 1;

	while(argc > arg_cnt) {
		if (argv[arg_cnt][0] == '-') {
			int idx = 1;
			while (argv[arg_cnt][idx]) {
				if (argv[arg_cnt][idx] == 'n')
					verbose_flag = false;
				else if (argv[arg_cnt][idx] == 'c')
					gui_flag = false;
				else if (argv[arg_cnt][idx] == 'x')
					tutorial_flag = false;
				else if (argv[arg_cnt][idx] == 's')
					tcp_flag = false;
				else if (argv[arg_cnt][idx] == 'h')
					Usage(argv[0]);
				else if (argv[arg_cnt][idx] == 'a') {
					arena_flag = true;
					break;
				}
				idx++;
			}
		}
		else if (tutorial_flag) {
			tutorial_dir[0] = argv[arg_cnt];
		}
		arg_cnt++;
	}

	//オプション間の整合性
	if (arena_flag) {
		verbose_flag = false;
		gui_flag = false;
		tcp_flag = false;
		tutorial_flag = false;
	}
	else if (!gui_flag) {
		tcp_flag = false;
	}

	GTP gtp;

	if (arena_flag) {
		if (argc != 4) {
			Usage(argv[0]);
		}
		gtp.arena_dir[0] = '\0';
		strcat(gtp.arena_dir, argv[3]);
		gtp.arena_player_name = get_player_name(argv[2]);
#if ARENA_DEBUG
		fname[0] = '\0';
		strcat(fname, "log_");
		strcat(fname,argv[2]);
		strcat(fname, ".txt");
		if ((gtp.fpd = fopen(fname, "w")) == NULL) {
			fprintf(stderr, "Error: %s can not oepn\n", fname);
			exit(-1);
		}
#endif
	}

#if TF_MODE
	load_model(&tf_model[0], MODELW_OTHELLO_L6_PATH);
	//load_model(&tf_model[1], MODELW_OTHELLO_L4_PATH);
	//load_model(&tf_model[2], MODEL_OTHELLO_L4_PATH);
	//load_model(&tf_model[3], MODEL_OTHELLO_L6_PATH);
	load_model(&tf_model[1], MODEL_OTHELLO_L4_PATH);
	load_model(&tf_model[2], MODEL_OTHELLO_L6_PATH);
	//load_model(&tf_model[1], MODEL_OTHELLO_L6_PATH);
	//load_model(&tf_model[2], MODEL_OTHELLO_L6B_PATH);
#endif
#if IIG_MODE
	load_model(&iig_model, MODEL_IIG_PATH);
	nn_data_in = (float *) malloc(sizeof(float)* 1 * 54 * (RM_IIG_NN_INPUT_HALF * 2 + RM_IIG_1P_VIEW_FLAG));
#endif

	if (tutorial_flag) {
		int loaded_num = gtp.tuto.load_all_scenario(tutorial_dir);
		fprintf(stderr, "%d scenarios loaded\n", loaded_num);
		if (verbose_flag) {
			gtp.tuto.print_all_scenarios();
		}
	}

	while (true) {
		gtp.Set_Gtp();
		gtp.Loop_Gtp();
		gtp.Reset_Gtp();
		if (!gui_flag) {
			break;
		}
	}

	if (arena_flag) {
		fclose(gtp.fpi);
#if ARENA_DEBUG
		fclose(gtp.fpd);
#endif
	}


	//TEST_MONTE test;
	//test.Test_Monte();

#if IIG_MODE
	free(nn_data_in);
#endif

	return 0;
}
