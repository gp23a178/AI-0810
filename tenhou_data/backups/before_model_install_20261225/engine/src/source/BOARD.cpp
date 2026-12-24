#define _CRT_SECURE_NO_WARNINGS
#include"BOARD.h"


//送信用
#define _WINSOCK_DEPRECATED_NO_WARNINGS
//#include <chrono>
//#include <thread>
//#include<conio.h>

#pragma comment(lib, "ws2_32.lib")
//ここまで

#if TF_MODE
TF_neural tf_model[MODEL_NUM];
TF_neural* tfp_model;
#endif

#if IIG_MODE
TF_neural iig_model;
#endif

