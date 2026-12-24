#include "TLibTimeEva.h"
#undef NDEBUG
#include "assert.h"
#include <time.h>

//extern FILE* gfpTIME;
FILE* gfpTIME;
TimeEva::TimeEva()
{
#if TimeEvaUse
#ifndef __GNUC__
	char fname[64];
	time_t t = time(NULL);
	struct tm nt;
	localtime_s(&nt, &t);
	int cmon = nt.tm_mon + 1;
	int cday = nt.tm_mday;
	int chour = nt.tm_hour + 9;
	if (chour > 23) {
		chour -= 24;
		cday += 1;
	}
	if (cday > 31) {
		cday -= 31;
		cmon += 1;
	}
	sprintf_s(fname, sizeof(fname), "%d_%02d%02d_%02d%02d%02d.csv",
		nt.tm_year + 1900, cmon, cday,
		chour, nt.tm_min, nt.tm_sec);
	fflush(stderr);

	if (fopen_s(&gfpTIME, fname, "w") != 0) {
		fprintf(stderr, "TimeEva csv file can not open\n");
	}
#endif
#endif // TimeEva
}
TimeEva::~TimeEva()
{
#if TimeEvaUse
#ifndef __GNUC__
	//fclose(gfpTIME);
#endif
#endif // TimeEva
}
const std::string TimeEva::TM_NAME_STR[TM_Name_NUM] = {
	/*
	"ALL",
	"Type",
	"Idx",
	"X",
	"Y",
	"roup",
	"Cond_set_TE",
	"Koma_nari_hantei",
	"legal",
	*/
	"ALL",
	//UCTŠÖŒW
	"UCT_ALL",
	"UCT_TreeNode",
	"UCT_phase",
	"UCT_Selection",
	"UCT_Expansion",
	"UCT_Expand_kouholist",
	"UCT_Expand_pass",
	"UCT_Expand_board_copy",
	"UCT_Expand_put_TE",
	"UCT_Expand_TreeNode",
	"UCT_Simulation",
	"UCT_PlayOut_ALL",
	"UCT_PlayOut_generate_kasou",
	"UCT_PlayOut_game_end",
	"UCT_PlayOut_gouhou",
	"UCT_PlayOut_pass",
	"UCT_PlayOut_randamte",
	"UCT_PlayOut_put_TE",
	"UCT_Backpropagation",
	"UCT_Game_end",
	//NSŠÖŒW
	"NS_tm_ALL",
	"NS_board_hyouka",
	"NS_kouho_list",
	"NS_shuffle",
	"NS_Game_end",
	"NS_put_TE",
	"NS_kasou_copy",
	//‚»‚Ì‘¼
	"before_process",
	"put_check_legal_exist",
	"gomoku_put_check_legal_exist",
	"othello_put_check_legal_exist",
	"checkers_put_check_legal_exist",
	
};
void TimeEva::SetFrequency() {
#if TimeEvaUse
#ifndef __GNUC__
	if (!QueryPerformanceFrequency(&mFreq))
		printf("TLibTimeEva: PerformanceCounter ERROR(freq)!\n");
#endif
#endif // TimeEva
}
void TimeEva::gstart(int idx) {
#if TimeEvaUse
#ifndef __GNUC__
	if (!QueryPerformanceFrequency(&mFreq))
		printf("TLibTimeEva: PerformanceCounter ERROR(freq)!\n");
	start(idx);
#endif
#endif // TimeEva
}
void TimeEva::start(int idx) {
#if TimeEvaUse
#ifndef __GNUC__
	if (mExcuteState[idx])
	{
		std::cerr << "Assertion : TimeEva::start() Count Error:Already started.[" << TM_NAME_STR[idx].c_str() << "]\n" << std::endl; \
		std::terminate();
	}
	//fprintf(stderr,"%s is already counting.", TM_NAME_STR[idx].c_str());
//assert(!mExcuteState[idx] );
	if (!QueryPerformanceCounter(&mStart[idx]))
		printf("TLibTimeEva: PerformanceCounter ERROR(Start)!\n");
	else {
#if DETAIL_MODE
		for (int i = 0; i < TM_Name_NUM; i++) { // save status
			mBreakDown_Status[idx][i] = mExcuteState[i];
		}
		mExcuteState[idx] = TRUE;
#endif
	}
#endif //__GNUC__
#endif // TimeEva
}
void TimeEva::end(int idx) {
#if TimeEvaUse
#ifndef __GNUC__
	if (!QueryPerformanceCounter(&mEnd[idx]))
		printf("TLibTimeEva: PerformanceCounter ERROR(End)!\n");
	else if (!mExcuteState[idx]) {
		std::cerr << "Assertion: TimeEva::end() count error: TimeEva::start() not started[" << TM_NAME_STR[idx].c_str() << "]\n" << std::endl; \
		std::terminate();
	}
	else
		mExcuteState[idx] = FALSE;
	mSum_time[idx] += (double)(mEnd[idx].QuadPart - mStart[idx].QuadPart) / mFreq.QuadPart;
#if DETAIL_MODE
	mExcuteNum[idx]++;
	/*
	fprintf(gfpTIME, "ed %d,(%d,%d),(%d,%d),(%d,%d)\n", idx,
		mExcuteState[0], mBreakDown_Status[idx][0],
		mExcuteState[1], mBreakDown_Status[idx][1],
		mExcuteState[2], mBreakDown_Status[idx][2]
	);
	*/
	for (int i = 0; i < TM_Name_NUM; i++)
	{
		if (mBreakDown_Status[idx][i] || mExcuteState[i]) {
			if (mBreakDown_Status[idx][i] && mExcuteState[i]) { // equal status
				if (IS_VALID(mBreakDown_time[i][idx])) {
					mBreakDown_time[i][idx] += (double)(mEnd[idx].QuadPart - mStart[idx].QuadPart) / mFreq.QuadPart;
				}
				if (IS_VALID(mBreakDown_ExcuteNum[i][idx])) {
					mBreakDown_ExcuteNum[i][idx]++;
				}
			}
			else {
				mBreakDown_time[i][idx] = -1.0; // illegal case (The exact breakdown is unknown)
				mBreakDown_ExcuteNum[i][idx] = -1; // illegal case (The exact breakdown is unknown)
			}
		}
	}
#endif
#endif //__GNUC__
#endif // TimeEva
}
double TimeEva::getTime(int idx)
{
#if TimeEvaUse
#ifdef __GNUC__
	return 0.0;
#else
	return mSum_time[idx];
#endif //__GNUC__
#else  // TimeEva
	return 0.0;
#endif // TimeEva
}
void TimeEva::DumpAll() {
#if TimeEvaUse
#ifndef __GNUC__
	int i, j;
	fprintf(gfpTIME, "ƒ‰ƒxƒ‹–¼, ŽÀs‰ñ”, ŽÀsŽžŠÔ(sec)");
	for (i = 0; i < TM_Name_NUM; i++)
	{
		fprintf(gfpTIME, ", %s(“à–ó:ŽžŠÔ), %s(“à–ó:‰ñ”)", TM_NAME_STR[i].c_str(), TM_NAME_STR[i].c_str());
	}
	fprintf(gfpTIME, "\n");
	for (i = 0; i < TM_Name_NUM; i++)
	{
		fprintf(gfpTIME, "%s,%d,%lf", TM_NAME_STR[i].c_str(), mExcuteNum[i], mSum_time[i]);
		for (j = 0; j < TM_Name_NUM; j++) {
			fprintf(gfpTIME, ",%lf,%d", mBreakDown_time[i][j], mBreakDown_ExcuteNum[i][j]);
		}
		fprintf(gfpTIME, "\n");
	}
#endif //__GNUC__
#endif // TimeEva
}
#if DETAIL_MODE
bool TimeEva::IS_VALID(double time) {
	if (time < 0.0)
		return false;
	return true;
}
bool TimeEva::IS_VALID(int num) {
	if (num < 0)
		return false;
	return true;
}
#endif
TimeEva Timeevaf;

