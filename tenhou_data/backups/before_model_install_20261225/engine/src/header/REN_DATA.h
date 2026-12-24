#pragma once

#include "OVERALL.h"
#include <bit>

#define REN_EMPTY(ren_num) (ren_num==REMPTY)
#define REN_HAVE(ren_num) (ren_num>REMPTY)


#define NEWEST_IDX_RL (ren_list.size()-1)
#define NEWEST_IDX_RM (ren_map.size()-1)

#define REMPTY 0

extern int g_ewidth_bit;
extern int g_ewidth_mask;
extern int adj_pos[8];

class REN
{
public:
	int ren_num = REMPTY;
	int pn = REMPTY;
	//マップで使う

	int Get_Ren_Size()
	{
		return (int)ren_point.size();
	}
	int Get_Ko_Size()
	{
		//return (int)ko_point.size();
		int size = 0;
		for (int y = 0; y < (int)ko_point.size(); y++) {
			size += std::popcount(ko_point[y]);
		}
		return size;
	}
	int Get_Ren_Point(int get_point)
	{
		return ren_point[get_point];
	}
	void Add_Ren_Point(int set_point)
	{
		ren_point.push_back(set_point);
	}
	void Add_Ko_Point(int pos)
	{
		ko_point[pos_to_y(pos) - 1] |= ((uint64_t)1 << pos_to_x(pos)); // メモリ量削減のためYは-1 xはbit数に余裕があるのでそのまま
		//ko_point.push_back(pos);
	}
	/*
	void del_Ko_Point(int cle_point)
	{
		ko_point[cle_point] = ko_point[ko_point.size() - 1];
		ko_point.pop_back();

		//ko_point.erase(ko_point.begin() + cle_point);
	}
	*/
	void del_Ko_Point(int pos)
	{
		ko_point[pos_to_y(pos) - 1] &= (~((uint64_t)1 << pos_to_x(pos))); // メモリ量削減のためYは-1 xはbit数に余裕があるのでそのまま
	}

	void Merge_Ren_Point(REN* merge)
	{
		ren_point.insert(
			ren_point.end(),
			merge->ren_point.begin(),
			merge->ren_point.end());
	}
	void Merge_Ko_Point(REN* merge)
	{
		/*
		ko_point.insert(
			ko_point.end(),
			merge->ko_point.begin(),
			merge->ko_point.end());
		*/
		for (int y = 0; y < (int)ko_point.size(); y++) {
			ko_point[y] |= merge->ko_point[y];
		}
	}
	void Clear_Ren_Point()
	{
		ren_point.clear();
	}
	void Clear_Ko_Point()
	{
		ko_point.clear();
	}
	void Resize_Ko_Point(int size)
	{
		ko_point.resize(size);
	}
	void Clear()
	{
		pn = REMPTY;
		ren_num = REMPTY;
		ko_point.clear();
		ren_point.clear();
	}
private:
	std::vector<uint64_t> ko_point;
	std::vector<int> ren_point;
};


class REN_DATA
{
public:

	void Print_Ren();
	REN* Get_Ren_from_pos(int pos);

	//石が置かれたときに連を作成する
	bool Set_Ren(int pos, int set_pn, int nkp[4]);
	//連の削除
	bool Clear_Ren(int cle_x, int cle_y);
	bool Clear_Ren(REN* cle_ren);
	//呼吸点の削除
	void del_Ko(REN* cle_list, int pos);
	//bool del_Ko(REN* cle_list, int pos);
	//選択した点の連を作成を開始
	//REN Make_Ren(int set_x, int set_y, int set_pn);
	//連の作成を行う
	void Merge_Ren(REN* merge_ren, REN* cle_ren);
	//コピーしたときにマップのポインターを更新しないといけないことはなくなった
	void Update_Ren();
	bool All_Clear_Ren();

	void init_ren(int width, int height) {
		rwidth = width; rheight = height; 
		ren_list.clear();
		ren_list.resize(1);
		//ren_list[0].resize((rwidth + 2) * (rheight + 2));
		//ren_list[0].resize(xy_to_pos(width + 1, height + 1)+1);
		ren_list[0].resize( width * height ); //理論上最大値は盤面より小さい
		ren_map.clear();
		ren_map.resize(1);
		//ren_map[0].resize((rwidth + 2) * (rheight + 2));
		ren_map[0].resize(xy_to_pos(width + 1, height + 1)+1);
	};

	void push() {
		ren_map.push_back(ren_map[NEWEST_IDX_RM]);
		ren_list.push_back(ren_list[NEWEST_IDX_RL]);
		//Update_Ren();
	};
	void pop() {
		ren_map.pop_back();
		ren_list.pop_back();
		//Update_Ren();
	};

	int rwidth, rheight;

private:
	REN* Get_Ren(int get_x, int get_y);
	REN* Get_Ren(int get_ren_num);
	int get_ren_map(int x, int y) { return ren_map[NEWEST_IDX_RM][xy_to_pos(x, y)]; }
	int get_ren_map(int pos) { return ren_map[NEWEST_IDX_RM][(pos)]; }
	void set_ren_map(int x, int y, int val) { ren_map[NEWEST_IDX_RM][xy_to_pos(x, y)] = val; }
	void set_ren_map(int pos, int val) { ren_map[NEWEST_IDX_RM][pos] = val; }

	vector<vector<int>> ren_map;
	vector<vector<REN>> ren_list;

};