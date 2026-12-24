#include"REN_DATA.h"

//連データの出力
void REN_DATA::Print_Ren()
{
	int i, j;

	for (i = 1; i <= rheight; i++)
	{
		for (j = 1; j <= rwidth; j++)
		{
			fprintf(stderr, "%4d", get_ren_map(j,i));
		}
		fprintf(stderr, "\n");
	}
	fprintf(stderr, "\n");
	/*
	for (i = 0; i <= ren_list[NEWEST_IDX_RL].size(); i++)
	{
		if (REN_HAVE(ren_list[NEWEST_IDX_RL][i].ren_num))
		{
			fprintf(stderr, "(ren_num:%d ", ren_list[NEWEST_IDX_RL][i].ren_num);
			fprintf(stderr, "rp:%d ", ren_list[NEWEST_IDX_RL][i].Get_Ren_Size());
			fprintf(stderr, "ko:%d ", ren_list[NEWEST_IDX_RL][i].Get_Ko_Size());
			fprintf(stderr, "pn:%d)", ren_list[NEWEST_IDX_RL][i].pn);
			fprintf(stderr, "\n");
		}
	}
	*/
}

//ある座標の連の取得
REN* REN_DATA::Get_Ren(int get_x, int get_y)
{
	if (get_ren_map(get_x, get_y) < 0 || get_ren_map(get_x, get_y)>= (int)ren_list[NEWEST_IDX_RL].size())
		fprintf(stderr, "Error Get_Ren(%d %d).ren_num%d(max=%d)\n", get_x, get_y, get_ren_map(get_x, get_y), (int)ren_list[NEWEST_IDX_RL].size());
	return &ren_list[NEWEST_IDX_RL][get_ren_map(get_x,get_y)];
}
//連を取得
REN* REN_DATA::Get_Ren(int get_ren_num)
{
	if (get_ren_num < 0 || get_ren_num >= (int)ren_list[NEWEST_IDX_RL].size())
		fprintf(stderr, "Error Get_Ren().ren_num%d(max=%d)\n", get_ren_num, (int)ren_list[NEWEST_IDX_RL].size());
	return &ren_list[NEWEST_IDX_RL][get_ren_num];
}

REN* REN_DATA::Get_Ren_from_pos(int pos)
{
	int ren_id = get_ren_map(pos);
	if (ren_id < 0 || ren_id >= (int)ren_list[NEWEST_IDX_RL].size())
		fprintf(stderr, "Error Get_Ren().ren_num%d(max=%d)\n", ren_id, (int)ren_list[NEWEST_IDX_RL].size());
	return &ren_list[NEWEST_IDX_RL][ren_id];
}

//連の作成
bool REN_DATA::Set_Ren(int pos, int set_pn, int nkp[4])
{
	int i;
	int sel_num = -1;
	int tmp_ren;

	REN this_ren;
	for (i = 1; i < (int)ren_list[NEWEST_IDX_RL].size(); i++)
	{
		if (REN_EMPTY(Get_Ren(i)->ren_num))
		{
			sel_num = i;
			break;
		}
	}
	if (sel_num == -1) {
		fprintf(stderr, "Error Set_Ren %d\n", sel_num);
		Print_Ren();
		return false;
	}

	Get_Ren(sel_num)->ren_num = sel_num;
	Get_Ren(sel_num)->pn = set_pn;
	Get_Ren(sel_num)->Clear_Ren_Point();
	Get_Ren(sel_num)->Add_Ren_Point(pos);
	Get_Ren(sel_num)->Clear_Ko_Point();
	Get_Ren(sel_num)->Resize_Ko_Point(rheight+1);

	set_ren_map(pos,sel_num);
	//Print_Ren();

	for (i = 0; i < 4; i++)
	{
		if (nkp[i] == EMPTY)
		{
			Get_Ren(sel_num)->Add_Ko_Point(pos + adj_pos[i]);
		}
		//Is_Storn()
		else if (REN_HAVE(get_ren_map(pos + adj_pos[i])))
		{
			del_Ko(Get_Ren(get_ren_map(pos + adj_pos[i])), pos);
		}
	}

	for (i = 0; i < 4; i++)
	{
		if (nkp[i] == set_pn)
		{
			//連番号の若い物を使う
			tmp_ren = get_ren_map(pos + adj_pos[i]);
			if (Get_Ren(sel_num)->ren_num != Get_Ren(tmp_ren)->ren_num)
			{
				if (Get_Ren(sel_num)->ren_num > Get_Ren(tmp_ren)->ren_num)
				{
					tmp_ren = sel_num;
					sel_num = get_ren_map(pos + adj_pos[i]);
				}
				Merge_Ren(Get_Ren(sel_num), Get_Ren(tmp_ren));
			}
		}
	}

	//Print_Ren();

	return true;
}

//連の削除
bool REN_DATA::Clear_Ren(REN* cle_ren)
{
	int i, j;
	REN* tmp_map;
	int ko_tmp[5];

	for (i = 0; i < cle_ren->Get_Ren_Size(); i++)
	{
		ko_tmp[0] = cle_ren->ren_num;
		ko_tmp[1] = 0;
		ko_tmp[2] = 0;
		ko_tmp[3] = 0;
		ko_tmp[4] = 0;
		int pos = cle_ren->Get_Ren_Point(i);
		//周りの連の呼吸点を増やす
		for (j = 0; j < 4; j++)
		{
			tmp_map = Get_Ren(get_ren_map( pos + adj_pos[j]));
			if (ko_tmp[0] != tmp_map->ren_num &&
				ko_tmp[1] != tmp_map->ren_num &&
				ko_tmp[2] != tmp_map->ren_num &&
				ko_tmp[3] != tmp_map->ren_num &&
				ko_tmp[4] != tmp_map->ren_num)
			{
				tmp_map->Add_Ko_Point(pos);
			}
			ko_tmp[j + 1] = tmp_map->ren_num;
		}
		//
		//fprintf(stderr, "b");
		set_ren_map(cle_ren->Get_Ren_Point(i), REMPTY);
	}
	cle_ren->Clear();

	return true;
}
bool REN_DATA::Clear_Ren(int cle_x, int cle_y)
{
	return Clear_Ren(Get_Ren(cle_x, cle_y));
}
//呼吸点の削除
void REN_DATA::del_Ko(REN* cle_list, int pos)
{
	cle_list->del_Ko_Point(pos);
}

/*
bool REN_DATA::del_Ko(REN* cle_list, int pos)
{
	int i;
	//四方向のどこかにcle_listが存在する
	for (i = 0; i < cle_list->Get_Ko_Size(); i++)
	{
		if (cle_list->Get_Ko_Point(i) == pos)
		{
			cle_list->del_Ko_Point(i);
			return true;
		}
	}
	return false;
}
*/

void REN_DATA::Update_Ren()
{
	for (int pos = 0; pos < (int)ren_map[NEWEST_IDX_RM].size(); pos++)
		ren_map[NEWEST_IDX_RM][pos] = REMPTY;

	for (int rid = 0; rid < (int)ren_list[NEWEST_IDX_RL].size(); rid++)
	{
		if (REN_HAVE(Get_Ren(rid)->ren_num))
		{
			for (int id = 0; id < (int)Get_Ren(rid)->Get_Ren_Size(); id++)
			{
				set_ren_map(Get_Ren(rid)->Get_Ren_Point(id), Get_Ren(rid)->ren_num);
			}
		}
	}

	return;
}

//連の結合
void REN_DATA::Merge_Ren(REN* merge_ren, REN* cle_ren)
{
	//結合
	for (int i = 0; i < (int)cle_ren->Get_Ren_Size(); i++)
	{
		//マップの更新
		set_ren_map(cle_ren->Get_Ren_Point(i), merge_ren->ren_num);
	}
	//
	merge_ren->Merge_Ren_Point(cle_ren);
	merge_ren->Merge_Ko_Point(cle_ren);


	//結合し終わったら古いデータを削除
	cle_ren->Clear();
}
//すべての連の削除
bool REN_DATA::All_Clear_Ren()
{
	for (int pos = 0; pos < (int)ren_map[NEWEST_IDX_RM].size(); pos++)
	{
		set_ren_map(pos,REMPTY);
	}

	for (int rid = 0; rid < (int)ren_list[NEWEST_IDX_RL].size(); rid++)
	{
		Get_Ren(rid)->ren_num = REMPTY;
	}

	return true;
}


