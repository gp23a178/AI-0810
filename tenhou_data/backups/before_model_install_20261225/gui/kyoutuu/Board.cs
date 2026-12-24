using System.Collections;
using System.Collections.Generic;
using UnityEngine;

using System.Net.Sockets;
using System.IO;
using System.Net;

using System;
using System.Text;
using UnityEngine.UI;
using UnityEngine.EventSystems;

public class Board : MonoBehaviour
{
    public int size; 
    public GameObject hor;
    public GameObject ver;
    public GameObject line;

    //char[] mx_i2c = new char[]{ 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I' };
    char[] mx_i2c = new char[]{ 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y','Z' };
    //char[] my_i2c = new char[]{ '0','1','2','3','4','5','6','7','8' };
    //char[] my_i2c = new char[] { '1', '2', '3', '4', '5', '6', '7', '8', '9' };
    char[] my_i2c = new char[]{ '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '1', '2', '3', '4', '5', '6' };

    //const float OA_Size = 7.2f;
    //const float HF_Size = OA_Size/2.0f;

    // Start is called before the first frame update
    void Start()
    {
        go_global.g_hf_size = go_global.g_oa_size / 2.0f;

        size = go_global.g_board_size;
        float SQ_Size = go_global.g_oa_size / (float)size;

        if (go_global.g_game_type == Constants.GT_IGO || go_global.g_game_type == Constants.GT_GOMOKU) //本当はここじゃなくて各ゲーム固有の場所でコーディングすべき
        {
            GameObject obj;
            for (float y = -go_global.g_hf_size + (SQ_Size * 0.5f); y <= (go_global.g_hf_size - SQ_Size * 0.5f); y += SQ_Size)
            {
                obj = Instantiate(hor, new Vector3(0, y, -1), Quaternion.identity);
                obj.transform.localScale = new Vector3(go_global.g_oa_size - SQ_Size, 0.05f, 1f);
            }

            for (float x = -go_global.g_hf_size + (SQ_Size * 0.5f); x <= (go_global.g_hf_size - SQ_Size * 0.5f); x += SQ_Size)
            {
                obj = Instantiate(ver, new Vector3(x, 0, -1), Quaternion.identity);
                obj.transform.localScale = new Vector3(0.05f, go_global.g_oa_size - SQ_Size, 1f);
            }
        }
        else if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS) //本当はここじゃなくて各ゲーム固有の場所でコーディングすべき
        {
            int hex_size = (size-1) / 4; //正六角形の1辺の長さ (9->2, 13->3, 17->4)
            float delta = 0.01f;
            GameObject obj;
            for (int idx = -2*hex_size + 1; idx < 2*hex_size; idx++)
            {
                float len;
                float ads_x, ads_y;

                if (idx < -hex_size)
                    len = idx + 2 * hex_size;
                else if (idx < hex_size + delta)
                    len = 2 * hex_size + Math.Abs(idx);
                else
                    len = 2 * hex_size - idx;

                float p = (float)idx;
                /* 左上-右下方向 */
                ads_x = SQ_Size / 2.0f * (float)Math.Cos(Math.PI * 120.0f / 180.0f);
                ads_y = SQ_Size / 2.0f * (float)Math.Sin(Math.PI * 120.0f / 180.0f);
                obj = Instantiate(line, new Vector3(p * SQ_Size + p * ads_x, p * ads_y, -1.0f), Quaternion.Euler(0f, 0f, 120f));
                obj.transform.localScale = new Vector3(len * SQ_Size, 0.05f, 1f);

                /* 左下-右上方向 */
                ads_x = SQ_Size / 2.0f * (float)Math.Cos(Math.PI * 60.0f / 180.0f);
                ads_y = SQ_Size / 2.0f * (float)Math.Sin(Math.PI * 60.0f / 180.0f);
                obj = Instantiate(line, new Vector3(p * SQ_Size + p * -ads_x, -p * ads_y, -1.0f), Quaternion.Euler(0f, 0f, 60f));
                obj.transform.localScale = new Vector3(len * SQ_Size, 0.05f, 1f);

                /* 横方向 */
                ads_x = SQ_Size / 2.0f * (float)Math.Cos(Math.PI * 60.0f / 180.0f);
                ads_y = SQ_Size * (float)Math.Cos(Math.PI * 30.0f / 180.0f);
                obj = Instantiate(line, new Vector3(0f, p * ads_y, -1.0f), Quaternion.Euler(0f, 0f, 0f));
                obj.transform.localScale = new Vector3(len * SQ_Size, 0.05f, 1f);
            }
        }
        else
        {
            for (int x = 0; x <= go_global.g_board_sizex; x++)
            {
                Instantiate(ver, new Vector3(-go_global.g_hf_size + (float)x * SQ_Size, 0, -1), Quaternion.identity);
            }
            for (int y = 0; y <= go_global.g_board_sizey; y++)
            {
                if ((go_global.g_game_type != Constants.GT_CONNECTFOUR) || (y <= 0))
                    Instantiate(hor, new Vector3(0, -go_global.g_hf_size + (float)y * SQ_Size, -1), Quaternion.identity);
            }
        }

        StartCoroutine(Instans_koma());
        StartCoroutine(Update_koma());
    }

    private IEnumerator Instans_koma()
    {
        while (true)
        {
            if (go_global.g_set_goa_flag)
                break;
            else
                yield return null;
        }

        float SQ_Size = go_global.g_oa_size / (float)size;

        if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
        {
            //SQ_Size = SQ_Size / (float)Math.Cos(Math.PI * 30.0f / 180.0f);
        }
        float ads_x = SQ_Size * (float)Math.Sin(Math.PI * 30.0f / 180.0f);
        float ads_y = SQ_Size * (1.0f - (float)Math.Cos(Math.PI * 30.0f / 180.0f));
        int hsize = (size - 1) / 2;

        for (int x = 0; x < go_global.g_board_sizex; x++)
        {
            for (int y = 0; y < go_global.g_board_sizey; y++)
            {
                for (int k = 0; k < go_global.koma_type_quantity; k++) // player によって利用するコマ種類が異なる場合がある
                {
                    //Debug.Log(x.ToString() + y.ToString() + k.ToString());
                    if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
                    {
                        go_global.g_goa[x, y, k] = Instantiate(go_global.g_ins_a[k], new Vector3((-go_global.g_hf_size + (x+0.5f) * SQ_Size),
                                                               (go_global.g_hf_size - (y+0.5f) * SQ_Size), -1f), Quaternion.identity) as GameObject;
                        go_global.g_goa[x, y, k].transform.localPosition +=
                            new Vector3(ads_x * (float)(y - hsize), ads_y * (float)(y - hsize), 0.0f);
                    }
                    else
                    {
                        go_global.g_goa[x, y, k] = Instantiate(go_global.g_ins_a[k], new Vector3((-go_global.g_hf_size + (x + 0.5f) * SQ_Size),
                                                               (go_global.g_hf_size - (y + 0.5f) * SQ_Size), -1f), Quaternion.identity) as GameObject;
                    }
                    go_global.g_goa[x, y, k].SetActive(false);
                }
                if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS) //現時点では他のGTと同じなので要修正
                {
                    GameObject obj = go_global.g_csa[x, y] = Instantiate(go_global.g_ins_cs, new Vector3((-go_global.g_hf_size + (x + 0.5f) * SQ_Size),
                                                                                     (go_global.g_hf_size - (y + 0.5f) * SQ_Size), -0.5f), Quaternion.identity) as GameObject;
                    obj.transform.localPosition +=
                        new Vector3(ads_x * (float)(y - hsize), ads_y * (float)(y - hsize), 0.0f);
                    obj.transform.localScale = new Vector3(SQ_Size/2.0f, SQ_Size/2.0f, 0.2f);
                }
                else
                {
                    GameObject obj = go_global.g_csa[x, y] = Instantiate(go_global.g_ins_cs, new Vector3((-go_global.g_hf_size + (x + 0.5f) * SQ_Size),
                                                                                     (go_global.g_hf_size - (y + 0.5f) * SQ_Size), -0.5f), Quaternion.identity) as GameObject;
                    obj.transform.localScale = new Vector3(SQ_Size, SQ_Size, 0.2f);
                }
            }
        }

        if (go_global.g_game_type == Constants.GT_SHOGI) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
        {
            for (int i = 0; i < Constants.TMB_width; i++)
            {
                for (int j = 0; j < Constants.TMB_height; j++)
                {
                    for (int p = 0; p < go_global.g_max_player_num; p++)
                    {
                        for (int k = 0; k <= 6; k++) //持ち駒は金まで
                        {
                            if(p==Constants._1P)
                                go_global.g_goa_tm[j*Constants.TMB_width+i, p, k] = Instantiate(go_global.g_ins_a[k], new Vector3(Constants.TMB_x0 + (i * Constants.TMB_inc), Constants.TMB_y0 - (j * Constants.TMB_inc), -1f), Quaternion.identity) as GameObject;
                            else
                                go_global.g_goa_tm[j * Constants.TMB_width + i, p, k] = Instantiate(go_global.g_ins_a[k], new Vector3(-Constants.TMB_x0 - (i * Constants.TMB_inc), -Constants.TMB_y0 + (j * Constants.TMB_inc), -1f), Quaternion.Euler(180f, 180f, 0)) as GameObject;
                        }
                    }
                }
            }
        }

        Debug.Log("koma_ins_end");
        go_global.g_instance_done_flag = true;
        yield break;
    }

    private IEnumerator Update_koma()
    {
        while (true)
        {
            if (go_global.g_instance_done_flag)
                break;
            else
                yield return null;
        }

        while (true)
        {
            int prev_x = 0, prev_y = 0, prev_kt = -1;
            int target_x = 0, target_y = 0, target_kt = -1;

            if (go_global.g_koma_data_lock_flag) //ロックされている場合は解除されるまで待機
                yield return null;

            for (int x = 0; x < go_global.g_board_sizex; x++)
            {
                for (int y = 0; y < go_global.g_board_sizey; y++)
                {
                    int pl = go_global.g_player_board[x, y]; // player は empty -1 p1 が 0
                    int ck_base = go_global.g_board[x, y] - 1; //現状は empty-1 コマありが1以上
                    int ck = ck_base;
                    if (!go_global.g_koma_type_match_flag)
                    {
                        if(pl >= Constants._1P) // (全プレイヤは同数かつ連続したktrが g_goa に割り当てられていること)
                            ck = ck_base + go_global.koma_type_quantity/go_global.g_max_player_num*pl;
                        else
                            ck = -1; // ktに一致しなければOK
                    }

                    //for (int pl = 0; pl < go_global.g_max_player_num; pl++)
                    {
                        for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
                        { // player によって利用するコマ種類が異なる場合がある

                            GameObject go = go_global.g_goa[x, y, kt];
                            bool wasActive = go.activeSelf;

                            if (ck == kt)
                            {

                                if (go_global.g_game_type == Constants.GT_CONNECTFOUR) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
                                {                                                      // 今は position の移動に関してはローカル側
                                    if (!wasActive)
                                    {
                                        Drop dp = go.GetComponent<Drop>();
                                        dp.Down();
                                    }
                                }

                                if (go_global.g_game_type == Constants.GT_OTHELLO) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
                                {
                                    Turn tn = go.GetComponent<Turn>();
                                    if (!wasActive)
                                    {
                                        go.transform.eulerAngles = go_global.g_koma_init_euler[pl];
                                        tn.Reset_turn_flag();
                                        tn.Set(pl);
                                    }
                                    else if (tn.pl != pl)
                                    {
                                        tn.Set(pl);
                                        tn.Flip();
                                    }

                                }
                                else
                                {
                                    // 毎フレーム同じ値を書き込むと Transform が無駄に dirty 化するため、変化した時だけ書き込む
                                    if (go.transform.eulerAngles != go_global.g_koma_init_euler[pl])
                                        go.transform.eulerAngles = go_global.g_koma_init_euler[pl];
                                }

                                if(!wasActive) //false->true なので移動先
                                {
                                    target_x = x;
                                    target_y = y;
                                    target_kt = kt;
                                }
                                if (!wasActive)
                                    go.SetActive(true);
                                //Debug.Log($"Active:({x}{y}) pl={pl} ck={ck}");

                                Vector3 newScale;
                                if (go_global.hold_flag && go_global.g_from_mov_x == x && go_global.g_from_mov_y == y) //コマをつかんだとき
                                {
                                    newScale = Vector3.Scale(go_global.g_scale[go_global.g_player_board[x, y]], go_global.g_lscale_ratio);
                                    //Debug.Log(go_global.g_from_mov_x.ToString() + go_global.g_from_mov_y.ToString());
                                }
                                else if (go_global.g_last_mov_x == x && go_global.g_last_mov_y == y) //コマを置いたとき
                                {
                                    newScale = Vector3.Scale(go_global.g_scale[go_global.g_player_board[x, y]], go_global.g_lscale_ratio);
                                    //Debug.Log(go_global.g_last_mov_x.ToString() + go_global.g_last_mov_y.ToString());
                                }
                                else //それ以外の通常動作
                                {
                                    newScale = go_global.g_scale[go_global.g_player_board[x,y]];
                                }
                                if (go.transform.localScale != newScale)
                                    go.transform.localScale = newScale;
                            }
                            else
                            {
                                if (wasActive && go_global.g_player_board[x, y] == -1) //true -> false かつ empty なので移動元
                                {
                                    prev_x = x;
                                    prev_y = y;
                                    prev_kt = kt;
                                }
                                if (wasActive)
                                    go.SetActive(false);
                            }
                        }
                    }
                }
            }

            if (go_global.g_game_type == Constants.GT_SHOGI) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
            {
                if (prev_kt != -1 && target_kt != -1)
                {
                    Vector3 prev_pos = go_global.g_goa[prev_x, prev_y, prev_kt].transform.localPosition;
                    Move mv = go_global.g_goa[target_x, target_y, target_kt].GetComponent<Move>();
                    if (mv != null)
                    {
                        mv.Get_Moving(prev_pos);
                    }
                    else
                    {
                        Debug.Log("GetComponet<Move> できません");
                    }
                }
            }

            for (int i = 0; i < go_global.g_board_sizex; i++)
            {
                for (int j = 0; j < go_global.g_board_sizey; j++)
                {
                    GameObject csa = go_global.g_csa[i, j];
                    bool wantActive = go_global.g_leagal_board[i, j] == 1;
                    if (csa.activeSelf != wantActive)
                        csa.SetActive(wantActive);
                }
            }

            if (go_global.g_game_type == Constants.GT_SHOGI) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
            {
                for (int tm_idx = 0; tm_idx < Constants.TMB_width* Constants.TMB_height; tm_idx++)
                {
                    for (int pl = 0; pl < go_global.g_max_player_num; pl++)
                    {
                        for (int kt = 0; kt <= 6; kt++) //持ち駒は金まで
                        {
                            GameObject tmGo = go_global.g_goa_tm[tm_idx, pl, kt];

                            if (go_global.g_koma_data[pl].Count > tm_idx) //オーバフロー防止
                            {
                                if (go_global.g_koma_data[pl][tm_idx] == kt + 1)
                                {
                                    if (!tmGo.activeSelf)
                                        tmGo.SetActive(true);

                                    Vector3 newScale;
                                    if (go_global.hold_tm_flag && tm_idx == go_global.g_hold_tm_idx && pl == go_global.g_next_player)
                                    {
                                        newScale = Vector3.Scale(go_global.g_scale[pl], go_global.g_lscale_ratio);
                                    }
                                    else
                                    {
                                        newScale = go_global.g_scale[pl];
                                    }
                                    if (tmGo.transform.localScale != newScale)
                                        tmGo.transform.localScale = newScale;
                                }
                                else
                                {
                                    if (tmGo.activeSelf)
                                        tmGo.SetActive(false);
                                }
                            }
                            else
                            {
                                if (tmGo.activeSelf)
                                    tmGo.SetActive(false);
                            }
                        }
                    }
                }
            }

            yield return null;
        }
    }

    // Update is called once per frame
    void Update()
    {
    }

}