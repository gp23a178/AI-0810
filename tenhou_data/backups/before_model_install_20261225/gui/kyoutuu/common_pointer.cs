using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using System.Net.Sockets;
using System.IO;
using System.Net;

using System;
using System.Text;
using UnityEngine.UI;

public class common_pointer : MonoBehaviour
{
    public int sx, sy, size;
    //bool hold_black_flag = false;
    // Start is called before the first frame update

    void Start()
    {
        if (!go_global.always_tm_flag) //盤面のコマを選択できるゲーム(選択前はポインタ非表示)
            this.transform.localScale = new Vector3((float)0, 0, 0);
        go_global.hold_flag = false;
        sx = go_global.g_board_sizex;
        sy = go_global.g_board_sizey;
        size = (sx > sy) ? sx : sy; // ポインタの座標計算は最大値を使う(正方形の格子)
    }

    // Update is called once per frame
    void Update()
    {

            if (go_global.always_tm_flag) //常に手持ちから着手するゲーム
                go_global.hold_tm_flag = true;

            //bool hold_black_flag = false;
            //マウス座標を取得
            Vector3 vecMouse = Mouse.current != null ? Mouse.current.position.ReadValue() : Vector3.zero;
        vecMouse.z += 5f;

            //bool hold_black_flag = false;

            Vector3 screenPos = Camera.main.ScreenToWorldPoint(vecMouse);
            transform.position = screenPos;
            //Debug.Log(vecMouse);
            //Debug.Log(screenPos);

        /*
            if (go_global.g_game_type == Constants.GT_CHECKERS && go_global.pj_sendcand_flag == true)
            {
                int px = go_global.g_last_mov_x;
                int py = go_global.g_last_mov_y;
                go_global.g_from_mov_x = px;
                go_global.g_from_mov_y = py;
                go_global.hold_flag = true;
                go_global.g_cand_flag = true;
                go_global.g_koma_type = go_global.g_board[px, py];
                go_global.pj_sendcand_flag = false;
                Debug.Log("hold for next jump" + px + py + go_global.g_koma_type);
            }
        */

        if ((Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame) && go_global.pointer_m0_enable_flag && go_global.g_status == Status.select_mov)
        {
            float posx, posy;

            if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
            {
                posx = (float)(screenPos.x / (go_global.g_oa_size / size));
                posy = (float)(-1) * (screenPos.y / (go_global.g_oa_size / size));
                posy /= (float)Math.Sin(Math.PI * 60.0f / 180.0f);
                posx -= posy * (float)Math.Cos(Math.PI * 60.0f / 180.0f);
                posy += (float)size / 2.0f;
                posx += (float)size / 2.0f;
            }
            else
            {
                posx = (float)((screenPos.x / (go_global.g_oa_size / size)) + (size / 2.0f));
                posy = (float)((-1) * (screenPos.y / (go_global.g_oa_size / size)) + (size / 2.0f));
            }

            //float posx = (float)((screenPos.x / (7.2f / size)) + (size / 2.0f));
            //float posy = (float)((-1) * (screenPos.y / (7.2f / size)) + (size / 2.0f));

            float tmx0_f = (float)((screenPos.x - (Constants.TMB_x0 - Constants.TMB_inc / 2.0)) / Constants.TMB_inc);
            float tmy0_f = (float)((screenPos.y - (Constants.TMB_y0 + Constants.TMB_inc / 2.0)) / -Constants.TMB_inc);

            //float tmx1_f = (float)((screenPos.x + (Constants.TMB_x0 - Constants.TMB_inc / 2.0)) / -Constants.TMB_inc);
            //float tmy1_f = (float)((screenPos.y + (Constants.TMB_y0 + Constants.TMB_inc / 2.0)) / Constants.TMB_inc);


            int tm0_idx = (int)tmy0_f * Constants.TMB_width + (int)tmx0_f;
            //int tm1_idx = (int)tmy1_f * Constants.TMB_width + (int)tmx1_f;

            // 1P TM範囲内かつ持ち駒選択前 (2Pは要修正)
            if (go_global.g_game_type == Constants.GT_SHOGI) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
            {
                if (tmx0_f >= 0 && tmx0_f < (float)Constants.TMB_width && tmy0_f >= 0 && tmy0_f < (float)Constants.TMB_height && go_global.hold_flag == false)
                {
                    if (go_global.hold_tm_flag == false)
                    {
                        //Debug.Log(tm0_idx);
                        //Debug.Log(tmx0_f);
                        //Debug.Log(tmy0_f);
                        if (go_global.g_koma_data[Constants._1P][tm0_idx] != 0)
                        {
                            go_global.g_from_mov_x = S_static.SConstants.TEMOCHI;
                            go_global.g_from_mov_y = S_static.SConstants.TEMOCHI;
                            go_global.hold_tm_flag = true;
                            go_global.g_koma_type = go_global.g_koma_data[go_global.g_player][tm0_idx];
                            go_global.g_hold_tm_idx = tm0_idx;
                            go_global.g_gen_candmessage_flag = true;
                            Debug.Log("grab TM");
                        }
                    }
                    else
                    {
                        go_global.g_from_mov_x = sx; //非合法手にすることで着手候補をリセット
                        go_global.g_from_mov_y = sy;
                        go_global.hold_tm_flag = false;
                        go_global.g_hold_tm_idx = -1;
                        go_global.g_gen_playmessage_flag = true;
                        Debug.Log("release TM");
                    }
                    Debug.Log("tm");
                }
            }

            if ((posx >= 0 && posx < sx) && (posy >= 0 && posy < sy) && go_global.hold_tm_flag == true)// && S_static.koma_nari_select_flag == false)
            {
                go_global.hold_tm_flag = false;
                go_global.g_mov_x = (int)posx;
                go_global.g_mov_y = (int)posy;
                //go_global.g_select_flag = true; 
                go_global.g_gen_playmessage_flag = true;
                Debug.Log("put TM");

                if (go_global.g_game_type == Constants.GT_CONNECTFOUR) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
                {                                                      //非合法手になりにくいように pos を一番上に修正
                    int y = go_global.g_mov_y;
                    for (; ; )
                    {
                        if (y >= sy - 1)
                            break;
                        else if (go_global.g_board[go_global.g_mov_x, y + 1] == 0)
                        {
                            y++;
                        }
                        else
                        {
                            break;
                        }
                    }
                    go_global.g_mov_y = y;
                }

                Debug.Log("hold tm");
            }
            else if ((posx >= 0 && posx < sx) && (posy >= 0 && posy < sy))// && S_static.koma_nari_select_flag == false)
            {
                if (go_global.hold_flag == false)
                {
                    if (go_global.g_board[(int)posx, (int)posy] != 0 && go_global.g_player_board[(int)posx, (int)posy] == go_global.g_player)
                    {
                        go_global.g_from_mov_x = (int)posx;
                        go_global.g_from_mov_y = (int)posy;
                        go_global.hold_flag = true;
                        go_global.g_gen_candmessage_flag = true;
                        go_global.g_koma_type = go_global.g_board[(int)posx, (int)posy]; // 暫定
                        Debug.Log("a");
                    }
                }
                else if (go_global.hold_flag == true)
                {
                    go_global.g_mov_x = (int)posx;
                    go_global.g_mov_y = (int)posy;
                    go_global.hold_flag = false;
                    //Debug.Log(go_global.g_mov_x);
                    //Debug.Log(go_global.g_mov_y);
                    //go_global.g_select_flag = true;
                    go_global.g_gen_playmessage_flag = true;
                    Debug.Log("c");
                }
                Debug.Log("normal");
            }
            if (!go_global.always_tm_flag) // 盤面のコマを選択できるゲーム
            {
                if (go_global.hold_flag)
                {
                    this.transform.localScale = new Vector3((float)0.7, (float)0.7, 0.2f);
                }
                else
                {
                    this.transform.localScale = new Vector3((float)0, 0, 0);
                }
            }

        }


        if (Mouse.current != null && Mouse.current.rightButton.wasPressedThisFrame)
        {
            float posx;
            float posy;

            if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
            {
                posx = (float)(screenPos.x / (go_global.g_oa_size / size));
                posy = (float)(-1) * (screenPos.y / (go_global.g_oa_size / size));
                posy /= (float)Math.Sin(Math.PI * 60.0f / 180.0f);
                posx -= posy * (float)Math.Cos(Math.PI * 60.0f / 180.0f);
                posy += (float)size / 2.0f;
                posx += (float)size / 2.0f;
            }
            else 
            {
                posx = (float)((screenPos.x / (go_global.g_oa_size / size)) + (size / 2.0f));
                posy = (float)((-1) * (screenPos.y / (go_global.g_oa_size / size)) + (size / 2.0f));
            }

            //Debug.Log($"SCpos: {screenPos}, pos:{(int)posx} {(int)posy}");
            if ((posx >= 0 && posx < sx) && (posy >= 0 && posy < sy))// && S_static.koma_nari_select_flag == false)
            {
                Debug.Log($"SCpos: {screenPos}, pos:{(int)posx} {(int)posy}, kt:{go_global.g_board[(int)posx, (int)posy]}, pn:{go_global.g_player_board[(int)posx, (int)posy]}");
            } 
            else
            {
                Debug.Log($"SCpos: {screenPos}, pos:{(int)posx} {(int)posy}");
            }

            float tmx_f = (float)((screenPos.x - (S_static.SConstants.TMB_x0 - S_static.SConstants.TMB_inc / 2.0)) / S_static.SConstants.TMB_inc);
            float tmy_f = (float)((screenPos.y - (S_static.SConstants.TMB_y0 + S_static.SConstants.TMB_inc / 2.0)) / -S_static.SConstants.TMB_inc);
            if (tmx_f >= 0 && tmx_f < (float)S_static.SConstants.TMB_width && tmy_f >= 0 && tmy_f < (float)S_static.SConstants.TMB_height)
            {
                Debug.Log($"oh TMboard: {tmx_f} {tmy_f}");
            }

            tmx_f = (float)((screenPos.x + (S_static.SConstants.TMB_x0 - S_static.SConstants.TMB_inc / 2.0)) / -S_static.SConstants.TMB_inc);
            tmy_f = (float)((screenPos.y + (S_static.SConstants.TMB_y0 + S_static.SConstants.TMB_inc / 2.0)) / S_static.SConstants.TMB_inc);
            if (tmx_f >= 0 && tmx_f < (float)S_static.SConstants.TMB_width && tmy_f >= 0 && tmy_f < (float)S_static.SConstants.TMB_height)
            {
                Debug.Log($"gyoku TMboard: {tmx_f} {tmy_f}");
            }
        }

    }
}
