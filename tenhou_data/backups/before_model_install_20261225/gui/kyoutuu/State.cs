#define WAIT_MODE    //コメントアウトすれば genmove 時にWAITしない

using System.Collections;
using System.Collections.Generic;
using UnityEngine;


using System;
using System.Text;
using UnityEngine.UI;

public class State : MonoBehaviour
{
    double genmove_wait = 0f;

#if WAIT_MODE
    double wait_time = 0.5f;
#endif

    // Start is called before the first frame update
    void Start()
    {
        set_state(Status.title);
        StartCoroutine(State_machine());
    }


    // Update is called once per frame
    void Update()
    {
    }

    void set_state(Status st)
    {
        go_global.g_status = st;
        //Debug.Log(go_global.status_list[go_global.status_list.Count-1] + " ⇒ " + go_global.g_status);
        Debug.Log(" ⇒ " + go_global.g_status);
        go_global.status_list.Add(st);
#if WAIT_MODE
        if (go_global.g_game_type == Constants.GT_DAIFUGO)
            wait_time = 0.1f;
        else
            wait_time = 0.5f;
#endif
    }

    private IEnumerator State_machine()
    {
        while (true)
        {
            if (go_global.g_status == Status.title)
            {
                go_global.finish_flag = false;
                go_global.g_recv_flag = false;
                go_global.g_send_flag = false;
                set_state(Status.init_board);
            }
            else if (go_global.g_status == Status.init_board)
            {
                if (go_global.g_send_flag)
                {
                    go_global.finish_state = '.'; // 暫定　本当は不要なはずなので要チェック
                    if (go_global.g_game_type == Constants.GT_OTHELLO) //現状は初期盤面の候補手表示に必要
                        go_global.g_cand_flag = true;
                    else
                        go_global.g_cand_flag = false;
                    go_global.g_no_audio_flag = true;
                    set_state(Status.recv_board);
                    go_global.g_send_flag = false; //2重発行防止のため状態遷移してからフラグを落とす
                    go_global.win_status = go_global.retry_level;
                    go_global.mov_num = 0;
                    go_global.total_leaf = 0;
                    go_global.total_etime = 0;
                    go_global.leaf = 0;
                    go_global.etime = 0;
                }
            }
            else if (go_global.g_status == Status.select_mov)
            {
                if (go_global.g_assist_flag)
                {
                    set_state(Status.send_assist);
                    go_global.g_assist_flag = false;
                }
                else if (go_global.g_select_flag)
                {
                    go_global.tutorial_clear_flag = true; //消したくない表示もあるはずなのであくまで暫定
                    set_state(Status.send_play);
                    go_global.g_select_flag = false;
                }
                else if (go_global.pass_flag)
                {
                    go_global.g_no_audio_flag = true;
                    set_state(Status.send_pass);
                    go_global.pass_flag = false;
                }
                else if (go_global.retry_flag)
                {
                    go_global.finish_state = '.';
                    go_global.finish_flag = false;
                    go_global.g_recv_flag = false;
                    go_global.g_send_flag = false;
                    set_state(Status.init_board);
                    go_global.retry_flag = false;
                }
                else if (go_global.g_cand_flag)
                {
                    go_global.g_no_audio_flag = true;
                    set_state(Status.send_cand);
                    go_global.g_cand_flag = false;
                }
            }

            else if (go_global.g_status == Status.send_play ||
                     go_global.g_status == Status.send_pass ||
                     go_global.g_status == Status.send_cand)
            {
                if (go_global.g_send_flag)
                {
                    set_state(Status.recv_board);
                    go_global.g_send_flag = false; //2重発行防止のため状態遷移してからフラグを落とす
                }
            }
            else if (go_global.g_status == Status.send_assist)
            {
                if (go_global.g_send_flag)
                {
                    set_state(Status.recv_assist);
                    go_global.g_send_flag = false; //2重発行防止のため状態遷移してからフラグを落とす
                }
            }
            else if (go_global.g_status == Status.recv_board)
            {
                if (go_global.g_recv_flag)
                {
                    if (go_global.finish_flag)
                    {
                        if ((go_global.finish_state - '0') == go_global.g_player)
                        {
                            go_global.win_status = go_global.retry_level + 1;
                            go_global.audio_win_flag = true;
                        }
                        else
                        {
                            if(go_global.g_game_type == Constants.GT_OTHELLO && go_global.retry_level == 0)
                                go_global.win_status = 3;
                            go_global.audio_lose_flag = true;
                        }
                        go_global.g_recv_flag = false;
                        set_state(Status.wait_retry);
                    }
                    else if (go_global.g_irregular_mv)
                    {
                        go_global.g_irregular_mv = false;
                        go_global.g_recv_flag = false;
                        set_state(Status.select_mov);
                    }
                    else
                    {
                        // すすめ雀では パス / ユーザの n (ロンやツモのスキップ)は無音 ロンスキップ以外はいずれ解消すべき
                        if (go_global.g_game_type == Constants.GT_SUZUMEJONG && 
                            (go_global.rcv_pass_flag || (go_global.g_last_player == go_global.g_player && go_global.g_ainfo == 'n')))
                        {
                            go_global.g_ainfo = '.';
                            //go_global.g_no_audio_flag = true;
                            go_global.rcv_pass_flag = false;
                        }
                        else if ( (go_global.g_game_type == Constants.GT_DAIFUGO) &&
                            //(!go_global.rcv_pass_flag) &&
                            (go_global.g_koma_data_extension[playing_cards.EXT_TRICK_PLAYER] != (go_global.g_last_player+1)) )
                        {
                            Debug.Log("no audio");
                            //go_global.g_no_audio_flag = true;
                        }
                        else if (!go_global.g_no_audio_flag)
                        {
                            go_global.audio_shot_flag = true;
                            //Debug.Log(!go_global.rcv_pass_flag + " " + go_global.g_koma_data_extension[playing_cards.EXT_TRICK_PLAYER] + " " + (go_global.g_last_player+1));
                            Debug.Log("shoot");
                        }
                        go_global.g_no_audio_flag = false;
                        go_global.g_recv_flag = false;
                        if (go_global.g_player == go_global.g_next_player)
                            set_state(Status.select_mov);
                        else
                        {
#if WAIT_MODE
                            genmove_wait = 0f;
#endif
                            set_state(Status.send_genmove);
                        }
                    }
                }
            }
            else if (go_global.g_status == Status.send_genmove)
            {
#if WAIT_MODE
                genmove_wait += Time.deltaTime;
#endif
                if (go_global.g_genmove_flag)
                {
#if WAIT_MODE
                    if (go_global.g_send_flag && genmove_wait > wait_time)
#else
                    if (go_global.g_send_flag)
#endif
                    {
                        go_global.g_genmove_flag = false;
                        set_state(Status.recv_board);
                        go_global.g_send_flag = false; //2重発行防止のため状態遷移してからフラグを落とす
                    }
                }
                else 
                {
                    go_global.g_gen_genmovemessage_flag = true;
                }
            }
            else if (go_global.g_status == Status.wait_retry)
            {
                if (go_global.retry_flag)
                {
                    go_global.finish_state = '.';
                    go_global.g_recv_flag = false;
                    go_global.finish_flag = false;
                    set_state(Status.init_board);
                    go_global.retry_flag = false;
                }
            }
            else if (go_global.g_status == Status.recv_assist)
            {
                if (go_global.g_recv_assist_flag)
                {
                    go_global.g_recv_assist_flag = false;
                    set_state(Status.select_mov);
                }
            }
            else
            {
                set_state(Status.select_mov);
            }
            yield return null;
        }

    }

}