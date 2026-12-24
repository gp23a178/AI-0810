using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;

public class common_ray_pointer : MonoBehaviour
{
    public int sx, sy, size;
    //bool hold_black_flag = false;
    // Start is called before the first frame update

    void Start()
    {
        this.transform.localScale = new Vector3((float)0, 0, 0);
        go_global.hold_flag = false;
    }

    // Update is called once per frame
    void Update()
    {


        if (go_global.always_tm_flag) //常に手持ちから着手するゲーム
            go_global.hold_tm_flag = true;


        //go_global.hold_flag = !go_global.hold_flag;

        // コマを選択できる状態でなければ Ray を飛ばす必要がない
        if (go_global.g_status != Status.select_mov)
        {
            go_global.g_koma_sel_idx = -1;
            go_global.g_koma_sel_kt = 0;
            return;
        }

        // スクリーン位置から3Dオブジェクトに対してRay（光線）を発射
        var mouse = Mouse.current;
        if (mouse == null)
            return;
        Vector2 position = mouse.position.ReadValue();
        if (MahjongPredictionPanel.BlocksBoardPointer(position))
        {
            go_global.g_koma_sel_idx = -1;
            go_global.g_koma_sel_kt = 0;
            return;
        }
        Ray rayOrigin = Camera.main.ScreenPointToRay(position);

        // Rayがオブジェクトにヒットした場合
        if (Physics.Raycast(rayOrigin, out RaycastHit hitInfo))
        {
            for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
            {
                for (int idx = 0; idx < go_global.koma_quantity_pt; idx++) // player によって利用するコマ種類が異なる場合がある
                {
                    if (go_global.g_koma_goa[kt, idx] == hitInfo.collider.gameObject)
                    {
                        go_global.g_koma_sel_kt = kt;
                        go_global.g_koma_sel_idx = idx;
                    }
                }
            }

            if ((Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame) && go_global.g_sel_player != -1 && go_global.pointer_m0_enable_flag && go_global.g_status == Status.select_mov)
            {
                go_global.g_koma_type = go_global.g_koma_sel_kt + 1; //board と異なり koma_data は配列上とコマンド上のtypeが1違う(抽象化する場所を要工夫)
                                                                     //go_global.g_select_flag = true;
                go_global.g_gen_playmessage_flag = true;
                Debug.Log("select");
            }
        }
        else
        {
            go_global.g_koma_sel_idx = -1;
            go_global.g_koma_sel_kt = 0;
            //Debug.Log("not select");
        }

        if (Mouse.current != null && Mouse.current.rightButton.wasPressedThisFrame)
        {

        }
    }

}
