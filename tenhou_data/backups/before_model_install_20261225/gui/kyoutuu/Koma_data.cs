using System.Collections;
using System.Collections.Generic;
using UnityEngine;

using System.Net.Sockets;
using System.IO;
using System.Net;

using System;
using System.Text;
using UnityEngine.UI;
using static UnityEngine.GraphicsBuffer;

public class Koma_data : MonoBehaviour
{
    public int size;
    bool set_active_flag = false;

    // カード移動アニメーション中に一時的に見せる「裏向き」の回転値。
    // このカードメッシュがどの角度で裏面を向くかは Unity 上で目視確認が必要。
    // 表面が見えてしまう場合は (0,180,0) や (0,0,180) 等に変えて調整してください。
    static readonly Vector3 CARD_BACK_EULER_WHILE_MOVING = new Vector3(180f, 0f, 0f);

    // Start is called before the first frame update
    void Start()
    {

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

        for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
        {
            for (int idx = 0; idx < go_global.koma_quantity_pt; idx++) // player によって利用するコマ種類が異なる場合がある
            {
                go_global.g_koma_goa[kt, idx] = Instantiate(go_global.g_ins_a[kt], 
                    new Vector3(-5f + 0.5f * kt, 3.0f + 0.5f * idx, -1.0f), Quaternion.identity) as GameObject;
                go_global.g_koma_goa[kt, idx].transform.localScale = go_global.g_scale[Constants._1P];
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

        int[] kidx = new int[go_global.koma_type_quantity]; //各コマ種類の何枚目の処理かを表す idx

        // diff_pos（選択によるポインティング演出の位置オフセット）を除いた「基準位置」を記憶する。
        // 基準位置が変わった＝実際にコマが移動した場合のみアニメーションし、
        // 選択のオン/オフ（diff_pos の付加・解除）ではアニメーションさせないための判定に使う。
        Vector3[,] prev_base_pos = new Vector3[go_global.koma_type_quantity, go_global.koma_quantity_pt];
        bool[,] prev_base_pos_set = new bool[go_global.koma_type_quantity, go_global.koma_quantity_pt];

        while (true)
        {
            if(go_global.g_koma_data_lock_flag) //ロックされている場合は解除されるまで待機
                yield return null;

            for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
                kidx[kt] = 0;

            int knum = 0;

            go_global.g_sel_player = -1;
            go_global.g_sel_pidx = -1;

            for (int p = 0; p < go_global.g_max_player_num; p++)
            {
                for (int idx = 0; idx < go_global.g_koma_data[p].Count; idx++)
                {
                    if (go_global.g_koma_data[p][idx] == 0)
                        break;

                    int kt = go_global.g_koma_data[p][idx] - 1;
                    if (kt >= go_global.koma_type_quantity)
                        Debug.Log("Error: kt=" + kt);
                    int current_kidx = kidx[kt];
                    kidx[kt] += 1;
                    knum++;

                    Vector3 diff_pos = go_global.g_koma_indv_pos[p, idx];
                    Vector3 diff_euler = go_global.g_koma_indv_euler[p, idx];
                    Vector3 ratio_scale = go_global.g_koma_indv_scale[p, idx];

                    if (p == go_global.g_player && kt == go_global.g_koma_sel_kt && current_kidx == go_global.g_koma_sel_idx)
                    {
                        diff_pos += go_global.g_koma_sel_pos_diff;
                        diff_euler += go_global.g_koma_sel_euler_diff;
                        ratio_scale = Vector3.Scale(ratio_scale, go_global.g_koma_sel_scale_ratio);
                        go_global.g_sel_player = p;
                        go_global.g_sel_pidx = idx;
                    }

                    if ((kt < 0 || kt >= go_global.koma_type_quantity) ||
                        (current_kidx < 0 || current_kidx >= go_global.koma_quantity_pt))
                        Debug.Log("kt=" + kt + " ckidx=" + current_kidx);

                    Vector3 prev_pos = go_global.g_koma_goa[kt, current_kidx].transform.position;
                    Vector3 base_pos = go_global.g_koma_init_pos[p] + (go_global.g_koma_inc_pos[p] * (float)idx);
                    Vector3 curr_pos = base_pos + diff_pos;

                    bool force_back_euler = false;

                    if (go_global.g_game_type == Constants.GT_POKER) //このようなゲーム特有の動作をどこまで共通コードに入れるかは要検討
                    {
                        Move_card mv = go_global.g_koma_goa[kt, current_kidx].GetComponent<Move_card>();
                        if (mv == null)
                        {
                            Debug.Log("GetComponet<Move_card> できません");
                            go_global.g_koma_goa[kt, current_kidx].transform.position = curr_pos;
                        }
                        else
                        {
                            // 基準位置（diff_pos を含まない）が変わったときだけ実際の移動と判定する。
                            // 選択のオン/オフは base_pos が同じまま diff_pos だけ変化するのでここには入らない。
                            bool base_moved = !prev_base_pos_set[kt, current_kidx] || prev_base_pos[kt, current_kidx] != base_pos;

                            if (base_moved && !mv.move_flag)
                            {
                                // アニメーション開始：目的地を curr_pos にセットしてから Get_Moving で開始位置へ戻す
                                go_global.g_koma_goa[kt, current_kidx].transform.position = curr_pos;
                                mv.Get_Moving(prev_pos);
                            }
                            else if (!mv.move_flag)
                            {
                                // アニメーション中でない場合のみ座標を直接更新（アニメーション中は Move_card.Update() に任せる）
                                go_global.g_koma_goa[kt, current_kidx].transform.position = curr_pos;
                            }

                            // 移動アニメーション中は本来の回転（表/裏の向き）にせず、常に裏向き固定にする。
                            // 「前の回転を維持」ではだめで、配られたばかりのカードや使い回された
                            // オブジェクトの残留回転が表向きのままだと移動中に絵柄が見えてしまうため。
                            // 実際の表/裏の向きは移動が完了した（move_flag が false に戻った）フレームで反映する。
                            force_back_euler = mv.move_flag;
                        }

                        prev_base_pos[kt, current_kidx] = base_pos;
                        prev_base_pos_set[kt, current_kidx] = true;
                    } else
                    {
                        go_global.g_koma_goa[kt, current_kidx].transform.position = curr_pos;
                    }

                    if (force_back_euler)
                    {
                        go_global.g_koma_goa[kt, current_kidx].transform.eulerAngles = CARD_BACK_EULER_WHILE_MOVING;
                    }
                    else
                    {
                        go_global.g_koma_goa[kt, current_kidx].transform.eulerAngles =
                            go_global.g_koma_init_euler[p] + (go_global.g_koma_inc_euler[p] * (float)idx) + diff_euler;
                    }
                    go_global.g_koma_goa[kt, current_kidx].transform.localScale = Vector3.Scale(go_global.g_scale[p], ratio_scale);
                }
            }

            
            if (set_active_flag == false && knum != 0)
            {
                for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
                {
                    for (int idx = kidx[kt]; idx < go_global.koma_quantity_pt; idx++)
                    {
                        go_global.g_koma_goa[kt, idx].SetActive(false);
                    }
                }
                set_active_flag = true;
            }

            yield return null;
        }
    }

    // Update is called once per frame
    void Update()
    {
    }

}