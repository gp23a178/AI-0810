using System.Collections;
using System.Collections.Generic;
using UnityEngine;

using System;
using System.Text;
using UnityEngine.UI;
using System.Runtime.Remoting.Messaging;

public class Mahjong : MonoBehaviour
{
    static string[] mkomasyurui_i2c = new string[]
    { "empty", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
        "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
        "tn", "nn", "sy", "pe", "hk", "ht", "ty", "--" };

    int koma_tumo = 0; //ツモ判定結果 0:通常 1:ツモる 2:ツモらない
    int koma_ron = 0; //ロン判定結果 0:通常 1:ロンする 2:ロンしない
    int koma_riichi = 0;
    int koma_kakan = 0;
    int koma_ankan = 0;
    int koma_kan = 0;
    int koma_pon = 0;
    int koma_chi = 0;
    bool use_koma_flag = false; // koma をボタン表示以外で使う時、0に戻すタイミングを待つため利用
    int id = 0; //0:通常 1:小 2:中 3:大

    public GameObject pointer;
    public Texture[] NormalmapTexture = new Texture[Constants.GT_MAHJONG_KTQ];

    public GameObject koma_object;
    public GameObject cand_masu;

    public GameObject tumo_yes;
    public GameObject tumo_no;
    public GameObject ron_yes;
    public GameObject ron_no;
    public GameObject riichi_yes;
    public GameObject riichi_no;
    public GameObject kakan_yes;
    public GameObject kakan_no;
    public GameObject ankan_yes;
    public GameObject ankan_no;
    public GameObject kan_yes;
    public GameObject kan_no;
    public GameObject pon_yes;
    public GameObject pon_no;
    public GameObject chi_yes;
    public GameObject chi_no;
    public GameObject result_close;
    public GameObject result_open;
    public GameObject result_fu;
    public GameObject result_fan;
    public GameObject fu_kihon;
    public GameObject fu_hora;
    public GameObject fu_mentu;
    public GameObject fu_janto;
    public GameObject fu_mati;
    public GameObject fu_pinhu_tumo;
    public GameObject fu_titoitu;
    public GameObject support_near_button;
    public GameObject scoring_table_button;
    public GameObject small_score;
    public GameObject medium_score;
    public GameObject large_score;

    private int[] DecodeAssistHaveFlags(int encodedFlags)
    {
        int[] assistInfo2Decoded = new int[14];

        // i=0 が MSB (5ビット目)、i=5 が LSB (0ビット目) に対応する
        for (int i = 0; i < 14; ++i)
        {
            // 抽出するビット位置: 5 - i (0から5の範囲)
            int bitPosition = 13 - i;

            // 右シフトと論理AND (& 1) で、指定されたビット位置の値を抽出する
            assistInfo2Decoded[i] = (encodedFlags >> bitPosition) & 1;
        }

        return assistInfo2Decoded;
    }


    string lastButtonPressed = "";

    public enum Yaku_M {
	    RIICHI,IPPATSU,MENZEN_TSUMO,TANYAO,PINFU,IIPEIKOU,RINSHAN_KAIHOU,CHANKAN,HAITEI_RAOYUE,HOUTEI_RAOYUI, 
	    TON, YAKUHAI, HAKU,HATSU,CHUN,DORA,URA_DORA,
	    SANSHOKU_DOUJUN,IKKI_TSUUKAN,HONCHANTAIYAO,CHIITOITSU,TOITOIHOU,SANANKOU,HONROUTOU,SANSHOKU_DOUKOU,SANKANTSU,SHOUSANGEN,DOUBLE_RIICHI,
	    HONISO,JUNCHANTAIYAO,RYANPEIKOU,CHINISO,
	    KOKUSHI_MUSOU,SUUANKOU,DAISANGEN,TSUIISO,SHOUSUUSHII,DAISUUSHII,RYUUIISO,CHINROUTOU,SUUKANTSU,CHUUREN_POUTOU,
	    TENHOU,CHIIHOU,NAGASHI_MANGAN,KOKUSHI_MUSOU13,SUUANKOU_TANKI,JUNSEI_CHUUREN_POUTOU,TOTAL
    };

    int [,] ym_param = new int [(int)Yaku_M.TOTAL+1, 5]
    {
	    {0,0,1,1,1},{0,1,1,1,1},{0,2,1,1,1},{0,3,1,1,0},{0,4,1,1,1},{0,5,1,1,1},{0,6,1,1,0},{0,7,1,1,0},{0,8,1,1,0},{0,9,1,1,0},
	    {1,0,1,1,0},{1,1,1,1,0},{1,2,1,1,0},{1,3,1,1,0},{1,4,1,1,0},{1,5,3,1,0},{1,8,4,1,1},
	    {2,0,1,2,1},{2,1,1,2,1},{2,2,1,2,1},{2,3,1,2,2},{2,4,1,2,0},{2,5,1,2,0},{2,6,1,2,0},{2,7,1,2,0},{2,8,1,2,0},{2,9,1,2,0},{2,10,1,2,2},
	    {3,0,1,3,1},{3,1,1,3,1},{3,2,1,3,3},{3,3,1,6,1},
	    {4,0,1,13,0},{4,1,1,13,0},{4,2,1,13,0},{4,3,1,13,0},{4,4,1,13,0},{4,5,1,13,0},{4,6,1,13,0},{4,7,1,13,0},{4,8,1,13,0},{4,9,1,13,0},
        {4,10,1,13,0},{4,11,1,13,0},{4,12,1,13,0},{4,13,1,13,0},{4,14,1,13,0},{4,15,1,13,0},{0,0,0,0,0}
    };

    string[] yaku_name = 
    {
        "立直","一発","門前清自摸和","断么九","平和","一盃口","嶺上開花","搶槓","海底摸月","河底撈魚",
        "東","役牌","白","發","中","ドラ","裏ドラ",
        "三色同順","一気通貫","混全帯么九","七対子","対々和","三暗刻","混老頭","三色同刻","三槓子","小三元","ダブル立直",
        "混一色","純全帯么九","二盃口","清一色",
        "国士無双","四暗刻","大三元","字一色","小四喜","大四喜","緑一色","清老頭","四槓子","九蓮宝燈",
        "天和","地和","流し満貫","国士無双十三面待ち","四暗刻単騎","純正九蓮宝燈","Unknown"
    };

    const int EXT_HORA_PLAYER = 0; //和了プレイヤ 1 なら 1P
    const int EXT_HORA_METHOD = 1; //和了プレイヤ 1 なら 1P
    const int EXT_SCORE = 2; // 上がりそうなプレイヤの得点 和了形になっている場合非ゼロ
    const int EXT_CAN_TUMO_PLAYER = 3; //ツモ和了の権利があるプレイヤ 1 なら 1P(GUI用)
    const int EXT_CAN_RON_PLAYER = 4; //ロンできるプレイヤー 1の位:1P 2の位:2P 4の位:3P 8の位:4P
    const int EXT_RONED_PLAYER = 5; //ロンされそうなプレイヤー 1 なら 1P
    const int EXT_RONED_TILE = 6; //ロン対象牌(koma_type)
    const int EXT_INSUFFICIENT_SCORE_RON = 7; //ロンするには点が足りない [n:形は揃っているがn点であるためロンするには点が足りない]
    const int EXT_YAKU_RECORD1 = 8; // 役まとめ1 [mn:刻子がm組、順子がn組]
    const int EXT_YAKU_RECORD2 = 9; // 役まとめ2 [mn:赤ドラがm個、ドラがn個]
	const int EXT_YAKU_RECORD3 = 10; // 役まとめ3
	const int EXT_YAKU_RECORD4 = 11; // 役まとめ4
	const int EXT_YAKU_RECORD5 = 12; // 役まとめ5
	const int EXT_CAN_RIICHI_PLAYER = 13; //立直できるプレイヤ
	const int EXT_RIICHIED_PLAYER_BIT = 14; //立直中のプレイヤ　1の位:1P 2の位:2P 4の位:3P 8の位:4P 一発・ダブルのフラグも兼用
	const int EXT_CAN_KAKAN_PLAYER = 15; //加槓できるプレイヤー 1 なら 1P
	const int EXT_KAKANED_PLAYER = 16; //加槓されたプレイヤ CAN_KAKANと重複するがKANなどの処理と整合性を取るため必要
	//EXT_KAKANED_TILE = 10; //加槓対象牌(koma_type) RON対象なので RONED_TILE と兼用
	const int EXT_CAN_ANKAN_PLAYER = 17; //暗槓できるプレイヤー 1 なら 1P
	const int EXT_ANKANED_PLAYER = 18; //暗槓されたプレイヤー ANKANEDと重複するがKANなどの処理と整合性を取るため必要
	const int EXT_ANKANED_TILE = 19; //暗槓対象牌(koma_type) RON対象ではないので独立したパラメータ
	const int EXT_CAN_KAN_PLAYER = 20; //槓できるプレイヤー 1 なら 1P
	const int EXT_KANED_PLAYER = 21; //カンされそうなプレイヤー 1 なら 1P
	const int EXT_CAN_PON_PLAYER = 22; //ポンできるプレイヤー 1 なら 1P
	const int EXT_PONED_PLAYER = 23; //ポンされそうなプレイヤー 1 なら 1P
	const int EXT_CAN_CHI_PLAYER = 24; //チーできるプレイヤー 1 なら 1P
	const int EXT_CHIED_PLAYER = 25; //チーされそうなプレイヤー 1 なら 1P

    public Text yama_count;
    public Text dora;
    public Image tumo_haikei;
    public Image ron_haikei;
    public Image syuukyoku_result;
    public Image fu_haikei;
    public Image support_near_complete_haikei;
    public Image point_table_haikei;
    public Text m_Finishw;
    public Text m_Finishw_fan_count;
    public Text m_Finish_fu;
    public Text m_Finish_fu_count;
    public Text fu_explanation;
    public Text support_near_text;
    public Text hora_cord_1P;
    public Text hora_cord_2P;
    public Text riichi_cord;
    public Text no_valid_hands_tumo;
    public Text no_valid_hands_ron;
    public Text point_table;
    public Text insufficient_score_tumo;
    public Text insufficient_score_ron;
    public Text m_Assist;
    public Text chose_assist;

    private RectTransform fan_RectTransform;
    private Vector3 fan_originalPosition;

    public float timer = 0.0f;
    bool hora_process_flag = false;

    const float SMALL = 0.8f; // 1P以外のコマの縮小率
    const float SMALLD = 1.0f; // ドラコマの縮小率
    const float SCALE_X = 0.30f;
    const float SCALE_Y = 0.43f;
    const float SCALE_Z = 0.23f;
    const float GAP = SCALE_X/3f;   // ツモしたコマと他のコマの隙間
    const float BOARD_TOP = -0.5f;

    private int[] riichi_state = new int[4];

    private int selected_assist_id = 0; // 0: OFF, 1: small, 2: medium, 3: large
    private bool assist_message_sent_on_turn = false; // 各ターンでメッセージを送信済みか

    public GameObject[,] koma_goa_assist; // コマのゲームオブジェクト用配列 [koma_type_quantitiy,idx]

    // assist 牌を暗くするために利用
    public GameObject maskpf;
    public GameObject[] mask;
    public bool assist_enable = false;

    public GameObject maskpf2;
    public GameObject[] mask2;

    public Vector3[] init_mask2_pos = new Vector3[14];

    // Start is called before the first frame update
    void Start()
    {
        gameObject.AddComponent<MahjongPredictionPanel>();
        for (int i = 0; i < Constants.GT_MAHJONG_KTQ; i++)
            go_global.g_ins_a[i] = koma_object;

        go_global.g_ins_cs = cand_masu;
        go_global.g_set_goa_flag = true; // 

        //選択したコマのサイズ比・回転とPos変位
        go_global.g_koma_sel_pos_diff = new Vector3(0f, SCALE_Y/4, 0f);
        go_global.g_koma_sel_euler_diff = new Vector3(0f, 0f, 0f);
        go_global.g_koma_sel_scale_ratio = new Vector3(1.0f, 1.0f, 1.0f);

        Instantiate(pointer, new Vector3(0.0f, 0.0f, -2.0f), Quaternion.identity);

        StartCoroutine(Paste_Tex());

        init_trans();

        button_Inactive();
        //support_near_button.SetActive(true);
        scoring_table_button.SetActive(false);

        //初期設定
        tumo_haikei.enabled = false;
        dora.enabled = true;
        ron_haikei.enabled = false;
        syuukyoku_result.enabled = false;
        fu_haikei.enabled = false;
        //support_near_complete_haikei.enabled = false;
        support_near_complete_haikei.enabled = true;
        assist_enable = false;

        point_table_haikei.enabled = false;
        m_Finishw.text = "";
        m_Finishw_fan_count.text = "";
        m_Finish_fu.text = "";
        m_Finish_fu_count.text = "";
        fu_explanation.text = "";
        support_near_text.text = "";
        //support_near_text.enabled = false;
        support_near_text.enabled = true;
        point_table.enabled = false;
        yama_count.text = "";
        hora_cord_1P.text = "";
        hora_cord_2P.text = "";
        riichi_cord.text = "";
        lastButtonPressed = "";
        tumo_haikei.enabled = false;
        ron_haikei.enabled = false;
        no_valid_hands_tumo.text = "";
        no_valid_hands_ron.text = "";

        koma_goa_assist = new GameObject[go_global.koma_type_quantity, go_global.koma_quantity_pt];
        for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
        {
            for (int idx = 0; idx < go_global.koma_quantity_pt; idx++)
            {
                koma_goa_assist[kt, idx] = Instantiate(go_global.g_ins_a[kt],
                    new Vector3(2f + 0.2f * kt, 0.8f * idx, -1.0f), Quaternion.identity) as GameObject;
                koma_goa_assist[kt, idx].transform.localScale = go_global.g_scale[Constants._2P];
                koma_goa_assist[kt, idx].transform.eulerAngles += new Vector3(-47f, 0f, 0f);
                //koma_goa_assist[kt, idx].SetActive(false);
            }
        }
        for (int idx = 0; idx < Constants.B_ASSIST_NUM; idx++)
        {
            go_global.assist_param[idx] = -1;
        }
        Debug.Log("playe_num = " + go_global.g_player_num);

        mask = new GameObject[14];
        for (int idx = 0; idx < 14; idx++)
        {
            mask[idx] = Instantiate(maskpf, new Vector3(-1.6f + 0.24f * idx, -3.3f, -1.15f), Quaternion.identity) as GameObject;
            mask[idx].transform.localScale = new Vector3(SCALE_X * SMALL, SCALE_Y * SMALL, 0.03f);
            mask[idx].transform.eulerAngles += new Vector3(-47f, 0f, 0f);
            mask[idx].SetActive(false);
        }

        float x_base = SCALE_X * -7f + SCALE_X * 14; // 14枚目の位置から開始する場合 (idx=0からの通算で14枚目)
        //float y_base = SCALE_Y * SMALL * -(from_center1 - 0.5f);
        //float z_base = BOARD_TOP - SCALE_Z;

        mask2 = new GameObject[14];
        for (int idx = 0; idx < 14; idx++)
        {
            float x_pos = x_base-4.20f + SCALE_X * idx;
            if (idx == 13)
            {
                x_pos += GAP;
            }
            float y_pos = -2.68f;
            float z_pos = -0.87f;

            init_mask2_pos[idx] = new Vector3(x_pos, y_pos, z_pos);

            mask2[idx] = Instantiate(maskpf2, init_mask2_pos[idx], Quaternion.identity) as GameObject;
            mask2[idx].transform.localScale = new Vector3(SCALE_X, SCALE_Y, 0.03f);
            mask2[idx].transform.eulerAngles += new Vector3(-47f, 0f, 0f);
            mask2[idx].SetActive(false);
        }

        string[,] tableData = {
            { "符/翻", "1翻", "2翻", "3翻", "4翻" },
            { "20符", "300/500", "700/1300", "1300/2600", "2600/5200" },
            { "30符", "500/1000", "1000/2000", "2000/3900", "3900/7700" },
            { "40符", "700/1300", "1300/2600", "2600/5200", "5200/10400" },
            { "50符", "800/1600", "1600/3200", "3200/6400", "6400/12800" },
            { "60符", "1000/2000", "2000/3900", "3900/7700", "7700/15400" },
            { "70符", "1200/2300", "2300/4500", "4500/8900", "8900/17700" },
            { "80符", "1300/2600", "2600/5200", "5200/10400", "10400/20800" },
            { "90符", "1500/2900", "2900/5800", "5800/11600", "11600/23200" },
            { "100符", "1600/3200", "3200/6400", "6400/12800", "12800/25600" },
            { "110符", "1800/3600", "3600/7100", "7100/14200", "14200/28400" }
        };

        string tableContent = "";

        for (int i = 0; i < tableData.GetLength(0); i++)
        {
            for (int j = 0; j < tableData.GetLength(1); j++)
            {
                tableContent += tableData[i, j] + "\t";
            }
            tableContent += "\n";
        }

        point_table.text = tableContent;
        if (m_Finishw_fan_count != null)
        {
            fan_RectTransform = m_Finishw_fan_count.GetComponent<RectTransform>();
            fan_originalPosition = fan_RectTransform.localPosition; // 初期位置を記録
        }
        //StartCoroutine(gen_assistmessage());
    }


    public void KAWA_adjustment(int KAWA_player, int max_width, int sign_x, int sign_y)
    {
        int max_idx = go_global.koma_quantity_pt * go_global.koma_type_quantity / go_global.g_player_num;

        for (int idx = 0; idx < max_idx; idx++)
        {
            int num_row = idx / max_width;
            go_global.g_koma_indv_pos[KAWA_player, idx] = new Vector3( SCALE_X * SMALL * max_width * num_row * sign_x, SCALE_Y*SMALL* num_row * sign_y, 0f);
            go_global.g_koma_indv_euler[KAWA_player, idx] = new Vector3(0f, 0f, 0f);
        }
    }

    public void KAWA_adjustment2(int KAWA_player, int max_width, int sign_x, int sign_y)
    {
        int max_idx = go_global.koma_quantity_pt * go_global.koma_type_quantity / go_global.g_player_num;

        for (int idx = 0; idx < max_idx; idx++)
        {
            int num_row = idx / max_width;
            go_global.g_koma_indv_pos[KAWA_player, idx] = new Vector3(SCALE_Y * SMALL * num_row * sign_y, SCALE_X * SMALL * max_width * num_row * sign_x, 0f);
            go_global.g_koma_indv_euler[KAWA_player, idx] = new Vector3(0f, 0f, 0f);
        }
    }
    public void FURO_adjustment(int player)
    {
        int arrange_state, arrange_rotate;
        int furo_p;

        furo_p = Constants.FURO_1P + player;

        for (int idx = 0; idx < go_global.g_koma_data[furo_p].Count; idx++)
        {
            go_global.g_koma_indv_euler[furo_p, idx] = new Vector3(0f, 0, 0f);
            go_global.g_koma_indv_pos[furo_p, idx] = new Vector3(0f, 0, 0f);
        }
        for (int idx = 0; idx < go_global.g_koma_data[furo_p].Count; idx++)
        {
            //Debug.Log("FURO_ADJ" + furo_p + " " + idx + " " + go_global.g_koma_data_status[furo_p][idx]);
            if (go_global.g_koma_data_status[furo_p][idx] != 0)
            {
                arrange_state = go_global.g_koma_data_status[furo_p][idx] & 0xf;
                arrange_rotate = go_global.g_koma_data_status[furo_p][idx] >> 4;
                if (arrange_rotate == 1)
                { // LAND_SCAPE
                    go_global.g_koma_indv_euler[furo_p, idx] = new Vector3(0f, 0, 90f);
                    if (arrange_state == 0)
                    {// KAKAN対象牌
                        go_global.g_koma_indv_pos[furo_p, idx] += inc_posx(player, -(SCALE_Y - SCALE_X) * SMALL / 2 + SCALE_Y * SMALL);
                        go_global.g_koma_indv_pos[furo_p, idx] += inc_posy(player, -(SCALE_Y - SCALE_X) * SMALL / 2 + SCALE_X * SMALL);
                        for (int idx2 = idx + 1; idx2 < 16; idx2++) // 16は理論上の最大副露数
                        {
                            go_global.g_koma_indv_pos[furo_p, idx2] += inc_posx(player, SCALE_X * SMALL);
                        }
                    }
                    else
                    {
                        go_global.g_koma_indv_pos[furo_p, idx] += inc_posx(player, -(SCALE_Y - SCALE_X) * SMALL / 2);
                        go_global.g_koma_indv_pos[furo_p, idx] += inc_posy(player, -(SCALE_Y - SCALE_X) * SMALL / 2);
                        for (int idx2 = idx + 1; idx2 < 16; idx2++) // 16は理論上の最大副露数
                        {
                            go_global.g_koma_indv_pos[furo_p, idx2] += inc_posx(player, -(SCALE_Y - SCALE_X) * SMALL);
                        }
                    }
                }
                else if (arrange_rotate == 2) // FACE_DOWN
                    go_global.g_koma_indv_euler[furo_p, idx] = new Vector3(0f, 180, 0f);
            }
        }
    }

    private IEnumerator chi_adjustment(int player)
    {
        int sel_kt = 0;
        int target_kt = 0;

        while (true)
        {
            sel_kt = go_global.g_koma_sel_kt + 1; // g_koma_sel_kt は通常値から-1されている

            if (koma_chi != 0)
            {
                use_koma_flag = false; //利用完了
                for (int idx = 0; idx < go_global.g_koma_data[player].Count; ++idx)
                {
                    go_global.g_koma_indv_pos[player, idx] = inc_posy(player, 0);
                }
                go_global.g_koma_sel_pos_diff = new Vector3(0f, SCALE_Y / 4, 0f);

                yield break;
            }
            if (go_global.g_sel_player != -1 && go_global.g_sel_pidx != -1)
            {
                if (go_global.g_koma_data_extension[EXT_RONED_TILE] == sel_kt + 2)
                    target_kt = sel_kt + 1;
                else if (go_global.g_koma_data_extension[EXT_RONED_TILE] == sel_kt + 1)
                    target_kt = sel_kt + 2;
                else if (go_global.g_koma_data_extension[EXT_RONED_TILE] == sel_kt - 1)
                    target_kt = sel_kt - 2;
                else if (go_global.g_koma_data_extension[EXT_RONED_TILE] == sel_kt - 2)
                    target_kt = sel_kt - 1;
                else
                    target_kt = 0;

                if ((go_global.g_koma_data_extension[EXT_RONED_TILE] - 1) / 9 != (sel_kt - 1) / 9) //同じ数牌じゃない
                    target_kt = 0;
                if ((go_global.g_koma_data_extension[EXT_RONED_TILE] - 1) / 9 != (target_kt - 1) / 9) //同じ数牌じゃない
                    target_kt = 0;
                //Debug.Log(go_global.g_koma_data_extension[EXT_RONED_TILE] + " " + sel_kt + " " + target_kt);

                int target_idx = -1;
                for (int idx = 0; idx < go_global.g_koma_data[player].Count; ++idx)
                {
                    if (go_global.g_koma_data[player][idx] == target_kt)
                    {
                        target_idx = idx;
                        break;
                    }
                }

                //Debug.Log(go_global.g_koma_data_extension[EXT_RONED_TILE] + " " + sel_kt + " " + target_kt + " " + target_idx);

                for (int idx = 0; idx < go_global.g_koma_data[player].Count; ++idx)
                {
                    go_global.g_koma_indv_pos[player, idx] = inc_posy(player, 0);
                }
                if (target_idx == -1)
                {
                    go_global.g_koma_sel_pos_diff = new Vector3(0f, 0f, 0f);
                }
                else
                {
                    go_global.g_koma_sel_pos_diff = new Vector3(0f, SCALE_Y / 4, 0f);
                    go_global.g_koma_indv_pos[player, target_idx] = inc_posy(player, SCALE_Y / 4);
                }
            }

            yield return null;
        }
    }

    //右に動かす
    //P1 +x  P2 +y P3 -x P4 -y
    public Vector3 inc_posx(int player, float inc_x_pos)
    {
        if (player == Constants._1P)
            return new Vector3(inc_x_pos, 0f, 0f);
        else if (player == Constants._2P){
            if(go_global.g_player_num == 2)
                return new Vector3(-inc_x_pos, 0f, 0f);
            else
                return new Vector3(0f, inc_x_pos, 0f);
        }
        else if (player == Constants._3P)
            return new Vector3(-inc_x_pos, 0f, 0f);
        else if (player == Constants._4P)
            return new Vector3(0, -inc_x_pos, 0f);
        else
        {
            Debug.Log("Error: player" + player);
            return new Vector3(0f, 0f, 0f);
        }
            
    }

    //上に動かす
    //P1 +y  P2 -x P3 -y P4 +x
    public Vector3 inc_posy(int player, float inc_y_pos)
    {
        if (player == Constants._1P)
            return new Vector3(0f, inc_y_pos, 0f);
        else if (player == Constants._2P)
        {
            if (go_global.g_player_num == 2)
                return new Vector3(0f, -inc_y_pos, 0f);
            else
                return new Vector3(-inc_y_pos, 0f, 0f);
        }
        else if (player == Constants._3P)
            return new Vector3(0f, -inc_y_pos, 0f);
        else if (player == Constants._4P)
            return new Vector3(inc_y_pos, 0f, 0f);
        else
        {
            Debug.Log("Error: player" + player);
            return new Vector3(0f, 0f, 0f);
        }
    }

    private IEnumerator KAWA_adjustment_riichi(int player, int max_width)
    {
        int rstate = 1;
        float rtimer = 0f;
        float distans_ypos = -300f;
        Vector3 offset = new Vector3(0f, 100f, 0f);

        while (true)
        {
            if (rstate == 3)
                yield break;
            else if (rstate == 1)
            {
                rstate = 2;
                int kplayer = Constants.KAWA_1P + player;
                int cur_idx = go_global.g_koma_data[kplayer].Count - 1;
                int max_idx = (cur_idx / max_width + 1) * max_width;

                go_global.g_koma_indv_euler[kplayer, cur_idx] = new Vector3(0f, 0, 90f);
                go_global.g_koma_indv_pos[kplayer, cur_idx] += inc_posx(player, (SCALE_Y - SCALE_X) * SMALL / 2);
                go_global.g_koma_indv_pos[kplayer, cur_idx] += inc_posy(player, -(SCALE_Y - SCALE_X) * SMALL / 2);

                for (int idx = cur_idx + 1; idx < max_idx; idx++)
                {
                    go_global.g_koma_indv_pos[kplayer, idx] = go_global.g_koma_indv_pos[kplayer, idx] + inc_posx(player, (SCALE_Y - SCALE_X) * SMALL);
                }
                riichi_cord.text = "立直";
                riichi_cord.transform.localPosition = inc_posy(player, distans_ypos) + offset;

                if (player == go_global.g_player)
                    riichi_cord.color = new Color32(255, 0, 0, 255);
                else
                    riichi_cord.color = new Color32(0, 0, 255, 255);
            }
            else if (rstate == 2)//一度だけ1秒間表示
            {
                rtimer += Time.deltaTime;
                if (rtimer >= 1.0f)
                {
                    Debug.Log("1秒経過しました");
                    rstate = 3;
                    if(riichi_cord.transform.localPosition == (inc_posy(player, distans_ypos) + offset))
                        riichi_cord.text = "";
                }
            }
            yield return null;
        }
    }


    private IEnumerator hora_process()
    {
        Debug.Log("終局処理" + go_global.finish_state);
        float htimer = 0f;
        
        bool win_flag = false;
        if ((go_global.finish_state - '0') == go_global.g_player)
            win_flag = true;

        if (go_global.finish_state != 'e')
        {
            if (win_flag)
            { // 現状は player == 1Pが前提
                go_global.g_koma_init_pos[Constants._1P].x = -1.71f;
                go_global.g_koma_init_pos[Constants._1P].y = -3.0f;
                go_global.g_koma_inc_pos[Constants._1P].x = 0.41f * 0.65f;
                go_global.g_scale[Constants._1P] = new Vector3(0.3f * 0.85f, 0.43f * 0.85f, 0.23f * 0.6f);
                go_global.g_lpos_diff = new Vector3(0.1f, 0f, 0f);
                go_global.g_koma_init_euler[Constants._1P] = new Vector3(-90f, 0f, 0f);
                go_global.g_koma_indv_pos[Constants._1P, 13] = new Vector3(0.1f, 0f, 0f);
            }


            if (go_global.g_koma_data_extension[EXT_HORA_METHOD] == 2)
            {
                hora_cord_1P.text = "ロン!!";
                if (win_flag)
                    hora_cord_1P.color = new Color32(255, 0, 0, 255);
                else
                    hora_cord_1P.color = new Color32(0, 0, 255, 255);
            }
            else if (go_global.g_koma_data_extension[EXT_HORA_METHOD] == 1)
            {
                hora_cord_1P.text = "ツモ!!";
                if (win_flag)
                    hora_cord_1P.color = new Color32(255, 0, 0, 255);
                else
                    hora_cord_1P.color = new Color32(0, 0, 255, 255);
            }
            else hora_cord_1P.text = "";
            if (go_global.g_koma_data_extension[EXT_HORA_PLAYER] != 0)
            {
                while(htimer < 1.7f)
                {
                    htimer += Time.deltaTime;
                    yield return null;
                }
                Debug.Log("2秒経過しました");
            }

            int value, point;
            int win_player = go_global.finish_state - '0';
            //和了ったとき牌を倒す
            if (win_player == Constants._1P)
            {
                go_global.g_koma_init_pos[Constants._1P].y = -2.8f;
                go_global.g_koma_init_pos[Constants._1P].z = -0.62f;
                go_global.g_koma_init_euler[Constants._1P] = new Vector3(0f, 0f, 0f);
            }
            else if (win_player == Constants._2P)
            {
                if (go_global.g_player_num != 2)
                {
                    go_global.g_koma_init_euler[Constants._2P] = new Vector3(0f, 0f, 90f);
                    go_global.g_koma_inc_pos[Constants._2P] = new Vector3(0f, SCALE_X, 0f);
                }
                else
                {
                    go_global.g_koma_init_euler[Constants._2P] = new Vector3(0f, 0f, 180f);
                    go_global.g_koma_inc_pos[Constants._2P] = new Vector3(-SCALE_X, 0f, 0f);
                }
                go_global.g_scale[Constants._2P] = new Vector3(SCALE_X, SCALE_Y, SCALE_Z);
            }
            else if (win_player == Constants._3P)
            {
                go_global.g_koma_init_euler[Constants._3P] = new Vector3(0f, 0f, 180f);
                go_global.g_scale[Constants._3P] = new Vector3(SCALE_X, SCALE_Y, SCALE_Z);
                go_global.g_koma_inc_pos[Constants._3P] = new Vector3(-SCALE_X, 0f, 0f);
            }
            else if (win_player == Constants._4P)
            {
                go_global.g_koma_init_euler[Constants._4P] = new Vector3(0f, 0f, -90f);
                go_global.g_scale[Constants._4P] = new Vector3(SCALE_X, SCALE_Y, SCALE_Z);
                go_global.g_koma_inc_pos[Constants._4P] = new Vector3(0f, -SCALE_X, 0f);
            }

            if (win_flag)
            {
                m_Finishw.color = Color.red;
                m_Finishw.text = "<size=90>1P 勝利!!</size>";
            }
            else
            {
                m_Finishw.color = Color.blue;
                m_Finishw.text = "<size=90>敗北。。";
                if (go_global.g_koma_data_extension[EXT_HORA_METHOD] == 1)
                    m_Finishw.text = m_Finishw.text + (win_player + 1) + "Pツモ</size>";
                else
                    m_Finishw.text = m_Finishw.text + (win_player + 1) + "Pロン</size>";
            }


            foreach (Yaku_M yk in Enum.GetValues(typeof(Yaku_M)))
            {
                value = get_yaku_value(yk);

                if (is_menzen(win_player))
                {
                    point = ym_param[(int)yk, 3];
                }
                else
                {
                    point = ym_param[(int)yk, 3] - ym_param[(int)yk, 4];
                }

                if (value != 0)
                {
                    if (ym_param[(int)yk, 3] >= 13)
                    {
                        if (win_flag)
                            m_Finishw.text = m_Finishw.text + "<color=#E0115F>";
                        else
                            m_Finishw.text = m_Finishw.text + "<color=#843779>";
                    }
                    m_Finishw.text = "\n" + m_Finishw.text + "\n" + yaku_name[(int)yk] + "        ";
                    m_Finishw_fan_count.text = "\n" + m_Finishw_fan_count.text + "\n" + point * value + "翻";
                    fan_RectTransform.localPosition = fan_originalPosition + new Vector3(100, 0, 0);
                    if (ym_param[(int)yk, 3] >= 13)
                    {
                        m_Finishw.text = m_Finishw.text + "</color>";
                    }

                    if(yk == Yaku_M.RIICHI || yk == Yaku_M.DOUBLE_RIICHI) //裏ドラ表示
                    {
                        Debug.Log("裏ドラ表示");
                        int uidx_st = 9 - 2*go_global.g_koma_data[Constants.DORA].Count;
                        for (int idx = 0; idx < go_global.g_koma_data[Constants.DORA].Count; ++idx)
                        {
                            int uidx = 9 - go_global.g_koma_data[Constants.DORA].Count - idx;
                            go_global.g_koma_indv_pos[Constants.WANPAI, uidx] = new Vector3(-SCALE_X*uidx_st, 0f, BOARD_TOP - SCALE_Z * SMALLD);
                            //go_global.g_koma_indv_pos[Constants.WANPAI, 0] = new Vector3(0f, 0f, BOARD_TOP - SCALE_Z * SMALLD);
                        }
                    }
                }

            }
            m_Finishw.text = "\n" + m_Finishw.text + "\n" + "合計";
            m_Finishw_fan_count.text = "\n" + m_Finishw_fan_count.text + "\n" + go_global.g_koma_data_extension[EXT_SCORE] + "翻";
            /*
            if (get_yaku_value(Yaku_M.RIICHI) != 0)
            {
                m_Finishw.text = "\n" + m_Finishw.text + "\n立直        ";
                m_Finishw_fan_count.text = "\n" + m_Finishw_fan_count.text + "\n1翻";
            }
            if (get_yaku_value(Yaku_M.DOUBLE_RIICHI) != 0)
            {
                m_Finishw.text = "\n" + m_Finishw.text + "\nダブル立直        ";
                m_Finishw_fan_count.text = "\n" + m_Finishw_fan_count.text + "\n2翻";
                fan_RectTransform.localPosition = fan_originalPosition + new Vector3(100, 0, 0); // 右に100ずらす
            }

            if (win_flag)
                m_Finishw.text = m_Finishw.text + "<color=#E0115F>";
            else
                m_Finishw.text = m_Finishw.text + "<color=#843779>";

            m_Finishw.text = m_Finishw.text + "</color>";
            */


            /* 得点表示は未対応
            if (go_global.g_koma_data_extension[EXT_POINT_TUMO] != 0)
            {
                point = go_global.g_koma_data_extension[EXT_POINT_TUMO] * 100;
            }
            else if (go_global.g_koma_data_extension[EXT_POINT_RON1] != 0)
            {
                point = go_global.g_koma_data_extension[EXT_POINT_RON1] * 100;
            }
            if (point == 8000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　満貫\n" + point + "点!!!";
            else if (point == 12000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　跳満\n" + point + "点!!!";
            else if (point == 16000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　倍満\n" + point + "点!!!";
            else if (point == 24000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　三倍満\n" + point + "点!!!";
            else if (point == 32000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　役満\n" + point + "点!!!";
            else if (point == 64000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　二倍役満\n" + point + "点!!!";
            else if (point == 96000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　三倍役満\n" + point + "点!!!";
            else if (point == 128000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　四倍役満\n" + point + "点!!!";
            else if (point == 160000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　五倍役満\n" + point + "点!!!";
            else if (point == 192000)
                m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻　六倍役満\n" + point + "点!!!";
            else m_Finishw.text = "\n\n" + m_Finishw.text + "\n\n" + go_global.g_koma_data_extension[EXT_fu] + "符" + go_global.g_koma_data_extension[EXT_fan] + "翻\n" + point + "点!!!";

            m_Finish_fu.text = "<size=60>符計算</size>\n";
            if (go_global.g_koma_data_extension[EXT_fu] == 20)
            {
                m_Finish_fu.text = m_Finish_fu.text + "平和ツモ　　";
                m_Finish_fu_count.text = m_Finish_fu_count.text + "20符";
            }
            else if (go_global.g_koma_data_extension[EXT_fu] == 25)
            {
                m_Finish_fu.text = m_Finish_fu.text + "七対子　";
                m_Finish_fu_count.text = m_Finish_fu_count.text + "25符";
            }
            else
            {
                m_Finish_fu.text = m_Finish_fu.text + "基本符　　\n和了り方　　\n面子の種類　　\n雀頭の種類　　\n待ちの形　　";
                m_Finish_fu_count.text = m_Finish_fu_count.text + "20符\n" + go_global.g_koma_data_extension[EXT_FU_RECORD3] + "符\n" + go_global.g_koma_data_extension[EXT_FU_RECORD2] + "符\n" + go_global.g_koma_data_extension[EXT_FU_RECORD1] % 10 + "符\n" + go_global.g_koma_data_extension[EXT_FU_RECORD1] / 10 % 10 + "符";
            }
            m_Finish_fu.color = new Color(255f / 255f, 0f / 255f, 0f / 255f);
            m_Finish_fu_count.color = new Color(255f / 255f, 0f / 255f, 0f / 255f);
            */

            hora_cord_1P.text = "";
            m_Finishw.enabled = true;
            m_Finishw_fan_count.enabled = true;
            syuukyoku_result.enabled = true;
            result_close.SetActive(true);
            result_fu.SetActive(true);
        }
        else //if (go_global.finish_state == 'e')
        {
            while (htimer < 0.1f)
            {
                htimer += Time.deltaTime;
                yield return null;
            }
            Debug.Log("0.1秒経過しました");
            m_Finishw.color = Color.white;
            m_Finishw.text = "<size=70>流局</size>";
            m_Finishw.enabled = true;
            syuukyoku_result.enabled = true;
            result_close.SetActive(true);
        }
        yield break;
    }


    void Update()
    {
        if (go_global.g_koma_data_lock_flag || go_global.g_koma_data_extension.Count == 0)
            return;

        if (go_global.g_next_player == go_global.g_player && // 自分の手番である
        selected_assist_id != 0 && // アシストが選択されている
        !assist_message_sent_on_turn) // 今ターンではまだ送信していない
        {
            // gen_assistmessage()が参照できるように id を設定し、コルーチンを開始
            id = selected_assist_id;
            StartCoroutine(gen_assistmessage());
        }

        float[] KAWA_zahyou_1 = { 6.0f, -0.39f, 12.0f, -0.78f, 18.0f, -1.17f, 17.5f, -0.0f, 23.5f, -0.39f, 29.5f, -0.78f, 35.5f, -1.17f };
        float[] KAWA_zahyou_2 = { 6.0f, 0.39f, 12.0f, 0.78f, 18.0f, 1.17f, 17.5f, 0.0f, 23.5f, 0.39f, 29.5f, 0.78f, 35.5f, 1.17f };
        if (go_global.retry_flag)
        {
            button_Inactive();
            //support_near_button.SetActive(true);
            syuukyoku_result.enabled = false;
            fu_haikei.enabled = false;
            //support_near_complete_haikei.enabled = false;
            point_table_haikei.enabled = false;
            m_Finishw.enabled = false;
            m_Finishw_fan_count.enabled = false;
            m_Finish_fu.enabled = false;
            m_Finish_fu_count.enabled = false;
            fu_explanation.enabled = false;
            //support_near_text.enabled = false;
            point_table.enabled = false;
            m_Finishw.text = "";
            m_Finishw_fan_count.text = "";
            m_Finish_fu.text = "";
            m_Finish_fu_count.text = "";
            fu_explanation.text = "";
            support_near_text.text = "";
            lastButtonPressed = "";
            yama_count.text = "";
            no_valid_hands_tumo.text = "";
            no_valid_hands_ron.text = "";
            hora_cord_1P.text = "";
            hora_cord_2P.text = "";
            riichi_cord.text = "";
            go_global.finish_state = '.';
            hora_process_flag = false;

            support_near_text.enabled = true;
            support_near_complete_haikei.enabled = true;
            fan_RectTransform.localPosition = fan_originalPosition;

            for (int i = 0; i <= EXT_CHIED_PLAYER; i++) go_global.g_koma_data_extension[i] = 0;
            for (int i = 0; i < go_global.g_player_num; i++) riichi_state[i] = 0;

            for (int idx = 0; idx < Constants.B_ASSIST_NUM; idx++)
            {
                go_global.assist_param[idx] = -1;
            }
            assist_enable = false;
            m_Assist.enabled = false;
            go_global.finish_flag = false;

            init_trans();
        }

        //山の残り枚数表示
        if(go_global.finish_flag)
            yama_count.text = "裏ドラ: ";
        else
            yama_count.text = "山: " + go_global.g_koma_data[Constants.YAMA].Count.ToString();

        //点不足表示
        if (go_global.g_koma_data_extension[EXT_SCORE] < 1)
            insufficient_score_tumo.text = "ツモ不可 役無し";
        else insufficient_score_tumo.text = "";
        if (go_global.g_koma_data_extension[EXT_INSUFFICIENT_SCORE_RON] != 0 && !tumo_yes.activeSelf)
            insufficient_score_ron.text = "ロン不可 役無し";
        else insufficient_score_ron.text = "";

        //自動パス あとで新バージョンにあわせて修正
        /*
        if (go_global.g_koma_data_extension[EXT_TENHO] == 1 || go_global.g_koma_data_extension[EXT_CAN_DOUBLERITI_PLAYER] == 1 ||
            go_global.g_koma_data_extension[EXT_DECLINED_RON_PLAYER] == 2 ||
            go_global.g_koma_data_extension[EXT_DECLINED_TUMO_PLAYER] == 2 ||
            go_global.g_koma_data_extension[EXT_ACCEPTED_RITI_PLAYER] == 2)
            go_global.pass_flag = true;
        */

        /*//ツモ、ロン選択時の後ろの薄黒いやつ表示 表示するかは要・検討
        if (M_static.koma_tumo_select_flag) _tumo_haikei.enabled = true;
        else if (!M_static.koma_tumo_select_flag) _tumo_haikei.enabled = false;
        if (M_static.koma_ron_select_flag) _ron_haikei.enabled = true;
        else if (!M_static.koma_ron_select_flag) _ron_haikei.enabled = false;*/

        //終局時表示
        if (go_global.finish_flag && go_global.finish_state != '.')
        {
            if (!hora_process_flag)
            {
                hora_process_flag = true;
                StartCoroutine(hora_process());
            }
        }
        else
        {
            m_Finishw.enabled = false;
            m_Finishw_fan_count.enabled = false;
            m_Finish_fu.enabled = false;
            m_Finish_fu_count.enabled = false;
            fu_explanation.enabled = false;
            syuukyoku_result.enabled = false;
        }

        //ツモ牌の transform
        if ((go_global.g_koma_data[Constants._1P].Count % 3) == 2)
            go_global.g_koma_indv_pos[Constants._1P, go_global.g_koma_data[Constants._1P].Count - 1] = new Vector3(GAP, 0f, 0f);

        if ((go_global.g_koma_data[Constants._2P].Count % 3) == 2)
        {
            if (go_global.g_player_num == 2)
            {
                go_global.g_koma_indv_pos[Constants._2P, go_global.g_koma_data[Constants._2P].Count - 1] = new Vector3(-GAP * SMALL, 0f, 0f);
            }
            else
            {
                go_global.g_koma_indv_pos[Constants._2P, go_global.g_koma_data[Constants._2P].Count - 1] = new Vector3(0f, GAP * SMALL, 0f);
            }
        }
        if ((go_global.g_koma_data[Constants._3P].Count % 3) == 2)
            go_global.g_koma_indv_pos[Constants._3P, go_global.g_koma_data[Constants._3P].Count - 1] = new Vector3(-GAP * SMALL, 0f, 0f);
        if ((go_global.g_koma_data[Constants._4P].Count % 3) == 2)
            go_global.g_koma_indv_pos[Constants._4P, go_global.g_koma_data[Constants._4P].Count - 1] = new Vector3(0f, -GAP * SMALL, 0f);

        //副露牌の transform
        if (go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] != 0 && go_global.g_koma_data_extension[EXT_KANED_PLAYER] == 0) {
            FURO_adjustment(go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] - 1);
            go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] = 0;
        } else if (go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] != 0 && go_global.g_koma_data_extension[EXT_PONED_PLAYER] == 0) {
            FURO_adjustment(go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] - 1);
            go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] = 0;
        } else if (go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] != 0 && go_global.g_koma_data_extension[EXT_CHIED_PLAYER] == 0)
        {
            FURO_adjustment(go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] - 1);
            go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] = 0;
        } else if (go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] != 0 && go_global.g_koma_data_extension[EXT_KAKANED_PLAYER] == 0) {
            FURO_adjustment(go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] - 1);
            go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] = 0;
        }
        else if(go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] != 0 && go_global.g_koma_data_extension[EXT_ANKANED_PLAYER] == 0)
        {
            FURO_adjustment(go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] - 1);
            go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] = 0;
        }


        if (go_global.g_koma_data_extension[EXT_CAN_TUMO_PLAYER] == go_global.g_player + 1)
        {
            reset_can_player();
            StartCoroutine(tumo_select());
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_RIICHI_PLAYER] == go_global.g_player + 1)
        {
            reset_can_player();
            StartCoroutine(riichi_select());
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_RON_PLAYER] != 0)
        {
            if ((go_global.g_koma_data_extension[EXT_CAN_RON_PLAYER] & (1 << go_global.g_player)) != 0)
            {
                reset_can_player();
                StartCoroutine(ron_select());
            }
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] != 0 &&
                 go_global.g_koma_data_extension[EXT_KANED_PLAYER] != 0) // ここから下は XXED も要チェック
        {
            if (go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] == go_global.g_player + 1)
            {
                reset_can_player();
                StartCoroutine(kan_select());
            }
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] != 0 &&
                 go_global.g_koma_data_extension[EXT_PONED_PLAYER] != 0)
        {
            if (go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] == go_global.g_player + 1)
            {
                reset_can_player();
                StartCoroutine(pon_select());
            }
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] != 0 &&
                 go_global.g_koma_data_extension[EXT_CHIED_PLAYER] != 0)
        {
            if (go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] == go_global.g_player + 1)
            {
                StartCoroutine(chi_adjustment(go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] - 1));
                reset_can_player();
                StartCoroutine(chi_select());
            }
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] != 0 &&
                 go_global.g_koma_data_extension[EXT_KAKANED_PLAYER] != 0)
        {
            if (go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] == go_global.g_player + 1)
            {
                reset_can_player();
                StartCoroutine(kakan_select());
            }
        }
        else if (go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] != 0 &&
                 go_global.g_koma_data_extension[EXT_ANKANED_PLAYER] != 0)
        {
            if (go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] == go_global.g_player + 1)
            {
                reset_can_player();
                StartCoroutine(ankan_select());
            }
        }

        if (go_global.g_gen_playmessage_flag)
        {
            StartCoroutine(gen_playmessage());
            go_global.g_gen_playmessage_flag = false;
        }
        if (go_global.g_gen_genmovemessage_flag)
        {
            StartCoroutine(gen_genmovemessage());
            go_global.g_gen_genmovemessage_flag = false;
        }

        if ( (go_global.g_koma_data_extension[EXT_RIICHIED_PLAYER_BIT] & (1 << go_global.g_last_player)) != 0 && riichi_state[go_global.g_last_player] == 0) {
            Debug.Log(go_global.g_koma_data_extension[EXT_RIICHIED_PLAYER_BIT]);
            riichi_state[go_global.g_last_player] = 1;
            StartCoroutine(KAWA_adjustment_riichi(go_global.g_last_player, 6));
        }

        if (assist_enable)
        {
            if (go_global.assist_param[0] == -1)
            {
                for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
                {
                    for (int idx = 0; idx < go_global.koma_quantity_pt; idx++)
                    {
                        koma_goa_assist[kt, idx].SetActive(false);
                    }
                }
                for (int i = 0; i < 14; i++)
                {
                    mask[i].SetActive(false);
                    mask2[i].SetActive(false);
                }
                return;
            }
            int same_idx = 0;
            int encodedFlags = go_global.assist_param[14];
            int[] decodedFlags = DecodeAssistHaveFlags(encodedFlags);

            int encodedFlags2 = go_global.assist_param[15];
            int[] decodedFlags2 = DecodeAssistHaveFlags(encodedFlags2);
            for (int i = 0; i < 14; i++)
            {
                //Debug.Log($"Index: {i}, TileID: {go_global.assist_param[i]}");
                // 現在の値を一旦取得
                int tileID = go_global.assist_param[i];

                // same_idx の計算
                if (i > 0)
                {
                    // 比較対象も「補正後の値」で統一して計算する
                    int prevTileID = go_global.assist_param[i - 1];

                    if (tileID == prevTileID)
                        same_idx++;
                    else
                        same_idx = 0;
                }

                //if (go_global.assist_param[0] < 0)
                //    return;

                // 表示処理
                if (tileID >= 0 && tileID < go_global.koma_type_quantity)
                {
                    koma_goa_assist[tileID, same_idx].transform.position = new Vector3(-1.6f + 0.24f * i, -3.25f, -1.1f);
                    koma_goa_assist[tileID, same_idx].transform.localScale = new Vector3(0.25f, 0.25f, 0.1f);
                    koma_goa_assist[tileID, same_idx].SetActive(true);
                }

                if (decodedFlags[i] == 0)
                    mask[i].SetActive(true);
                else
                    mask[i].SetActive(false);

                if (i < 14)
                {
                    if (decodedFlags2[i] == 1) // decodedFlags2[i] を直接使用
                    {
                        mask2[i].SetActive(false);
                    }
                    else
                    {
                        mask2[i].SetActive(true);
                        if (i == go_global.g_sel_pidx)
                        {
                            mask2[i].transform.position = init_mask2_pos[i] + go_global.g_koma_sel_pos_diff;
                        }
                        else
                        {
                            mask2[i].transform.position = init_mask2_pos[i];
                        }
                    }
                }
            }
            m_Assist.enabled = true;
        }

        else
        {
            for (int i = 0; i < 14; i++)
            {
                mask[i].SetActive(false);
                mask2[i].SetActive(false);
            }
            for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
            {
                for (int idx = 0; idx < go_global.koma_quantity_pt; idx++)
                {
                    koma_goa_assist[kt, idx].SetActive(false);
                }
            }
            m_Assist.enabled = false;
        }

    }

    public int get_yaku_value(Yaku_M yaku)
    {
        //Debug.Log(yaku);
        //Debug.Log((int)yaku);
        //Debug.Log(ym_param[(int)yaku, 0]);
        int value = go_global.g_koma_data_extension[EXT_YAKU_RECORD1 + ym_param[(int)yaku,0] ];
        value >>= ym_param[(int)yaku,1];
        value &= (1<<ym_param[(int)yaku,2])-1;
        return value;
    }

    float from_center1 = 8f; //中心と手牌の距離
    float from_center2 = 3f; //中心とkawaの距離

    void reset_can_player()
    {
        go_global.g_koma_data_extension[EXT_CAN_TUMO_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_RIICHI_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_RON_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_KAN_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_PON_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_CHI_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_KAKAN_PLAYER] = 0;
        go_global.g_koma_data_extension[EXT_CAN_ANKAN_PLAYER] = 0;
    }

    public void init_trans()
    {
        if (go_global.g_player_num != 2)
            from_center2 = 3f;
        else
            from_center2 = 0.75f;

        // scale 初期化
        for (int p = 0; p < go_global.g_max_player_num; p++)
        {
            if (p == Constants._1P || p == Constants.WANPAI || p == Constants.DORA)
            {
                go_global.g_scale[p] = new Vector3(SCALE_X, SCALE_Y, SCALE_Z);
            }
            else
            {
                go_global.g_scale[p] = new Vector3(SCALE_X * SMALL, SCALE_Y * SMALL, SCALE_Z * SMALL);
            }
        }

        //最初の各プレイヤのコマの位置
        go_global.g_koma_init_pos[Constants._1P]     = new Vector3(SCALE_X * -7f, SCALE_Y * SMALL * -(from_center1-0.5f),           BOARD_TOP - SCALE_Z);
        go_global.g_koma_init_pos[Constants.FURO_1P] = new Vector3(SCALE_X *  9f, SCALE_Y * SMALL * -(from_center1+0.5f), BOARD_TOP - SCALE_Z);

        if (go_global.g_player_num != 2)
        {
            go_global.g_koma_init_pos[Constants._2P]     = new Vector3(SCALE_Y * SMALL * from_center1,       SCALE_X * SMALL * -7f, BOARD_TOP - SCALE_Z);
            go_global.g_koma_init_pos[Constants.FURO_2P] = new Vector3(SCALE_Y * SMALL * (from_center1 + 1), SCALE_X * SMALL *  9f, BOARD_TOP - SCALE_Z);
        }
        else
        {
            go_global.g_koma_init_pos[Constants._2P]     = new Vector3(SCALE_X * SMALL *  7f,SCALE_Y * SMALL * from_center1,      BOARD_TOP - SCALE_Z);
            go_global.g_koma_init_pos[Constants.FURO_2P] = new Vector3(SCALE_X * SMALL * -9f,SCALE_Y * SMALL * (from_center1 + 1),BOARD_TOP - SCALE_Z);
        }

        go_global.g_koma_init_pos[Constants._3P]     = new Vector3(SCALE_X * SMALL *  7f, SCALE_Y * SMALL * from_center1,       BOARD_TOP - SCALE_Z);
        go_global.g_koma_init_pos[Constants.FURO_3P] = new Vector3(SCALE_X * SMALL * -9f, SCALE_Y * SMALL * (from_center1 + 1), BOARD_TOP - SCALE_Z);

        go_global.g_koma_init_pos[Constants._4P]     = new Vector3(SCALE_Y * SMALL * -from_center1,      SCALE_X * SMALL *  7f,BOARD_TOP - SCALE_Z);
        go_global.g_koma_init_pos[Constants.FURO_4P] = new Vector3(SCALE_Y * SMALL * -(from_center1 + 1),SCALE_X * SMALL * -9f,BOARD_TOP - SCALE_Z);

        go_global.g_koma_init_pos[Constants.KAWA_1P] = new Vector3(SCALE_X * SMALL * -2.5f,SCALE_Y * SMALL * -from_center2,BOARD_TOP - SCALE_Z * SMALL);
        if (go_global.g_player_num != 2)
            go_global.g_koma_init_pos[Constants.KAWA_2P] = new Vector3(SCALE_Y * SMALL * from_center2, SCALE_X * SMALL * -2.5f, BOARD_TOP - SCALE_Z * SMALL);
        else
            go_global.g_koma_init_pos[Constants.KAWA_2P] = new Vector3(SCALE_X * SMALL * 2.5f, SCALE_Y * SMALL * from_center2, BOARD_TOP - SCALE_Z * SMALL);
        go_global.g_koma_init_pos[Constants.KAWA_3P] = new Vector3(SCALE_X * SMALL * 2.5f, SCALE_Y * SMALL * from_center2, BOARD_TOP - SCALE_Z * SMALL);
        go_global.g_koma_init_pos[Constants.KAWA_4P] = new Vector3(SCALE_Y * SMALL * -from_center2,SCALE_X * SMALL * 2.5f,BOARD_TOP - SCALE_Z * SMALL);

        go_global.g_koma_init_pos[Constants.DORA]   = new Vector3(SCALE_X * -13f, SCALE_Y * 6.5f, BOARD_TOP - SCALE_Z * SMALLD);
        go_global.g_koma_init_pos[Constants.WANPAI] = new Vector3(SCALE_X * -13.1f, SCALE_Y * 4.5f, 0f);
        //go_global.g_koma_init_pos[Constants.WANPAI] = new Vector3(SCALE_X * -12.1f, SCALE_Y * 4.5f, BOARD_TOP - SCALE_Z * SMALLD);
        go_global.g_koma_init_pos[Constants.YAMA] = new Vector3(-2.8f, 8.0f, BOARD_TOP - SCALE_Z * SMALL);

        //最初の各プレイヤのコマの回転角
        go_global.g_koma_init_euler[Constants._1P] = new Vector3(-47f, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_init_euler[Constants._2P] = new Vector3(0f, -90f, -90f);
        else
            go_global.g_koma_init_euler[Constants._2P] = new Vector3(90f, 0f, 180f);
        go_global.g_koma_init_euler[Constants._3P] = new Vector3(90f, 0f, 180f);
        go_global.g_koma_init_euler[Constants._4P] = new Vector3(0f, 90f, 90f);

        go_global.g_koma_init_euler[Constants.KAWA_1P] = new Vector3(0f, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_init_euler[Constants.KAWA_2P] = new Vector3(0f, 0f, 90f);
        else
            go_global.g_koma_init_euler[Constants.KAWA_2P] = new Vector3(0f, 0f, 180f);
        go_global.g_koma_init_euler[Constants.KAWA_3P] = new Vector3(0f, 0f, 180f);
        go_global.g_koma_init_euler[Constants.KAWA_4P] = new Vector3(0f, 0f, -90f);

        go_global.g_koma_init_euler[Constants.FURO_1P] = new Vector3(0f, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_init_euler[Constants.FURO_2P] = new Vector3(0f, 0f, 90f);
        else
            go_global.g_koma_init_euler[Constants.FURO_2P] = new Vector3(0f, 0f, 180f);
        go_global.g_koma_init_euler[Constants.FURO_3P] = new Vector3(0f, 0f, 180f);
        go_global.g_koma_init_euler[Constants.FURO_4P] = new Vector3(0f, 0f, -90f);

        go_global.g_koma_init_euler[Constants.DORA] = new Vector3(-55f, -30f, 23f);
        go_global.g_koma_init_euler[Constants.WANPAI] = new Vector3(-55f, -30f, 23f);
        go_global.g_koma_init_euler[Constants.YAMA] = new Vector3(180f, 0f, 0f);

        //次のコマとの位置変位
        go_global.g_koma_inc_pos[Constants._1P] = new Vector3(SCALE_X, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_inc_pos[Constants._2P] = new Vector3(0f, SCALE_X * SMALL, 0f);
        else
            go_global.g_koma_inc_pos[Constants._2P] = new Vector3(-SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants._3P] = new Vector3(-SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants._4P] = new Vector3(0, -SCALE_X * SMALL, 0f);

        go_global.g_koma_inc_pos[Constants.KAWA_1P] = new Vector3(SCALE_X * SMALL, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_inc_pos[Constants.KAWA_2P] = new Vector3(0f, SCALE_X * SMALL, 0f);
        else
            go_global.g_koma_inc_pos[Constants.KAWA_2P] = new Vector3(-SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.KAWA_3P] = new Vector3(-SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.KAWA_4P] = new Vector3(0f, -SCALE_X * SMALL, 0f);

        go_global.g_koma_inc_pos[Constants.FURO_1P] = new Vector3(-SCALE_X * SMALL, 0f, 0f);
        if (go_global.g_player_num != 2)
            go_global.g_koma_inc_pos[Constants.FURO_2P] = new Vector3(0f, -SCALE_X * SMALL, 0f);
        else
            go_global.g_koma_inc_pos[Constants.FURO_2P] = new Vector3(SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.FURO_3P] = new Vector3(SCALE_X * SMALL, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.FURO_4P] = new Vector3(0f, SCALE_X * SMALL, 0f);

        go_global.g_koma_inc_pos[Constants.DORA] = new Vector3(SCALE_X, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.WANPAI] = new Vector3(SCALE_X, 0f, 0f);
        go_global.g_koma_inc_pos[Constants.YAMA] = new Vector3(SCALE_X, 0f, 0f);

        //次のコマとの回転変位
        go_global.g_koma_inc_euler[Constants.YAMA] = new Vector3(5f, 0f, 0f);

        //上記からさらに変更する各コマの transform
        for (int p = Constants._1P; p <= Constants._4P; p++) {
            for (int idx = 0; idx < 14; ++idx) { 
                go_global.g_koma_indv_pos[p, idx] = new Vector3(0f, 0f, 0f);
            }
        }
        for (int p = Constants.FURO_1P; p <= Constants.FURO_4P; p++)
        {
            for (int idx = 0; idx < 16; ++idx)
            {
                go_global.g_koma_indv_pos[p, idx] = new Vector3(0f, 0f, 0f);
                go_global.g_koma_indv_euler[p, idx] = new Vector3(0f, 0f, 0f);
            }
        }

        for (int idx = 0; idx < 14; ++idx)
        {
            go_global.g_koma_indv_pos[Constants.WANPAI, idx] = new Vector3(0f, 0f, 0f);
        }

        //河位置調整
        KAWA_adjustment(Constants.KAWA_1P, 6, -1, -1);
        if (go_global.g_player_num != 2)
        {
            KAWA_adjustment2(Constants.KAWA_2P, 6, -1, 1);
        }
        else
        {
            KAWA_adjustment(Constants.KAWA_2P, 6, 1, 1);
        }
        KAWA_adjustment(Constants.KAWA_3P, 6, 1, 1);
        KAWA_adjustment2(Constants.KAWA_4P, 6, 1, -1);

        Debug.Log("init_pos done");

    }

    void button_Inactive()
    {
        tumo_yes.SetActive(false);
        tumo_no.SetActive(false);
        ron_yes.SetActive(false);
        ron_no.SetActive(false);
        riichi_yes.SetActive(false);
        riichi_no.SetActive(false);
        kakan_yes.SetActive(false);
        kakan_no.SetActive(false);
        ankan_yes.SetActive(false);
        ankan_no.SetActive(false);
        kan_yes.SetActive(false);
        kan_no.SetActive(false);
        pon_yes.SetActive(false);
        pon_no.SetActive(false);
        chi_yes.SetActive(false);
        chi_no.SetActive(false);
        result_close.SetActive(false);
        result_open.SetActive(false);
        result_fu.SetActive(false);
        result_fan.SetActive(false);
        fu_kihon.SetActive(false);
        fu_hora.SetActive(false);
        fu_mentu.SetActive(false);
        fu_janto.SetActive(false);
        fu_mati.SetActive(false);
        fu_pinhu_tumo.SetActive(false);
        fu_titoitu.SetActive(false);
    }

    bool is_menzen(int player)
    {
        //Debug.Log("menzen" + player);
        int furo_p = Constants.FURO_1P + player;
        int num = go_global.g_koma_data[player].Count;
        int max_idx = go_global.g_koma_data[furo_p].Count;

        for (int idx = 0; idx < go_global.g_koma_data[furo_p].Count; idx++)
        {
            if ( (go_global.g_koma_data_status[furo_p][idx] & 0xf) == 8 )
                num += 3;
        }

        return num >= 13;
    }

    /*//ツモ、ロンの色変更
    void SetTextColorAndAlpha(Color color)
    {
        hora_cord_1P.color = color;
        hora_cord_2P.color = color;
    }*/

    /* ツモは現状捨て牌選択がNo (将来的にはNoはpassで統一したい)
    public void OnClick_tumo_no()
    {
        Debug.Log("押された!");  // ログを出力
        koma_tumo = 2;
    }
    */

    public void OnClick_tumo_yes()
    {
        Debug.Log("TUMO yes");  // ログを出力
        koma_tumo = 1;
    }

    public void OnClick_riichi_no()
    {
        Debug.Log("RIICHI no");  // ログを出力
        koma_riichi = 2;
    }
    public void OnClick_riichi_yes()
    {
        Debug.Log("RIICHI yes");  // ログを出力
        koma_riichi = 1;
    }

    public void OnClick_ron_no()
    {
        Debug.Log("RON no");  // ログを出力
        koma_ron = 2;
    }

    public void OnClick_ron_yes()
    {
        Debug.Log("RON yes");  // ログを出力
        koma_ron = 1;
    }

    public void OnClick_kakan_no()
    {
        Debug.Log("KAKAN no");  // ログを出力
        koma_kakan = 2;
    }

    public void OnClick_kakan_yes()
    {
        Debug.Log("KAKAN yes");  // ログを出力
        koma_kakan = 1;
    }

    public void OnClick_ankan_no()
    {
        Debug.Log("ANKAN no");  // ログを出力
        koma_ankan = 2;
    }

    public void OnClick_ankan_yes()
    {
        Debug.Log("ANKAN yes");  // ログを出力
        koma_ankan = 1;
    }

    public void OnClick_kan_no()
    {
        Debug.Log("KAN no");  // ログを出力
        koma_kan = 2;
    }

    public void OnClick_kan_yes()
    {
        Debug.Log("KAN yes");  // ログを出力
        koma_kan = 1;
    }

    public void OnClick_pon_no()
    {
        Debug.Log("PON no");  // ログを出力
        koma_pon = 2;
    }

    public void OnClick_pon_yes()
    {
        Debug.Log("PON yes");  // ログを出力
        koma_pon = 1;
    }

    public void OnClick_chi_no()
    {
        Debug.Log("CHI no");  // ログを出力
        koma_chi = 2;
    }
    /* チーはコマ選択が Yes
    public void OnClick_chi_yes()
    {
        Debug.Log("押された!");  // ログを出力
        koma_chi = 1;
    }
    */

    public void OnClick_result_close()
    {
        Debug.Log("押された!");  // ログを出力
        m_Finishw.enabled = false;
        m_Finishw_fan_count.enabled = false;
        m_Finish_fu.enabled = false;
        m_Finish_fu_count.enabled = false;
        syuukyoku_result.enabled = false;
        fu_haikei.enabled = false;
        result_close.SetActive(false);
        result_open.SetActive(true);
        result_fu.SetActive(false);
        result_fan.SetActive(false);
        fu_kihon.SetActive(false);
        fu_hora.SetActive(false);
        fu_mentu.SetActive(false);
        fu_janto.SetActive(false);
        fu_mati.SetActive(false);
        fu_pinhu_tumo.SetActive(false);
        fu_titoitu.SetActive(false);
        fu_explanation.enabled = false;
        lastButtonPressed = "";
    }

    public void OnClick_result_open()
    {
        Debug.Log("押された!");  // ログを出力
        m_Finishw.enabled = true;
        m_Finishw_fan_count.enabled = true;
        m_Finish_fu.enabled = false;
        m_Finish_fu_count.enabled = false;
        syuukyoku_result.enabled = true;
        result_close.SetActive(true);
        result_open.SetActive(false);
        //if (m_Finishe.text != "流局") result_fu.SetActive(true);
        result_fan.SetActive(false);
    }

    public void OnClick_result_fu()
    {
        Debug.Log("押された!");  // ログを出力
        m_Finishw.enabled = false;
        m_Finishw_fan_count.enabled = false;
        m_Finish_fu.enabled = true;
        m_Finish_fu_count.enabled = true;
        result_fan.SetActive(true);
        result_fu.SetActive(false);
        /*
        if (go_global.g_koma_data_extension[EXT_fu] == 20)
            fu_pinhu_tumo.SetActive(true);
        else if (go_global.g_koma_data_extension[EXT_fu] == 25)
            fu_titoitu.SetActive(true);
        else
        */
        {
            fu_kihon.SetActive(true);
            fu_hora.SetActive(true);
            fu_mentu.SetActive(true);
            fu_janto.SetActive(true);
            fu_mati.SetActive(true);
        }
    }

    public void OnClick_result_fan()
    {
        Debug.Log("押された!");  // ログを出力
        m_Finishw.enabled = true;
        m_Finishw_fan_count.enabled = true;
        m_Finish_fu.enabled = false;
        m_Finish_fu_count.enabled = false;
        result_fan.SetActive(false);
        result_fu.SetActive(true);
        fu_pinhu_tumo.SetActive(false);
        fu_titoitu.SetActive(false);
        fu_kihon.SetActive(false);
        fu_hora.SetActive(false);
        fu_mentu.SetActive(false);
        fu_janto.SetActive(false);
        fu_mati.SetActive(false);
        fu_explanation.enabled = false;
        fu_haikei.enabled = false;
        lastButtonPressed = "";
    }

    public void OnClick_fu_kihon()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "必ず20符付く";
        if (lastButtonPressed == "fu_kihon")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }
        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_kihon";
            fu_haikei.enabled = true;
        }

    }

    public void OnClick_fu_hora()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "ツモ和了り：2符\n面前ロン：10符";
        if (lastButtonPressed == "fu_hora")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }
        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_hora";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_fu_mentu()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "1、9数牌および\n字牌の暗刻：8符\n1、9数牌および\n字牌の明刻：4符\n2～8数牌の暗刻：4符\n2～8数牌の明刻：2符\n";
        if (lastButtonPressed == "fu_mentu")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }

        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_mentu";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_fu_janto()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "雀頭が役牌(東、\n白、發、中)：2符";
        if (lastButtonPressed == "fu_janto")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }

        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_janto";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_fu_mati()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "待ちが単騎、\nノベタン、\nカンチャン、\nペンチャン：2符";
        if (lastButtonPressed == "fu_mati")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }

        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_mati";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_fu_pinhu_tumo()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "門前清自摸和と\n平和が複合する場合\n必ず20符";
        if (lastButtonPressed == "fu_pinhu_tumo")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }

        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_pinhu_tumo";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_fu_titoitu()
    {
        Debug.Log("押された!");  // ログを出力
        fu_explanation.text = "七対子がある場合\n必ず25符";
        if (lastButtonPressed == "fu_titoitu")
        {
            fu_explanation.enabled = false;
            lastButtonPressed = "";
            fu_haikei.enabled = false;
        }

        else
        {
            fu_explanation.enabled = true;
            lastButtonPressed = "fu_titoitu";
            fu_haikei.enabled = true;
        }
    }

    public void OnClick_support_near()
    {
        Debug.Log("押された!");  // ログを出力
        if (support_near_text.enabled == false)
        {
            support_near_text.enabled = true;
            support_near_complete_haikei.enabled = true;
        }
        else
        {
            support_near_text.enabled = false;
            support_near_complete_haikei.enabled = false;
        }
    }

    public void OnClick_scoring_table_button()
    {
        Debug.Log("押された!");  // ログを出力
        if (point_table.enabled == false)
        {
            point_table.enabled = true;
            point_table_haikei.enabled = true;
        }
        else
        {
            point_table.enabled = false;
            point_table_haikei.enabled = false;
        }
    }

    private IEnumerator tumo_select()
    {
        Debug.Log("TUMO_SELECT");
        tumo_yes.SetActive(true);
        //tumo_no.SetActive(true);
        use_koma_flag = true;
        while (koma_tumo == 0) // 選択待ち
            yield return null;
        use_koma_flag = false;
        tumo_yes.SetActive(false);
        //tumo_no.SetActive(false);
        if (koma_tumo == 1)
            go_global.g_gen_playmessage_flag = true;
        Debug.Log("tumo_SELECTed");
        yield break;
    }

    private IEnumerator ron_select()
    {
        Debug.Log("RON_SELECT");
        ron_yes.SetActive(true);
        ron_no.SetActive(true);
        while (koma_ron == 0) // 選択待ち
            yield return null;
        ron_yes.SetActive(false);
        ron_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("ron_SELECTed");
        yield break;
    }

    private IEnumerator riichi_select()
    {
        int kplayer = Constants.KAWA_1P + go_global.g_player;
        int cur_idx = go_global.g_koma_data[kplayer].Count - 1;

        Debug.Log("riichi_SELECT");
        riichi_yes.SetActive(true);
        riichi_no.SetActive(true);
        go_global.g_koma_indv_pos[kplayer, cur_idx] += new Vector3(0f,-2.2f,-2f);

        while (koma_riichi == 0) // 選択待ち
            yield return null;

        go_global.g_koma_indv_pos[kplayer, cur_idx] += new Vector3(0f, 2.2f,2f);
        riichi_yes.SetActive(false);
        riichi_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("riichi_SELECTed");
        yield break;
    }

    private IEnumerator kakan_select()
    {
        Debug.Log("kakan_SELECT");
        kakan_yes.SetActive(true);
        kakan_no.SetActive(true);
        while (koma_kakan == 0) // 選択待ち
            yield return null;
        kakan_yes.SetActive(false);
        kakan_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("kakan_SELECTed");
        yield break;
    }

    private IEnumerator ankan_select()
    {
        Debug.Log("ankan_SELECT");
        ankan_yes.SetActive(true);
        ankan_no.SetActive(true);
        while (koma_ankan == 0) // 選択待ち
            yield return null;
        ankan_yes.SetActive(false);
        ankan_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("ankan_SELECTed");
        yield break;
    }

    private IEnumerator kan_select()
    {
        Debug.Log("kan_SELECT");
        kan_yes.SetActive(true);
        kan_no.SetActive(true);
        while (koma_kan == 0) // 選択待ち
            yield return null;
        kan_yes.SetActive(false);
        kan_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("kan_SELECTed");
        yield break;
    }

    private IEnumerator pon_select()
    {
        Debug.Log("pon_SELECT");
        pon_yes.SetActive(true);
        pon_no.SetActive(true);
        while (koma_pon == 0) // 選択待ち
            yield return null;
        pon_yes.SetActive(false);
        pon_no.SetActive(false);
        go_global.g_gen_playmessage_flag = true;
        Debug.Log("pon_SELECTed");
        yield break;
    }

    private IEnumerator chi_select()
    {
        Debug.Log("chi_SELECT");
        chi_yes.SetActive(true);
        chi_no.SetActive(true);
        use_koma_flag = true;
        while (koma_chi == 0) // 選択待ち
            yield return null;
        chi_yes.SetActive(false);
        chi_no.SetActive(false);
        if(koma_chi == 2)
            go_global.g_gen_playmessage_flag = true;
        Debug.Log("chi_SELECTed");
        yield break;
    }

    public void OnClick_small_score()
    {
        Debug.Log("押された!");  // ログを出力
        id = 1;
        selected_assist_id = 1;
        go_global.assist_param[0] = -1;
        assist_enable = true;
        assist_message_sent_on_turn = false;
        //StartCoroutine(gen_assistmessage());
        chose_assist.text = "早く上がるを選んでいます";
    }
    public void OnClick_medium_score()
    {
        Debug.Log("押された!");  // ログを出力
        id = 2;
        selected_assist_id = 2;
        go_global.assist_param[0] = -1;
        assist_enable = true;
        assist_message_sent_on_turn = false;
        //StartCoroutine(gen_assistmessage());
        chose_assist.text = "程良く上がるを選んでいます";
    }
    public void OnClick_large_score()
    {
        Debug.Log("押された!");  // ログを出力
        id = 3;
        selected_assist_id = 3;
        go_global.assist_param[0] = -1;
        assist_enable = true;
        assist_message_sent_on_turn = false;
        //StartCoroutine(gen_assistmessage());
        chose_assist.text = "高得点ねらいを選んでいます";
    }
    public void OnClick_assist_off()
    {
        selected_assist_id = 0;
        Debug.Log("押された!");  // ログを出力
        assist_enable = false;
        assist_message_sent_on_turn = false;
        chose_assist.text = "アシストを使っていません";
    }

    //必ず全てのゲームcsに必要
    // play_message を作成後 g_select_flag を true にする
    private IEnumerator gen_playmessage()
    {
        String player = (go_global.g_next_player + 1) + "P ";

        if (koma_tumo == 1 || koma_ron == 1 || 
            koma_riichi == 2 || koma_kakan == 2 || koma_ankan == 2 || koma_kan == 2 || koma_pon == 2 || koma_chi == 2)
            go_global.play_message = "play " + player + " pass";
        else if (koma_ron == 2 || koma_riichi == 1)
        {
            go_global.play_message = "play " + player + mkomasyurui_i2c[go_global.g_koma_data[go_global.g_next_player][0] ];
        }
        else if (koma_kakan == 1 || koma_kan == 1 || koma_pon == 1)
        {
            go_global.play_message = "play " + player + mkomasyurui_i2c[go_global.g_koma_data_extension[EXT_RONED_TILE]];
        }
        else if ( koma_ankan == 1)
        {
            go_global.play_message = "play " + player + mkomasyurui_i2c[go_global.g_koma_data_extension[EXT_ANKANED_TILE]];
        }
        else // koma_tumo == 2 と koma_chi == 1 はこっち
        {
            koma_tumo = 2;
            koma_chi = 1;
            go_global.play_message = "play " + player + mkomasyurui_i2c[go_global.g_koma_type];
        }

        //Debug.Log(use_koma_flag);
        while(use_koma_flag) //komaフラグをボタン表示以外で利用している場合、その利用完了を待つ(現時点はchiのみ)
            yield return null;

        koma_tumo = 0;
        koma_ron = 0;
        koma_riichi = 0;
        koma_kakan = 0;
        koma_ankan = 0;
        koma_kan = 0;
        koma_pon = 0;
        koma_chi = 0;

        assist_message_sent_on_turn = false;

        go_global.g_select_flag = true;
        yield break;
    }

    private IEnumerator gen_assistmessage()
    {
        String player = "1P ";
        //String player = (go_global.g_player == Constants._1P) ? "2P " : "1P "; // 相手の着手に対する支援
        go_global.assist_message = "assist " + player + id;
        go_global.g_assist_flag = true;
        assist_message_sent_on_turn = true;
        Debug.Log("Assist");
        yield break;
    }

    // genmove_message を作成後 g_genmove_flag を true にする
    private IEnumerator gen_genmovemessage()
    {
        String player = (go_global.g_next_player + 1) +"P ";

        go_global.genmove_message = "genmove " + player;

        go_global.g_genmove_flag = true;
        //StartCoroutine(gen_assistmessage());

        yield break;
    }

    private IEnumerator Paste_Tex()
    {
        while (true)
        {
            if (go_global.g_instance_done_flag)
                break;
            else
                yield return null;
        }

        Material material;

        for (int kt = 0; kt < go_global.koma_type_quantity; kt++)
        {
            for (int idx = 0; idx < go_global.koma_quantity_pt; idx++) // player によって利用するコマ種類が異なる場合がある
            {
                material = go_global.g_koma_goa[kt, idx].transform.GetChild(0).gameObject.GetComponent<MeshRenderer>().material;
                // テクスチャの変更
                material.SetTexture("_MainTex", NormalmapTexture[kt]);

                material = koma_goa_assist[kt, idx].transform.GetChild(0).gameObject.GetComponent<MeshRenderer>().material;
                // テクスチャの変更
                material.SetTexture("_MainTex", NormalmapTexture[kt]);
            }
        }
        yield return null;
    }

}
