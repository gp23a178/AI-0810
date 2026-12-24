
//#define TOGGLE_OFF

using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using TMPro;

public class title : MonoBehaviour
{

    public ToggleGroup toggleGroup_a;
    public ToggleGroup toggleGroup_p;
    public ToggleGroup toggleGroup_d;
    public ToggleGroup toggleGroup_pn;

    public GameObject original_button;
    public GameObject tutorial_button;
    Button original_btn;
    Button tutorial_btn;

    public Text Staffmode;
    public TMP_Text ServerError;
    [Header("点滅の速さ（秒）")]
    [SerializeField] private float blinkInterval = 0.5f;
    // 動いているコルーチンを記憶する変数（動いていないときは null）
    private Coroutine blinkCoroutine = null;


    [SerializeField] private float intelResolutionScale = 1.0f; // x64(Intel/AMD)実行時の内部解像度スケール
    [SerializeField] private float arm64ResolutionScale = 0.5f; // ARM64実行時の内部解像度スケール(要調整)

    /// <summary>
    /// 解像度を変更する処理。Start時だけでなく、画面切り替え時などいつでも安全に呼べます。
    /// </summary>
    public void ApplyTargetResolution()
    {
        bool isArm64 = RuntimeInformation.ProcessArchitecture == Architecture.Arm64;
        float resolutionScale = isArm64 ? arm64ResolutionScale : intelResolutionScale;

        // 1. デバイス本来の「物理的な最大解像度」をディスプレイ情報から取得（Unity 2022.2以降〜Unity 6対応）
        // これにより、すでに解像度を下げた後であっても、常に元の液晶サイズが取れます。
        int originalWidth = Screen.mainWindowDisplayInfo.width;
        int originalHeight = Screen.mainWindowDisplayInfo.height;

        // 万が一、古い環境などで上記が0を返した場合のバックアップ
        if (originalWidth == 0 || originalHeight == 0)
        {
            originalWidth = Screen.currentResolution.width;
            originalHeight = Screen.currentResolution.height;
        }

        // 2. 物理サイズを基準に、ターゲット解像度を計算
        int targetWidth = Mathf.RoundToInt(originalWidth * resolutionScale);
        int targetHeight = Mathf.RoundToInt(originalHeight * resolutionScale);

        // 3. すでに目標の解像度になっていれば、無駄な変更処理（画面のチラつき）をスキップ
        if (Screen.width == targetWidth && Screen.height == targetHeight)
        {
            return;
        }

        // 4. 解像度を変更
        // Screen.SetResolution(w, h, bool) は obsolete で、true でも ExclusiveFullScreen ではなく
        // FullScreenWindow(古いUnityではWindowed)に化けることがあり、はみ出しバグの原因になるため
        // ProjectSettingsで設定した ExclusiveFullScreen を明示的に指定する。
        Screen.SetResolution(targetWidth, targetHeight, FullScreenMode.ExclusiveFullScreen);

        Debug.Log($"[解像度変更] 物理サイズ: {originalWidth}x{originalHeight} -> 設定サイズ: {targetWidth}x{targetHeight}");
    }

    // Start is called before the first frame update
    void Start()
    {
        // Originalボタンの初期設定
        original_btn = original_button.GetComponent<Button>();
        tutorial_btn = tutorial_button.GetComponent<Button>();
        tutorial_btn.Select();

        ApplyTargetResolution();
    }

    // Update is called once per frame
    void Update()
    {
        // original ボタンの制御
        ColorBlock colorblock = original_btn.colors;

        if (go_global.original_size)
        {
            colorblock.normalColor = Color.white;
            colorblock.selectedColor = Color.white;
            colorblock.disabledColor = new Color(0f, 1f, 0f, 0.5f);
        }
        else
        {
            colorblock.normalColor = Color.gray;
            colorblock.selectedColor = Color.gray;
            colorblock.disabledColor = new Color(1f, 1f, 1f, 0.5f);
        }
        original_btn.colors = colorblock;

        // tutorial ボタンの制御
        colorblock = original_btn.colors;
        if (go_global.tutorial_flag)
        {
            colorblock.normalColor = Color.white;
            colorblock.selectedColor = Color.white;
            colorblock.disabledColor = new Color(0f, 1f, 0f, 0.5f);
        }
        else
        {
            colorblock.normalColor = Color.gray;
            colorblock.selectedColor = Color.gray;
            colorblock.disabledColor = new Color(1f, 1f, 1f, 0.5f);
        }
        tutorial_btn.colors = colorblock;

        if (go_global.original_size)
        {
            colorblock.normalColor = Color.white;
            colorblock.selectedColor = Color.white;
            colorblock.disabledColor = new Color(0f, 1f, 0f, 0.5f);
        }
        else
        {
            colorblock.normalColor = Color.gray;
            colorblock.selectedColor = Color.gray;
            colorblock.disabledColor = new Color(1f, 1f, 1f, 0.5f);
        }
        original_btn.colors = colorblock;

        if (Mouse.current != null && Mouse.current.rightButton.wasPressedThisFrame)
        {
            Debug.Log("右クリック");
            go_global.staff_mode_flag = true;
        }

        if (go_global.staff_mode_flag)
            Staffmode.enabled = true;
        else
            Staffmode.enabled = false;

        if(go_global.server_error)
            TriggerBlinkEffect();
    }

    public void OnClick_Igo()
    {
        go_global.g_game_type = Constants.GT_IGO;
        if (go_global.original_size)
            StartCoroutine(Change_Scene("igo", 19, 19, Constants.AITP_UCT, Constants.GL_HARD, 1000, Constants.GT_IGO_PN, Constants.GT_IGO_KTQ,
                Constants.GT_IGO_KQ, true, false, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("igo", 9, 9, Constants.AITP_UCT, Constants.GL_HARD, 1000, Constants.GT_IGO_PN, Constants.GT_IGO_KTQ,
                Constants.GT_IGO_KQ, true, false, Constants.ST_BOARD));
        // シーン名, board_size_x, board_size_y, AIの種類, 初期難易度, search_depth, プレイヤ数, コマの種類
        // コマの種類あたり最大数, 常に手持ちかどうか  手持ち表示するか　シーンタイプ
    }

    public void OnClick_Gomoku()
    {
        go_global.g_game_type = Constants.GT_GOMOKU;
        if(go_global.original_size)
            StartCoroutine(Change_Scene("igo", 19, 19, Constants.AITP_UCT, Constants.GL_HARD, 1000, Constants.GT_GOMOKU_PN, Constants.GT_GOMOKU_KTQ,
                Constants.GT_GOMOKU_KQ, true, false, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("igo", 9, 9, Constants.AITP_NS, Constants.GL_HARD, 4, Constants.GT_GOMOKU_PN, Constants.GT_GOMOKU_KTQ,
                Constants.GT_GOMOKU_KQ, true, false, Constants.ST_BOARD));
        // Scene は igo と共通
    }

    public void OnClick_Othello()
    {
        go_global.g_game_type = Constants.GT_OTHELLO;
        if (go_global.original_size)
            StartCoroutine(Change_Scene("othello", 8, 8, Constants.AITP_NS, Constants.GL_HARD, 7, Constants.GT_OTHELLO_PN, Constants.GT_OTHELLO_KTQ,
                Constants.GT_OTHELLO_KQ, true, false, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("othello", 6, 6, Constants.AITP_NS, Constants.GL_HARD, 9, Constants.GT_OTHELLO_PN, Constants.GT_OTHELLO_KTQ,
                Constants.GT_OTHELLO_KQ, true, false, Constants.ST_BOARD));
    }

    public void OnClick_Shogi()
    {
        go_global.g_game_type = Constants.GT_SHOGI;
        if (go_global.original_size)
            StartCoroutine(Change_Scene("shogi", 9, 9, Constants.AITP_NS, Constants.GL_HARD, 4, Constants.GT_SHOGI_PN, Constants.GT_SHOGI_KTQ,
                Constants.GT_SHOGI_KQ, false, true, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("shogi", 5, 5, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_SHOGI_PN, Constants.GT_SHOGI_KTQ,
                Constants.GT_SHOGI_KQ, false, true, Constants.ST_BOARD));
    }

    public void OnClick_NoccaNocca()
    {
        go_global.g_game_type = Constants.GT_NOCCANOCCA;
        StartCoroutine(Change_Scene("nocca_nocca", 5, 8, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_NOCCANOCCA_PN, Constants.GT_NOCCANOCCA_KTQ,
            Constants.GT_NOCCANOCCA_KQ, false, false, Constants.ST_BOARD));
    }

    public void OnClick_ConnectFour()
    {
        go_global.g_game_type = Constants.GT_CONNECTFOUR;
        if (go_global.original_size)
            StartCoroutine(Change_Scene("ConectFour", 7, 6, Constants.AITP_NS, Constants.GL_HARD, 8, Constants.GT_CONNECTFOUR_PN, Constants.GT_CONNECTFOUR_KTQ,
                Constants.GT_CONNECTFOUR_KQ, true, false, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("ConectFour", 5, 5, Constants.AITP_NS, Constants.GL_HARD, 10, Constants.GT_CONNECTFOUR_PN, Constants.GT_CONNECTFOUR_KTQ,
                Constants.GT_CONNECTFOUR_KQ, true, false, Constants.ST_BOARD));
    }

    public void OnClick_Chess()
    {
        go_global.g_game_type = Constants.GT_CHESS;
        StartCoroutine(Change_Scene("Chess", 8, 8, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_CHESS_PN, Constants.GT_CHESS_KTQ,
            Constants.GT_CHESS_KQ, false, false, Constants.ST_BOARD));
    }

    public void OnClick_Checkers()
    {
        go_global.g_game_type = Constants.GT_CHECKERS;
        StartCoroutine(Change_Scene("Checkers", 8, 8, Constants.AITP_NS, Constants.GL_HARD, 9, Constants.GT_CHECKERS_PN, Constants.GT_CHECKERS_KTQ,
            Constants.GT_CHECKERS_KQ, false, false, Constants.ST_BOARD));
    }
    public void OnClick_Chinese_checkers()
    {
        go_global.g_game_type = Constants.GT_CHINESE_CHECKERS;
        if (go_global.original_size)
            StartCoroutine(Change_Scene("Chinese_checkers", 17, 17, Constants.AITP_NS, Constants.GL_HARD, 7, Constants.GT_CHINESE_CHECKERS_PN, Constants.GT_CHINESE_CHECKERS_KTQ,
            Constants.GT_CHINESE_CHECKERS_KQ, false, false, Constants.ST_BOARD));
        else
            StartCoroutine(Change_Scene("Chinese_checkers", 13, 13, Constants.AITP_NS, Constants.GL_HARD, 7, Constants.GT_CHINESE_CHECKERS_PN, Constants.GT_CHINESE_CHECKERS_KTQ,
            Constants.GT_CHINESE_CHECKERS_KQ, false, false, Constants.ST_BOARD));
    }

    public void OnClick_Mahjong()
    {
        go_global.g_game_type = Constants.GT_MAHJONG;
        StartCoroutine(Change_Scene("Mahjong", 1, 1, Constants.AITP_PMC, Constants.GL_HARD, 500, Constants.GT_MAHJONG_PN, Constants.GT_MAHJONG_KTQ,
            Constants.GT_MAHJONG_KQ, false, false, Constants.ST_KOMA_DATA));
    }

    public void OnClick_Suzumejong()
    {
        go_global.g_game_type = Constants.GT_SUZUMEJONG;
        StartCoroutine(Change_Scene("Suzumejong", 1, 1, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_SUZUMEJONG_PN, Constants.GT_SUZUMEJONG_KTQ,
            Constants.GT_SUZUMEJONG_KQ, false, false, Constants.ST_KOMA_DATA));
    }

    public void OnClick_Daifugo()
    {
        go_global.g_game_type = Constants.GT_DAIFUGO;
        StartCoroutine(Change_Scene("playing_cards", 1, 1, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_DAIFUGO_PN, Constants.GT_PLAYING_CARDS_KTQ,
            Constants.GT_PLAYING_CARDS_KQ, false, false, Constants.ST_KOMA_DATA));
    }
    public void OnClick_Poker()
    {
        go_global.g_game_type = Constants.GT_POKER;
        StartCoroutine(Change_Scene("playing_cards", 1, 1, Constants.AITP_NS, Constants.GL_HARD, 5, Constants.GT_POKER_PN, Constants.GT_PLAYING_CARDS_KTQ,
            Constants.GT_PLAYING_CARDS_KQ, false, false, Constants.ST_KOMA_DATA));
    }

    public void OnClick_origlnal()
    {
        go_global.original_size = !go_global.original_size;
    }

    public void OnClick_tutorial()
    {
        go_global.tutorial_flag = !go_global.tutorial_flag;
    }

    public void OnClick_exit()
    {
#if UNITY_EDITOR
        // Unityのエディタ上で実行している場合は、再生モードを停止します
        UnityEditor.EditorApplication.isPlaying = false;
#else
            // ビルドされた実際のアプリでは、アプリを終了します
            Application.Quit();
#endif
    }

    public void TriggerBlinkEffect()
    {
        if (blinkCoroutine != null) return;
        // 動いていなければ、起動して変数に参照を保存する
        ServerError.gameObject.SetActive(true);
        blinkCoroutine = StartCoroutine(BlinkRoutine());
    }

    private IEnumerator BlinkRoutine()
    {
        while (true)
        {
            // 表示状態を切り替える
            SetTextEnabled(!IsTextEnabled());

            // 指定した時間（秒）だけ待つ
            yield return new WaitForSeconds(blinkInterval);
        }
    }

    private bool IsTextEnabled()
    {
        if (ServerError != null) return ServerError.enabled;
        return false;
    }
    private void SetTextEnabled(bool state)
    {
        if (ServerError != null) ServerError.enabled = state;
    }

    private IEnumerator Change_Scene(string sname, int sizex, int sizey, int ai_type, int level, int depth, int max_player_num, int ktq, int kq, bool always_tm_flag, bool tm_mov_flag, int scene_type)
    {
#if TOGGLE_OFF
        go_global.g_ai_type = ai_type;
        go_global.g_player = Constants._1P;
        go_global.g_debug = 0;
        if (sname == "Chinese_checkers")
            go_global.g_player_num = 3;
        else if (sname == "Mahjong" || sname == "playing_cards")
            go_global.g_player_num = 4;
        else
            go_global.g_player_num = 2;
        go_global.g_search_depth = depth;
#else
        string selectedLabel_a = toggleGroup_a.ActiveToggles()
            .First().GetComponentsInChildren<Text>()
            .First(t => t.name == "Label").text;

        Debug.Log("selected " + selectedLabel_a);

        if (selectedLabel_a == "AZ")
            go_global.g_ai_type = Constants.AITP_AZ;
        else if (selectedLabel_a == "PMC")
            go_global.g_ai_type = Constants.AITP_PMC;
        else if (selectedLabel_a == "UCT")
            go_global.g_ai_type = Constants.AITP_UCT;
        else if (selectedLabel_a == "NS")
            go_global.g_ai_type = Constants.AITP_NS;
        else if (selectedLabel_a == "MTD")
            go_global.g_ai_type = Constants.AITP_MTD;
        else if (selectedLabel_a == "IIG")
            go_global.g_ai_type = Constants.AITP_IIG;
        else if (selectedLabel_a == "MM")
            go_global.g_ai_type = Constants.AITP_MM;
        else if (selectedLabel_a == "PS")
            go_global.g_ai_type = Constants.AITP_PS;
        else if (selectedLabel_a == "MB")
            go_global.g_ai_type = Constants.AITP_MB;
        else if (selectedLabel_a == "PSS")
            go_global.g_ai_type = Constants.AITP_PSS;
        else if (selectedLabel_a == "BR")
            go_global.g_ai_type = Constants.AITP_BR;
        else if (selectedLabel_a == "BRS")
            go_global.g_ai_type = Constants.AITP_BRS;
        else
            go_global.g_ai_type = ai_type;

        string selectedLabel_p = toggleGroup_p.ActiveToggles()
            .First().GetComponentsInChildren<Text>()
            .First(t => t.name == "Label").text;

        Debug.Log("selected " + selectedLabel_p);

        if (selectedLabel_p == "1P")
            go_global.g_player = Constants._1P;
        else if (selectedLabel_p == "2P")
            go_global.g_player = Constants._2P;

        string selectedLabel_d = toggleGroup_d.ActiveToggles()
            .First().GetComponentsInChildren<Text>()
            .First(t => t.name == "Label").text;

        Debug.Log("selected " + selectedLabel_d);

        if (selectedLabel_d == "1")
            go_global.g_debug = 1;
        else if (selectedLabel_d == "2")
            go_global.g_debug = 2;
        else if (selectedLabel_d == "3")
            go_global.g_debug = 3;
        else if (selectedLabel_d == "4")
            go_global.g_debug = 4;
        else // None
            go_global.g_debug = 0;


        string selectedLabel_pn = toggleGroup_pn.ActiveToggles()
            .First().GetComponentsInChildren<Text>()
            .First(t => t.name == "Label").text;

        Debug.Log("selected " + selectedLabel_pn);

        if (selectedLabel_pn == "2")
            go_global.g_player_num = 2;
        else if (selectedLabel_pn == "3")
            go_global.g_player_num = 3;
        else if (selectedLabel_pn == "4")
            go_global.g_player_num = 4;
        else if (selectedLabel_pn == "5")
            go_global.g_player_num = 5;
        else if (selectedLabel_pn == "6")
            go_global.g_player_num = 6;
        else // defult
            go_global.g_player_num = 9;

        if (sname == "Mahjong" || sname == "Suzumejong" || sname == "playing_cards")
        {
            if (go_global.g_player_num > 4)
                go_global.g_player_num = 4;
        }
        else if (sname == "Chinese_checkers")
        {
            if (go_global.g_player_num > 6)
                go_global.g_player_num = 3;
        }
        else
        {
            go_global.g_player_num = 2;
        }

        if (selectedLabel_a == "AZ")
            go_global.g_search_depth = 25;
        else if (selectedLabel_a == "PMC" || selectedLabel_a == "UCT")
            go_global.g_search_depth = 1000;
        else if (selectedLabel_a == "NS")
            go_global.g_search_depth = 3;
        else // defult
            go_global.g_search_depth = depth;

#endif
        //go_global.g_board_size = size.t_input;
        go_global.g_board_size = (sizex>sizey)?sizex:sizey;
        go_global.g_board_sizex = sizex;
        go_global.g_board_sizey = sizey;
        go_global.g_board_eheight = sizey+2;
        //go_global.g_ai_type = ai_type;
        go_global.retry_level = level;

        go_global.g_max_player_num = max_player_num;
        go_global.use_koma_type_min = new int[go_global.g_max_player_num];
        go_global.use_koma_type_max = new int[go_global.g_max_player_num];
        go_global.g_koma_type_match_flag = true;
        if(sname == "igo" || sname == "ConectFour" || sname == "Chess" || sname == "Checkers" || sname == "Chinese_checkers")
        {
            go_global.g_koma_type_match_flag = false;
        }

        go_global.g_tscore = new int[go_global.g_max_player_num];
        go_global.g_score = new int[go_global.g_max_player_num];

        go_global.g_scale = new Vector3[go_global.g_max_player_num];

        go_global.koma_type_quantity = ktq;
        go_global.koma_quantity_pt = kq;
        go_global.g_board = new int[go_global.g_board_size, go_global.g_board_size];
        go_global.g_leagal_board = new int[go_global.g_board_size, go_global.g_board_size];
        go_global.g_player_board = new int[go_global.g_board_size, go_global.g_board_size];
        //go_global.g_koma_data = new int[go_global.g_max_player_num, go_global.koma_type_quantity * go_global.KOMA_SAME_TYPE_QUANTITY];
        go_global.g_koma_data = new List<List<int>>(go_global.g_max_player_num);
        go_global.g_koma_data_extension = new List<int>();
        for (int i = 0; i < go_global.g_max_player_num; i++)
        {
            // 各行に新しい空のリストを追加
            go_global.g_koma_data.Add(new List<int>());
        }

        if(go_global.g_game_type == Constants.GT_MAHJONG)
        {
            go_global.g_koma_data_status = new List<List<int>>(go_global.g_max_player_num);
            for (int i = 0; i < go_global.g_max_player_num; i++)
            {
                go_global.g_koma_data_status.Add(new List<int>());
            }
        }


        go_global.g_ins_a = new GameObject[go_global.koma_type_quantity];

        if (scene_type == Constants.ST_BOARD)
        {
            go_global.g_goa = new GameObject[go_global.g_board_sizex, go_global.g_board_sizey, go_global.koma_type_quantity];
            go_global.g_koma_goa = null;
            go_global.g_koma_init_pos = new Vector3[0];
            go_global.g_koma_init_euler = new Vector3[go_global.g_max_player_num];
            go_global.g_koma_inc_pos = new Vector3[0];
            go_global.g_koma_inc_euler = new Vector3[0];
        }
        else
        {
            go_global.g_goa = null;
            go_global.g_koma_goa = new GameObject[go_global.koma_type_quantity, go_global.koma_quantity_pt];
            go_global.g_koma_init_pos = new Vector3[go_global.g_max_player_num];
            go_global.g_koma_init_euler = new Vector3[go_global.g_max_player_num];
            go_global.g_koma_inc_pos = new Vector3[go_global.g_max_player_num];
            go_global.g_koma_inc_euler = new Vector3[go_global.g_max_player_num];
            go_global.g_koma_indv_pos = new Vector3[go_global.g_max_player_num, go_global.koma_quantity_pt* go_global.koma_type_quantity];
            go_global.g_koma_indv_euler = new Vector3[go_global.g_max_player_num, go_global.koma_quantity_pt* go_global.koma_type_quantity];
            go_global.g_koma_indv_scale = new Vector3[go_global.g_max_player_num, go_global.koma_quantity_pt* go_global.koma_type_quantity];

            for(int p=0; p< go_global.g_max_player_num; p++) 
            {
                for (int idx = 0; idx < go_global.koma_quantity_pt* go_global.koma_type_quantity; idx++)
                {
                    go_global.g_koma_indv_scale[p,idx] = new Vector3(1.0f, 1.0f, 1.0f);
                }
            }

        }
        if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
        {
            go_global.g_oa_size = 10.0f;
        }
        else
        {
            go_global.g_oa_size = 7.2f;
        }

        if (tm_mov_flag) // shogi
            go_global.g_goa_tm = new GameObject[Constants.TMB_width * Constants.TMB_height, go_global.g_max_player_num, go_global.koma_type_quantity];
        else
            go_global.g_goa_tm = null;

        go_global.g_csa = new GameObject[go_global.g_board_sizex, go_global.g_board_sizey];

        go_global.always_tm_flag = always_tm_flag;
        go_global.hold_tm_flag = false;
        go_global.hold_flag = false;

        go_global.status_list = new List<Status>();
        go_global.status_list.Add(Status.title);

        go_global.tmsg = new List<TutorialMessage>();
        go_global.tutorial_reset_flag = true;

        // シーン切り替え処理
        SceneManager.UnloadSceneAsync("title");
        SceneManager.LoadSceneAsync("common", LoadSceneMode.Additive);

        var asyncLoad = SceneManager.LoadSceneAsync(sname, LoadSceneMode.Additive);
        asyncLoad.completed += x => SceneManager.SetActiveScene(SceneManager.GetSceneByName(sname));
        yield break;
    }

}
