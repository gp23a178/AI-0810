using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using System;
using System.Text;
using UnityEngine.UI;

public class CommonScene : MonoBehaviour
{
    public GameObject retry_button0;
    public GameObject retry_button1;
    public GameObject retry_button2;
    public GameObject pass_button;
    public GameObject BT;
    public GameObject TM_scrollbar;
    public GameObject next_round_button;
    

    Button pass_btn;
    public Text round;
    public Text turn;
    public Text Level;
    public Text _1P_tscore;
    public Text _2P_tscore;
    public Text _3P_tscore;
    public Text _4P_tscore;
    public Text pot_text;
    public Text _1P_score;
    public Text _2P_score;
    public Text Finishw;
    public Text Finishl;
    public Text Finishe;
    public Text PlsPass;
    public Text Staffmode;
    public Text leaf;
    public Text leaf_ave;
    public Text etime;
    public Text etime_ave;
    double ave_leaf;
    double ave_etime_m;
    double etime_m;
    Button btn;
    public Text t_frame_rate;
    int frame_rate;
    double sum_delta_time = 0f;
    int frame_num = 0;
    public AudioClip s_shot;
    public AudioClip s_ushot;
    public AudioClip s_card;
    public AudioClip s_win;
    public AudioClip s_win3;
    public AudioClip s_lose;
    AudioSource audioSource;
    private List<GameObject> instantiatedScrollbars = new List<GameObject>();

    public void OnClick_BT()
    {
        for (int i = 0; i < SceneManager.sceneCount; i++)
        {
            if (SceneManager.GetSceneAt(i).name != "manager")
            {
                SceneManager.UnloadSceneAsync(SceneManager.GetSceneAt(i).name);
            }
        }
        go_global.g_set_goa_flag = false;
        go_global.g_instance_done_flag = false;
        go_global.staff_mode_flag = false;
        var asyncLoad = SceneManager.LoadSceneAsync("title", LoadSceneMode.Additive);
        asyncLoad.completed += x => SceneManager.SetActiveScene(SceneManager.GetSceneByName("title"));
    }

    public void OnClick_pass()
    {
        go_global.pass_flag = true;
        if (go_global.g_game_type == Constants.GT_OTHELLO)
        {
            go_global.g_cand_flag = true;
        }
        Debug.Log("パス");  // ログを出力
    }

    public void OnClick_NextRound()
    {
        go_global.retry_flag = true;
        go_global.next_round_flag = true;
        go_global.init_card_flag = true;
        Debug.Log("Next Round");
    }

    

    public void OnClick_LV0()
    {
        go_global.retry_level = 0;
        go_global.retry_flag = true;
        go_global.tutorial_clear_flag = true;
        go_global.init_card_flag = true;
        Debug.Log("Retry_LV0");
    }

    public void OnClick_LV1()
    {
        go_global.retry_level = 1;
        if (go_global.g_game_type == Constants.GT_MAHJONG || go_global.g_game_type == Constants.GT_SUZUMEJONG || go_global.g_game_type == Constants.GT_DAIFUGO)
            go_global.g_player_num = 2;
        else if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
            go_global.g_player_num = 3;
        go_global.retry_flag = true;
        go_global.tutorial_clear_flag = true;
        go_global.init_card_flag = true;
        Debug.Log("Retry_LV1");
    }

    public void OnClick_LV2()
    {
        go_global.retry_level = 2;
        if (go_global.g_game_type == Constants.GT_MAHJONG || go_global.g_game_type == Constants.GT_SUZUMEJONG || go_global.g_game_type == Constants.GT_DAIFUGO)
            go_global.g_player_num = 4;
        else if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
            go_global.g_player_num = 6;
        go_global.retry_flag = true;
        go_global.tutorial_clear_flag = true;
        go_global.init_card_flag = true;
        Debug.Log("Retry_LV2");
    }

    private void Awake()
    {
        Finishw.enabled = false;
        Finishl.enabled = false;
        Finishe.enabled = false;
        PlsPass.enabled = false;
    }

    private void Start()
    {
        // 勝敗表示の初期設定
        if (go_global.g_game_type == Constants.GT_SHOGI)
        {
            Finishw.text = "勝利!!";
            Finishl.text = "敗北。。";
        }
        else if (go_global.g_game_type == Constants.GT_CONNECTFOUR)
        {
            Finishw.text = "赤の勝ち!";
            Finishl.text = "赤の負け。。";
        }
        else if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS || go_global.g_game_type == Constants.GT_DAIFUGO)
        {
            Finishw.text = "あなたの勝ち!";
            Finishl.text = "あなたの負け。。";
        }
        // score表示の初期設定
        if (go_global.g_game_type == Constants.GT_OTHELLO)
        {
            _1P_score.text = "黒: 4";
            _2P_score.text = "白: 4";
        }
        else
        {
            _1P_score.text = "";
            _2P_score.text = "";
        }

        //ポーカー以外の時はチップ数とラウンド表示を消す
        if (go_global.g_game_type != Constants.GT_POKER)
        {
            if (_1P_tscore != null) _1P_tscore.text = "";
            if (_2P_tscore != null) _2P_tscore.text = "";
            if (_3P_tscore != null) _3P_tscore.text = "";
            if (_4P_tscore != null) _4P_tscore.text = "";
            if (round != null) round.text = "";
            if (pot_text != null) pot_text.text = "";
        }

        Finishw.enabled = false;
        // leaf / etime表示の初期設定
        leaf.text = "";
        etime.text = " sec";
        leaf_ave.text = "";
        etime_ave.text = " sec";
        // Passボタンの初期設定
        if (go_global.g_game_type == Constants.GT_OTHELLO ||
            go_global.g_game_type == Constants.GT_IGO ||
            go_global.g_game_type == Constants.GT_CHINESE_CHECKERS ||
            go_global.g_game_type == Constants.GT_DAIFUGO ||
            go_global.g_game_type == Constants.GT_POKER)
        {
            pass_button.SetActive(true);
        }
        else
        {
            pass_button.SetActive(false);
        }

        
        pass_btn = pass_button.GetComponent<Button>();
        audioSource = GetComponent<AudioSource>();
        if (go_global.staff_mode_flag)
            Staffmode.enabled = true;
        else
            Staffmode.enabled = false;

        StartCoroutine(Tutorial_Display());
    }

    void Update()
    {
        // pass ボタンの制御
        ColorBlock colorblock = pass_btn.colors;
        if (go_global.g_game_type == Constants.GT_OTHELLO)
        {
            PlsPass.text = "どこにも置けないのでパスしてください";
            if (go_global.finish_state == '.' &&
               ((go_global.g_player == Constants._1P && go_global.g_1P_cand_num == 0) ||
                (go_global.g_player == Constants._2P && go_global.g_2P_cand_num == 0)))
            {
                colorblock.normalColor = Color.white;
                colorblock.selectedColor = Color.white;
                colorblock.disabledColor = new Color(0f, 1f, 0f, 0.5f);
                btn = pass_button.GetComponent<Button>();
                btn.interactable = true;
                PlsPass.enabled = true;
            }
            else
            {
                colorblock.normalColor = Color.gray;
                colorblock.selectedColor = Color.gray;
                colorblock.disabledColor = new Color(1f, 1f, 1f, 0.5f);
                btn = pass_button.GetComponent<Button>();
                btn.interactable = false;
                PlsPass.enabled = false;
            }
            pass_btn.colors = colorblock;
        }
        if (go_global.g_game_type == Constants.GT_CHINESE_CHECKERS)
        {
            PlsPass.text = "連続ジャンプしない場合はパスしてください";
            btn = pass_button.GetComponent<Button>();
            if (go_global.g_status == Status.select_mov && go_global.g_koma_data_extension.Count > 1)
            {
                btn.interactable = true;
                PlsPass.enabled = true;
            }
            else
            {
                btn.interactable = false;
                PlsPass.enabled = false;
            }
        }
        if (go_global.g_game_type == Constants.GT_DAIFUGO)
        {
            btn = pass_button.GetComponent<Button>();
            if (go_global.g_status == Status.select_mov)
            {
                btn.interactable = true;
            }
            else
            {
                btn.interactable = false;
            }
        }
        if (go_global.g_game_type == Constants.GT_POKER)
        {
            btn = pass_button.GetComponent<Button>();

            int current_phase = go_global.g_phase;

            // 自分のターンの時
            if (go_global.g_status == Status.select_mov)
            {
                // Pass(交換完了・チェック)ボタンはターン中なら常に押せる
                btn.interactable = true;
            }
            // 相手のターンなどの待機中はすべて押せなくする（暗くする）
            else
            {
                btn.interactable = false;
            }
        }

        // Retry ボタンの制御
        if (go_global.g_game_type != Constants.GT_OTHELLO)
            retry_button0.SetActive(false);
        if (go_global.win_status >= 1)
            retry_button1.SetActive(true);
        else
            retry_button1.SetActive(false);
        if (go_global.win_status >= 2)
            retry_button2.SetActive(true);
        else
            retry_button2.SetActive(false);
        if (go_global.g_status == Status.select_mov || go_global.g_status == Status.wait_retry)
        {
            btn = retry_button0.GetComponent<Button>();
            btn.interactable = true;
            btn = retry_button1.GetComponent<Button>();
            btn.interactable = true;
            btn = retry_button2.GetComponent<Button>();
            btn.interactable = true;
            btn = BT.GetComponent<Button>();
            btn.interactable = true;
        }
        else
        {
            btn = retry_button0.GetComponent<Button>();
            btn.interactable = false;
            btn = retry_button1.GetComponent<Button>();
            btn.interactable = false;
            btn = retry_button2.GetComponent<Button>();
            btn.interactable = false;
            btn = BT.GetComponent<Button>();
            btn.interactable = false;
        }
        // SCORE 表示の制御
        if (go_global.g_game_type == Constants.GT_OTHELLO)
        {
            _1P_score.text = "黒: " + go_global.g_score[Constants._1P].ToString();
            _2P_score.text = "白: " + go_global.g_score[Constants._2P].ToString();
        }
        else if (go_global.g_game_type == Constants.GT_POKER)
        {
            // C++エンジンが管理している本来のスコア（g_tscore）をそのまま表示する
            _1P_tscore.text = "1P: " + go_global.g_tscore[Constants._1P].ToString();
            _2P_tscore.text = "2P: " + go_global.g_tscore[Constants._2P].ToString();
            _3P_tscore.text = "3P: " + go_global.g_tscore[Constants._3P].ToString();
            _4P_tscore.text = "4P: " + go_global.g_tscore[Constants._4P].ToString();

            // ポット（総額）の表示
            if (pot_text != null && go_global.g_koma_data_extension != null && go_global.g_koma_data_extension.Count > 1)
            {
                pot_text.text = "POT: " + go_global.g_koma_data_extension[1].ToString();
            }
        }
        else
        {
            // ポーカー以外の時はチップ数を消去する
            if (_1P_tscore != null) _1P_tscore.text = "";
            if (_2P_tscore != null) _2P_tscore.text = "";
            if (_3P_tscore != null) _3P_tscore.text = "";
            if (_4P_tscore != null) _4P_tscore.text = "";
            if (pot_text != null) pot_text.text = "";
        }

        // leaf / etime表示の制御
        leaf.text = go_global.leaf.ToString();
        etime_m = (double)go_global.etime / 1000.0;
        etime.text = etime_m.ToString("F3") + " sec";
        ave_leaf = (double)go_global.total_leaf / (double)go_global.mov_num;
        ave_etime_m = (double)go_global.total_etime / (double)go_global.mov_num / 1000.0;
        leaf_ave.text = ave_leaf.ToString("F1");
        etime_ave.text = ave_etime_m.ToString("F3") + " sec";
        // frame rate表示
        frame_num++;
        sum_delta_time += Time.deltaTime;
        if (sum_delta_time > 1.0f)
        {
            frame_rate = (int)((double)frame_num / sum_delta_time + 0.5f);
            t_frame_rate.text = frame_rate.ToString();
            frame_num = 0;
            sum_delta_time = 0f;
        }
        // LEVEL 表示の制御
        if (go_global.retry_level == Constants.GL_EASY)
        {
            Level.text = "EASY";
            Level.color = Color.blue;
        }
        else if (go_global.retry_level == Constants.GL_NORMAL)
        {
            Level.text = "NORMAL";
            Level.color = Color.yellow;
        }
        else if (go_global.retry_level == Constants.GL_HARD)
        {
            Level.text = "HARD";
            Level.color = Color.red;
        }
        int player = go_global.g_next_player + 1;
        if (go_global.g_status == Status.select_mov)
        {
            turn.text = player.ToString() + "P(あなた)の番";
        }
        else if (go_global.g_status == Status.recv_board)
        {
            turn.text = player.ToString() + "P(AI)思考中";
        }
        else if (go_global.g_status == Status.wait_retry)
        {
            turn.text = "終局";
        }
        if (go_global.g_status == Status.select_mov)
        {
            int round_value = go_global.g_round + 1;

            // --- 修正箇所：ポーカーの場合は専用の配列からフェーズを取得する --- <- これはNG poker もちゃんと共通変数を使うべき。
            int display_phase = go_global.g_phase;
            /*
            if (go_global.g_game_type == Constants.GT_POKER && go_global.g_koma_data_extension != null && go_global.g_koma_data_extension.Count > 0)
            {
                display_phase = go_global.g_koma_data_extension[0]; // EXT_PHASEは0番目に入っている
            }
            */

            if (go_global.g_max_round > 1 && go_global.g_max_phase > 1)
            {
                round.text = "Phase:" + display_phase.ToString() + " Round:" + round_value.ToString() + "/" + go_global.g_max_round.ToString();
            }
            else if (go_global.g_max_round > 1)
            {
                round.text = "Round:" + round_value.ToString() + "/" + go_global.g_max_round.ToString();
            }
            else
            {
                round.text = "";
            }
        }
        if (go_global.audio_win_flag)
        {
            go_global.audio_win_flag = false;
            if (go_global.g_game_type == Constants.GT_OTHELLO && go_global.retry_level == 0)
                audioSource.PlayOneShot(s_lose);
            else if (go_global.g_game_type == Constants.GT_OTHELLO && go_global.retry_level == 2)
                audioSource.PlayOneShot(s_win3);
            else
                audioSource.PlayOneShot(s_win);
        }
        if (go_global.audio_lose_flag)
        {
            go_global.audio_lose_flag = false;
            if (go_global.g_game_type == Constants.GT_OTHELLO && go_global.retry_level == 0)
                audioSource.PlayOneShot(s_win3);
            else
                audioSource.PlayOneShot(s_lose);
        }
        if (go_global.audio_shot_flag)
        {
            go_global.audio_shot_flag = false;
            if (go_global.g_game_type == Constants.GT_POKER)
                audioSource.PlayOneShot(s_card);
            else if (go_global.g_last_player == go_global.g_player)
                audioSource.PlayOneShot(s_shot);
            else
                audioSource.PlayOneShot(s_ushot);
        }
        if (go_global.g_game_type != Constants.GT_MAHJONG && go_global.g_game_type != Constants.GT_SUZUMEJONG)
        {
            int win_player = go_global.finish_state - '0';
            if (win_player == go_global.g_player)
            {
                Finishw.enabled = true;
            }
            else if (0 <= win_player && win_player < go_global.g_player_num)
            {
                Finishl.enabled = true;
            }
            else if (go_global.finish_state == 'e')
            {
                Finishe.enabled = true;
            }
            else
            {
                Finishw.enabled = false;
                Finishl.enabled = false;
                Finishe.enabled = false;
            }
        }
        if (go_global.g_max_round > 1)
        {
            if (go_global.g_status == Status.wait_retry)
                next_round_button.SetActive(true);
            else
                next_round_button.SetActive(false);
        }
        else
        {
            next_round_button.SetActive(false);
        }
    }

    private IEnumerator Tutorial_Display()
    {
        if (go_global.tmsg == null)
        {
            Debug.LogError("エラー：go_global.tmsg（リスト）が null（初期化漏れ）です！");
            yield break;
        }
        Canvas targetCanvas = FindFirstObjectByType<Canvas>();
        if (!go_global.tutorial_flag)
            yield break;
        while (true)
        {
            if (go_global.tutorial_clear_flag)
            {
                go_global.tutorial_clear_flag = false;
                ClearInstantiatedObjects();
                Debug.Log("表示クリア！");
            }

            while (go_global.g_koma_data_lock_flag)
            {
                yield return null;
            }
            while (go_global.tmsg.Count > 0)
            {
                while (go_global.g_koma_data_lock_flag)
                    yield return null;
                GameObject instance = Instantiate(TM_scrollbar, targetCanvas.transform, false);
                instantiatedScrollbars.Add(instance);
                TM_Scroll script = instance.GetComponent<TM_Scroll>();
                script.Init(go_global.tmsg[go_global.tmsg.Count - 1]);
                go_global.tmsg.RemoveAt(go_global.tmsg.Count - 1);
                Debug.Log("TM" + go_global.tmsg.Count);
            }
            yield return null;
        }
    }

    private void ClearInstantiatedObjects()
    {
        foreach (GameObject obj in instantiatedScrollbars)
        {
            if (obj != null)
            {
                Destroy(obj);
            }
        }
        instantiatedScrollbars.Clear();
    }
}