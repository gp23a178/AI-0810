//#define EXE_ENGINE

#if EXE_ENGINE
#define STDIOMODE  //コメントアウトすれば TCPIP で engineとやり取り
#endif

using System;
using System.Collections;
using System.Collections.Generic;
using System.Net.Sockets;
using System.Text;
using NUnit;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;
using System.Threading.Tasks;
using System.Diagnostics;
using Debug = UnityEngine.Debug; // Debugの別名をUnityEngine.Debugに設定

public class ManagerScene : MonoBehaviour
{

    NetworkStream stream = null;
    private ConnectionManager connectionManager; // ConnectionManagerクラスのインスタンス

    byte[] readbuf;
    EGTPCOM gtp_type;

    // --- 描画頻度の間引き（ほとんどの画素が変化しないアイドル時にGPU/CPU負荷を下げる） ---
    const int IDLE_RENDER_INTERVAL = 4;  // アイドル時は N フレームに1回だけ実描画
    // 何か動きがあってからフル描画を維持するフレーム数。
    // 駒移動(shogi/Move.cs: 0.5s)・オセロの反転(othello/Turn.cs: 1.0s)等、
    // 個々のアニメーション完了を直接検知していないため、既知の最長アニメーションより
    // 十分長い余裕(90f=1.5s@60fps)を持たせてカクつきを防ぐ。
    const int ACTIVE_GRACE_FRAMES = 90;
    int renderActiveGrace = ACTIVE_GRACE_FRAMES;
    Vector2 lastMousePos;
    Status lastStatus = Status.title;

    // Start is called before the first frame update
    void Start()
    {
#if EXE_ENGINE
        Debug.Log(Application.dataPath);
        go_global.proc = new System.Diagnostics.Process();
        go_global.proc.StartInfo.FileName = Application.dataPath + "/" + "SlothGo.exe";   // 起動させる別アプリ名をここに入れて下さい(フルパス指定でも可) 
#if STDIOMODE
        go_global.proc.StartInfo.UseShellExecute = false;
        go_global.proc.StartInfo.RedirectStandardInput = true;               // StandardInput から入力を読み取る(既定値：false)
        go_global.proc.StartInfo.RedirectStandardOutput = true;              // 出力を StandardOutput に書き込むかどうか(既定値：false)
        go_global.proc.StartInfo.RedirectStandardError = true;              // 出力を StandardError に書き込むかどうか(既定値：false)
        go_global.proc.StartInfo.CreateNoWindow = true;                      // プロセス用の新しいウィンドウを作成せずにプロセスを起動するかどうか(既定値：false)
        // 外部プロセスのStandardOutput ストリームに行を書き込む度に発火されるイベント
        go_global.proc.OutputDataReceived += new System.Diagnostics.DataReceivedEventHandler(OnStandardOut);
        go_global.proc.ErrorDataReceived += new System.Diagnostics.DataReceivedEventHandler(OnStandardError);
        go_global.proc.StartInfo.Arguments = "-ngs";
#else
        go_global.proc.StartInfo.Arguments = "-ngt";
#endif
        go_global.proc.Start();
#if STDIOMODE
        go_global.proc.BeginOutputReadLine();
        go_global.proc.BeginErrorReadLine();
#endif
#endif

        Application.targetFrameRate = 60;
        StartCoroutine(SendGTP());
#if !STDIOMODE
        //connectionManager = new ConnectionManager(); // インスタンスを初期化
        connectionManager = new GameObject("ConnectionManagerObject").AddComponent<ConnectionManager>();
        ConnectToServer(); // 接続を開始
        StartCoroutine(ReadMessage());
#endif

        SceneManager.LoadScene("title", LoadSceneMode.Additive);
    }

    // Update is called once per frame
    void Update()
    {
        UpdateRenderThrottle();
    }

    // 入力やゲーム状態に動きがない間は実際のレンダリングを間引く。
    // Update/EventSystem は毎フレーム動くため入力の取りこぼしは発生しない。
    void UpdateRenderThrottle()
    {
        bool activity = false;

        if (Mouse.current != null)
        {
            Vector2 pos = Mouse.current.position.ReadValue();
            if (pos != lastMousePos)
                activity = true;
            lastMousePos = pos;

            if (Mouse.current.leftButton.isPressed || Mouse.current.rightButton.isPressed)
                activity = true;
        }

        if (go_global.g_status != lastStatus)
        {
            activity = true;
            lastStatus = go_global.g_status;
        }

        if (go_global.g_gen_playmessage_flag || go_global.g_gen_candmessage_flag)
            activity = true;

        // nocca_nocca の盤面確認カメラ/ライトはホバー中ずっと動き続けるため、専用フラグで検知する
        if (go_global.g_camera_pan_active || go_global.g_light_pan_active)
            activity = true;

        renderActiveGrace = activity ? ACTIVE_GRACE_FRAMES : Mathf.Max(0, renderActiveGrace - 1);

        OnDemandRendering.renderFrameInterval = (renderActiveGrace > 0) ? 1 : IDLE_RENDER_INTERVAL;
    }

    private void OnDestroy()
    {
        stream?.Dispose();
        stream = null;
    }

    private async void ConnectToServer()
    {

#if EXE_ENGINE
        await Task.Delay(200); // 200ミリ秒
#endif

        Debug.Log("接続試行を開始します...");

        // ConnectToAnyServer()メソッドを非同期で呼び出し、結果を待つ
        // この間、他の処理は継続される
        var connectedStream = await connectionManager.ConnectToAnyServer();
        if (this == null)
        {
            connectedStream?.Dispose();
            return;
        }
        stream = connectedStream;

        if (stream != null)
        {
            Debug.Log("サーバーに接続しました！");
            // streamを使ってデータの送受信処理を開始...
        }
        else
        {
            go_global.server_error = true;
            Debug.LogError("サーバーに接続できませんでした。");
        }
    }
    void OnStandardOut(object sender, System.Diagnostics.DataReceivedEventArgs e)
    {
        if (!String.IsNullOrEmpty(e.Data))
        {
            //Debug.Log("DeployMessage");
            DeployMessage_imm(e.Data);
            //Debug.Log("DeployMessage_end");
        }
        else
            Debug.Log("No STDOUT");
    }
    void OnStandardError(object sender, System.Diagnostics.DataReceivedEventArgs e)
    {
        if (!String.IsNullOrEmpty(e.Data))
            Debug.Log("STDERROR:"+e.Data);
        else
            Debug.Log("No STDERROR");
    }

    private IEnumerator SendGTP()
    {
        Debug.Log("START");
        readbuf = new byte[3000];

        while (true)
        {
            if (go_global.g_send_flag == false) // 2重発行防止用
            {
                //Debug.Log(go_global.g_status);
                if (go_global.g_status == Status.send_play)
                {
                    StartCoroutine(SendMessage_imm(go_global.play_message));
                    go_global.g_send_flag = true;
                }
                else if (go_global.g_status == Status.send_genmove && go_global.g_genmove_flag == true)
                { // genmove message ができてから send 
                    StartCoroutine(SendMessage_imm(go_global.genmove_message));
                    go_global.g_send_flag = true;
                }
                else if (go_global.g_status == Status.send_pass)
                {
                    StartCoroutine(SendMessage_imm("play " + ReadOnly.player_name[go_global.g_player] + " pass"));
                    go_global.g_send_flag = true;
                }
                else if (go_global.g_status == Status.send_cand)
                {
                    StartCoroutine(SendMessage_imm(go_global.cand_message));
                    go_global.g_send_flag = true;
                }
                else if (go_global.g_status == Status.init_board)
                {
                    string db;
                    if (go_global.g_debug == 0)
                        db = "";
                    else
                        db = " d" + go_global.g_debug.ToString();

                    string sm;
                    if (go_global.staff_mode_flag)
                        sm = " staff";
                    else
                        sm = "";

                    string tu;
                    if (go_global.tutorial_flag && go_global.tutorial_reset_flag)
                    {
                        tu = " tu";
                        go_global.tutorial_reset_flag = false; // 1度リセットしたら title に戻らない限りリセットしない
                        Debug.Log("TUリセット");
                    }
                    else if (go_global.tutorial_flag)
                    {
                        tu = " tn";
                        Debug.Log("TNリセット");
                    }
                    else
                    {
                        tu = "";
                        Debug.Log("TUリセットなし");
                    }

                    string nr;
                    if (go_global.next_round_flag)
                    {
                        nr = " nr";
                        go_global.next_round_flag = false;
                    }
                    else
                    {
                        nr = "";
                    }

                    Debug.Log("tf = " + go_global.tutorial_flag);

                    StartCoroutine(SendMessage_imm("clear_board" +
                            " gm " + go_global.g_game_type +
                            " bs " + go_global.g_board_sizex + " " + go_global.g_board_sizey +
                            " pn " + go_global.g_player_num +
                            " fp " + Constants._1P +
                            " ai " + go_global.g_ai_type +
                            " lv " + go_global.retry_level +
                            " dp " + go_global.g_search_depth +
                            " mo 0" +
                            " md 2" + tu + nr + db + sm));
                    go_global.g_send_flag = true;
                }
                else if (go_global.g_status == Status.send_assist)
                {
                    StartCoroutine(SendMessage_imm(go_global.assist_message));
                    go_global.g_send_flag = true;
                }
            }

            yield return null;
        }

    }

    private IEnumerator ReadMessage()
    {
        while (true)
        {
            while (go_global.g_status != Status.recv_board && go_global.g_status != Status.recv_assist)
            {
                yield return null;
            }
            Encoding enc = Encoding.UTF8;
            //stream = GetNetworkStream();
            int bytes = stream.Read(readbuf, 0, readbuf.Length);
            int offset = 0;

            while (bytes > 0)
            {
                string message = enc.GetString(readbuf, offset, bytes);
                int deploy_size = DeployMessage_imm(message);

                if(deploy_size <= 0)
                {
                    break; // 無限ループ防止用
                }

                if (bytes != deploy_size)
                {
                    Debug.Log("msize=" + bytes + " deply=" + deploy_size);
                }
                offset += deploy_size;
                bytes -= deploy_size;
                yield return null;
            }

            yield return null;
        }
    }

    private IEnumerator SendMessage_imm(string message)
    {
#if STDIOMODE
        Debug.Log("send gtp: "+message);
        go_global.proc?.StandardInput.WriteLine(message);
#else
        if (stream == null)
        {
            stream = GetNetworkStream();
        }
        //サーバーにデータを送信する
        Encoding enc = Encoding.UTF8;
        Debug.Log("send " + message);
        byte[] sendBytes = enc.GetBytes(message);
        //データを送信する
        stream.Write(sendBytes, 0, sendBytes.Length);
#endif
        yield break;
    }
    int ParseData(string message, ref int count)
    {
        if (count >= message.Length) return -1;

        bool sign_flag = false;
        // 基準値 '~' - '0' = 78
        int base_val = '~' - '0';

        if (message[count] == '-')
        {
            sign_flag = true;
            count++;
        }

        // パターンA: 1文字目が '0' 以上 '}' 以下の場合は、1文字の単純な数値（78以下）
        // ※末尾マークの '~' はここでは引っかからないように、'}' 以下にする
        if (message[count] >= '0' && message[count] <= '}')
        {
            int data = message[count++] - '0';
            return sign_flag ? -data : data;
        }

        // パターンB: 3bit符号化されている場合（79以上の数値）
        else
        {
            int data = 0;
            while (true)
            {
                // 末尾マーク '~' に到達したらループ終了
                if (message[count] == '~')
                {
                    count++; // '~' の分カウントを進める
                    break;
                }

                // 3bitずつ復元
                data <<= 3;
                data += message[count++] - '!';
            }

            // 最初に引かれていた 78 をここで足し戻す
            data += base_val;

            return sign_flag ? -data : data;
        }
    }

    int DeployMessage_imm(string message)
    {
        //message = message.Replace("\r", "").Replace("\n", "");
        string debugMessage = message.Replace("\r", "").Replace("\n", "").Replace("\x03", "[SEP]");
        Debug.Log(debugMessage);

        //Debug.Log("illegal_idx = " + message[Constants.B_ILLEGAL_IDX]);
        //Debug.Log("end_idx = " + message[Constants.B_END_IDX]);
        //Debug.Log(message.Length);

        go_global.b_extend_num = message[Constants.B_EXTEND_ST] - ' ';

        if(go_global.b_extend_num == 0)
        {
            return AssistMessage(message);
        }

        if(message.Length < (Constants.B_GTPCOM-1))
        {
            Debug.Log("message Error! " + message.Length);
#if UNITY_EDITOR
            // Unityのエディタ上で実行している場合は、再生モードを停止します
            UnityEditor.EditorApplication.isPlaying = false;
#endif
        }

        gtp_type = (EGTPCOM)(message[Constants.B_GTPCOM] - '0'); // ILLEGAL_IDX とともに要リファクタリング

        if (gtp_type == EGTPCOM.GC_GENMOV)
        {
            go_global.mov_num += 1;
            go_global.leaf = 0;
            go_global.etime = 0;
            for (int dnum = 0; dnum < Constants.B_DIGITNUM; dnum++)
            {
                go_global.leaf *= 10;
                go_global.etime *= 10;
                go_global.leaf += message[Constants.B_NUMLEAF + dnum] - '0';
                go_global.etime += message[Constants.B_ELASPTIME + dnum] - '0';
            }
            go_global.total_leaf += go_global.leaf;
            go_global.total_etime += go_global.etime;
        }

        // messega の受信処理
        if (message[Constants.B_ILLEGAL_IDX] == '0' || message[Constants.B_ILLEGAL_IDX] == '1' || message[Constants.B_ILLEGAL_IDX] == 'n')// '0' / '1' はレガシーパラメータ。そのうち条件カットする
        {
            if (message[Constants.B_END_IDX] != '.')
            {
                go_global.finish_state = message[Constants.B_END_IDX];
                go_global.finish_flag = true;
                Debug.Log("finish " + message[Constants.B_END_IDX]);
            }
        }
        else if (message[Constants.B_ILLEGAL_IDX] == '9' || message[Constants.B_ILLEGAL_IDX] == 'i')// INIT BOARD 用 '9' はレガシーパラメータ
        {
            go_global.g_last_mov_x = -1; //初期化
            go_global.g_last_mov_y = -1; //初期化
        }
        else if (message[Constants.B_ILLEGAL_IDX] == '-')
            go_global.g_irregular_mv = true;
        else
        {
            Debug.Log("B_ILLEGAL_IDXに想定外の値");
            Debug.Log(message[Constants.B_ILLEGAL_IDX]);
        }

        if (message[Constants.B_MAX_ROUND] != '.')
        {
            go_global.g_max_round = message[Constants.B_MAX_ROUND] - '0';
        }
        if (message[Constants.B_ROUND] != '.')
        {
            go_global.g_round = message[Constants.B_ROUND] - '0';
        }
        if (message[Constants.B_MAX_PHASE] != '.')
        {
            go_global.g_max_phase = message[Constants.B_MAX_PHASE] - '0';
        }
        if (message[Constants.B_PHASE] != '.')
        {
            go_global.g_phase = message[Constants.B_PHASE] - '0';
        }
        /*
        for (int pn = Constants._1P; pn < go_global.g_player_num; pn++)
        {
            if (message[Constants.B_1P_TSCORE_IDX + pn] != '.')
                go_global.g_tscore[pn] = message[Constants.B_1P_TSCORE_IDX + pn] - '0';
        }

        for (int pn = Constants._1P; pn < go_global.g_player_num; pn++) {
            if (message[Constants.B_1P_SCORE_IDX + pn] != '.')
                go_global.g_score[pn] = message[Constants.B_1P_SCORE_IDX + pn] - '0';
            Debug.Log("score =" + go_global.g_score[pn]);
        }
        */
        //Debug.Log("score =" + go_global.g_score[0] + ' ' + go_global.g_score[1]);

        go_global.g_1P_cand_num = message[Constants.B_1P_CANMOV_IDX] - '0';
        go_global.g_2P_cand_num = message[Constants.B_2P_CANMOV_IDX] - '0';
    
        if (message[Constants.B_PLAYER_NAME] != '.')
        {
            go_global.g_last_player = message[Constants.B_PLAYER_NAME] - '0';
            //Debug.Log(go_global.g_last_mov_x.ToString());
        }

        if (message[Constants.B_MOV_X] == '+' && message[Constants.B_MOV_Y] == '+' )
        {
            go_global.rcv_pass_flag = true;
        }
        
        if (message[Constants.B_MOV_X] != '.')
        {
            go_global.g_last_mov_x = message[Constants.B_MOV_X] - '@' - 1; // gui では盤上の座標は0から
            //Debug.Log(go_global.g_last_mov_x.ToString());
        }

        if (message[Constants.B_MOV_Y] != '.')
        {
            go_global.g_last_mov_y = message[Constants.B_MOV_Y] - '@' - 1; // gui では盤上の座標は0から
            //Debug.Log(go_global.g_last_mov_y.ToString());
        }
        
        if (message[Constants.B_AINFO] != '.')
        {
            go_global.g_ainfo = message[Constants.B_AINFO];
        }

        //Debug.Log("last_mov" + go_global.g_last_mov_x + go_global.g_last_mov_y);

        go_global.g_player_num = message[Constants.B_PLAYER_NUM] - '0';

        if(message[Constants.B_NEXT_PLAYER] >= '0')
            go_global.g_next_player = message[Constants.B_NEXT_PLAYER] - '0';
        else
            go_global.g_next_player = Constants._1P;
        Debug.Log("next_player = "+(go_global.g_next_player+1) +"P");

        int count = go_global.b_extend_num;

        // score 情報

        for (int pn = Constants._1P; pn < go_global.g_player_num; pn++)
        {
            int data = ParseData(message, ref count);
            go_global.g_tscore[pn] = data;
        }

        for (int pn = Constants._1P; pn < go_global.g_player_num; pn++)
        {
            int data = ParseData(message, ref count);
            go_global.g_score[pn] = data;
        }
        if (message[count++] != '/') //区切り文字チェック
        {
            Debug.Log("score / not found " + message[count - 1]);
        }

        int boardStart = count;

        // board 情報
        for (int y = 0; y < go_global.g_board_sizey; y++)
        {
            for (int x = 0; x < go_global.g_board_sizex; x++)
            {
                if (message[count] == '.')
                {
                    go_global.g_board[x, y] = 0;
                }
                else
                {
                    go_global.g_board[x, y] = (message[count]) - '@';
                }
                count++;
            }
        }

        if (message[count++] != '/') //区切り文字チェック
        {
            Debug.Log("board / not found " + message[count - 1]);
        }

        // player board 情報
        for (int y = 0; y < go_global.g_board_sizey; y++)
        {
            for (int x = 0; x < go_global.g_board_sizex; x++)
            {
                if (message[count] == '.')
                {
                    go_global.g_player_board[x, y] = -1;
                }
                else
                {
                    go_global.g_player_board[x, y] = (message[count]) - '1';
                }
                count++;
            }
            //Debug.Log($"{go_global.g_player_board[0, y]}{go_global.g_player_board[1, y]}{go_global.g_player_board[2, y]}" +
            //    $"{go_global.g_player_board[3, y]}{go_global.g_player_board[4, y]}{go_global.g_player_board[5, y]}" +
            //    $"{go_global.g_player_board[6, y]}{go_global.g_player_board[7, y]}{go_global.g_player_board[8, y]}");
        }

        if (message[count++] != '/') //区切り文字チェック
        {
            Debug.Log("player board / not found " + message[count - 1]);
        }

        // cand 情報
        for (int y = 0; y < go_global.g_board_sizey; y++)
        {
            for (int x = 0; x < go_global.g_board_sizex; x++)
            {
                if (message[count] == '@')
                {
                    go_global.g_leagal_board[x, y] = 1;
                }
                else
                {
                    go_global.g_leagal_board[x, y] = 0;
                }
                count++;
            }
        }

        if (message[count++] != '/') //区切り文字チェック
        {
            Debug.Log("cand / not found " + message[count - 1]);
        }

        if (count != boardStart + 3 * (go_global.g_board_sizex * go_global.g_board_sizey + 1))
        {
            Debug.Log("Error: messege count");
        }

        go_global.g_koma_data_lock_flag = true;//書き換える間は lock する
        int max_pnum = message[count++] - '0';

        if (max_pnum != go_global.g_max_player_num)
        {
            Debug.Log("Warning: different max_pnum and g_max_player_num");
            Debug.Log(max_pnum);
            Debug.Log(go_global.g_max_player_num);
        }

        /*
        for (int j = 0; j < max_pnum; j++)
        {
            for (int i = 0; i < go_global.koma_type_quantity * go_global.KOMA_SAME_TYPE_QUANTITY; i++)
            {
                go_global.g_koma_data[j, i] = 0;
            }
        }
        */

        for (int j = 0; j < max_pnum; j++)
        {
            int num_koma = 0;
            while (message[count] == '+')
            {
                num_koma += ('~' - '0'); // =78
                count++;
            }
            num_koma += message[count++] - '0';
            if (message[count + num_koma] != '.') //ちゃんと区切りの . があるか確認
            {
                Debug.Log("Erro:num_koma p=" + j + " idx=" + num_koma);
                break;
            }
            //Debug.Log("Erro:j=" + j);
            go_global.g_koma_data[j].Clear();
            if (go_global.g_game_type == Constants.GT_MAHJONG)
                go_global.g_koma_data_status[j].Clear();
            for (int i = 0; i < num_koma; i++)
            {
                go_global.g_koma_data[j].Add(message[count + i] - '@');
                if (go_global.g_game_type == Constants.GT_MAHJONG && j >= Constants.FURO_1P)
                {
                    i++;
                    go_global.g_koma_data_status[j].Add(message[count + i] - '@');
                }
            }
            count += (num_koma+1);

            /*
            string km_dt = "P" + (j + 1);
            for(int idx = 0; idx< go_global.g_koma_data[j].Count; ++idx)
            {
                km_dt += " ";
                km_dt += go_global.g_koma_data[j][idx];
            }
            Debug.Log(km_dt);

            if(go_global.g_koma_data_status[j].Count != 0)
            {
                string kms_dt = "SP" + (j + 1);
                for (int idx = 0; idx < go_global.g_koma_data_status[j].Count; ++idx)
                {
                    kms_dt += " ";
                    kms_dt += go_global.g_koma_data_status[j][idx];
                }
                Debug.Log(kms_dt);
            }
            */
        }
        count++; // '/'


        go_global.g_koma_data_extension = new List<int>();
        int koma_data_ext_size = message[count++] - '0';
        //Debug.Log(koma_data_ext_size);
        for (int j = 0; j < koma_data_ext_size; j++)
        {
            if (message[count] >= '0')
                go_global.g_koma_data_extension.Add(message[count++] - '0');
            else
            {
                int data = ParseData(message, ref count);
                go_global.g_koma_data_extension.Add(data);
            }
        }
        //for (int j = 0; j < koma_data_ext_size; j++)
        //    Debug.Log(go_global.g_koma_data_extension[j]);
        go_global.tutorial_flag = false;
        if (message[count] == 'T') // Tutorial Message ありの場合
        {
            Debug.Log("Tutorial");
            go_global.tutorial_flag = true;
            count++;

            while (message[count] != 'E')
            {
                var tm = new TutorialMessage();
                tm.fontsize = ParseData(message, ref count);
                byte bR = (byte)ParseData(message, ref count);
                byte bG = (byte)ParseData(message, ref count);
                byte bB = (byte)ParseData(message, ref count);
                byte bA = (byte)ParseData(message, ref count);
                tm.fontcolor = new Color32(bR, bG, bB, bA);
                bR = (byte)ParseData(message, ref count);
                bG = (byte)ParseData(message, ref count);
                bB = (byte)ParseData(message, ref count);
                bA = (byte)ParseData(message, ref count);
                tm.backcolor = new Color32(bR, bG, bB, bA);
                tm.pos_x = ParseData(message, ref count);
                tm.pos_y = ParseData(message, ref count);
                tm.width = ParseData(message, ref count);
                tm.height = ParseData(message, ref count);
                //Debug.Log("width" + tm.width + "hight" + tm.height);
                if (message[count++] != 'M') // M がはいっているはず
                    Debug.Log("before message char is not 'M' " + message[count]);

                int slashIndex = message.IndexOf('\x03', count); //区切り文字の検出

                if (slashIndex != -1)
                {
                    // countから '\x03' の手前までの長さを計算する
                    int msgCharLength = slashIndex - count;
                    tm.msg = message.Substring(count, msgCharLength);
                    count = slashIndex + 1; // '0x03' 分も追加
                }
                else
                {
                    Debug.LogError("データ内に '0x03' が見つかりません！");
                }
                go_global.tmsg.Add(tm);
            }
            Debug.Log(go_global.tmsg.Count + "senario rcved");
        }
        
        if (message[count] != 'E') // 最後には E がはいっているはず
            Debug.Log("last char is not 'E' " + message[count]);

        while (count < message.Length && (message[count] == 'E' || message[count] == '\r' || message[count] == '\n'))
        {
            count++;
        }

        go_global.g_recv_flag = true;
        MahjongPredictionPanel.OnBoardReceived(gtp_type == EGTPCOM.GC_CLBD);
        go_global.g_koma_data_lock_flag = false;
        //Debug.Log("recieved");

        int processedCharCount = count; // 処理した合計文字数
        string processedSubstring = message.Substring(0, processedCharCount); // 処理した部分の文字列
        int byteSize = Encoding.UTF8.GetByteCount(processedSubstring); // UTF-8でのバイト数を計算

        return byteSize;
    }

    int AssistMessage(string message)
    {
        ///for (int i = 0; i < Constants.B_ASSIST_NUM; i++)
        //{
        //    go_global.assist_param[i] = message[Constants.B_ASSISTPARAM0 + i] - '!';
        //}

        int count = 1;

        for (int i = 0; i < Constants.B_ASSIST_NUM; i++)
        {
            if (message[count] >= '0')
                go_global.assist_param[i] = message[count++] - '0';
            else
            {
                bool sign_flag = false;
                int data = 0;
                while (true)
                {
                    //Debug.Log(message[count]);
                    if (message[count] == '-')
                    {
                        sign_flag = true;
                        count++;
                    }
                    else if (message[count] >= '0')
                    {
                        data += (message[count++] - '0'); //最後は必ず '0'～'~'が入る
                        break;
                    }
                    else
                    {
                        data <<= 3;
                        data += message[count++] - '!';
                    }
                    //Debug.Log(data);
                }
                if (sign_flag)
                    data = -data;
                go_global.assist_param[i] = data;
            }
            Debug.Log(go_global.assist_param[i]);
        }
        //for (int j = 0; j < koma_data_ext_size; j++)
        //    Debug.Log(go_global.g_koma_data_extension[j]);
        if (message[count] != 'E') // 最後には E がはいっているはず
            Debug.Log("last char is not 'E' " + message[count]);


        go_global.g_recv_assist_flag = true;
        return Constants.B_ASSISTPARAM0 + count;
    }

    // 接続試行を開始するメインメソッド
    private NetworkStream GetNetworkStream()
    {
        //Debug.Log("requect to connet server");
        // 既存のストリームが有効ならそれを返す
        if (stream != null && stream.CanRead)
        {
            return stream;
        }

        //        string ipOrHost = ("133.89.56.55");
        string ipOrHost = ("127.0.0.1");
        int port = 10081;

        //TcpClientを作成し、サーバーと接続する
        TcpClient tcp = new TcpClient(ipOrHost, port);
        //Debug.Log("success conn server");
        //NetworkStreamを取得する
        return tcp.GetStream();
    }

#if EXE_ENGINE
    // アプリ終了時に呼ばれる
    private void OnApplicationQuit()
    {
        // 別アプリ終了処理
        if (go_global.proc != null)
        {

            if (!go_global.proc.HasExited)
            {
                // 別アプリが起動中の場合のみ終了させる
                go_global.proc.CloseMainWindow();
            }

            go_global.proc.Close();
            go_global.proc = null;
        }
    }
#endif

}

public class ConnectionManager : MonoBehaviour
{
    private NetworkStream stream;

    // 接続試行を開始するメインメソッド
    public async Task<NetworkStream> ConnectToAnyServer()
    {
        string[] ipAddresses = { "127.0.0.1" };
        int port = 10081;

        foreach (string ipOrHost in ipAddresses)
        {
            Debug.Log($"Attempting to connect to {ipOrHost}...");

            // 各IPアドレスで接続を試行し、結果を待つ
            NetworkStream connectedStream = await GetNetworkStreamWithTimeout(ipOrHost, port);

            // 接続に成功したらストリームを返す
            if (connectedStream != null)
            {
                Debug.Log($"Successfully connected to {ipOrHost}.");
                return connectedStream;
            }
        }

        // すべてのIPアドレスで接続に失敗した場合
        Debug.LogError("All connection attempts failed.");
        return null;
    }

    // 接続タイムアウト処理を含む非同期メソッド
    private async Task<NetworkStream> GetNetworkStreamWithTimeout(string ipOrHost, int port)
    {
        TcpClient tcp = new TcpClient();
        int timeoutMilliseconds = 500; // 5秒のタイムアウト

        try
        {
            // 接続タスクとタイムアウトタスクを同時に開始
            Task connectTask = tcp.ConnectAsync(ipOrHost, port);
            Task timeoutTask = Task.Delay(timeoutMilliseconds);

            // どちらかのタスクが先に完了するのを待つ
            Task completedTask = await Task.WhenAny(connectTask, timeoutTask);

            // 完了したタスクが接続タスクだった場合
            if (completedTask == connectTask)
            {
                // 接続処理が完了したことを確認（例外があればここでスローされる）
                await connectTask;
                return tcp.GetStream();
            }
            else // タイムアウトした場合
            {
                tcp.Dispose();
                Debug.LogWarning($"Connection attempt to {ipOrHost} timed out.");
                return null;
            }
        }
        catch (Exception ex)
        {
            // 接続失敗の例外を処理
            Debug.LogError($"Connection failed for {ipOrHost}: {ex.Message}");
            tcp.Dispose();
            return null;
        }
    }
}