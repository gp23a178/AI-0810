using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.EventSystems;

// Only the observer's hand and public board fields are read for prediction.
public sealed class MahjongPredictionPanel : MonoBehaviour
{
    private const int RiichiFlags = 14;
    private static readonly PublicDiscards Discards = new PublicDiscards();
    private static int roundVersion;
    private static int boardRevision;
    private static MahjongPredictionPanel activePanel;
    // Screen-relative badge centers, in board seat order (bottom, right, top, left).
    private static readonly Vector2[] DangerBadgeCenters = {
        new Vector2(0.46f, 0.94f), new Vector2(0.946f, 0.625f),
        new Vector2(0.717f, 0.10f), new Vector2(0.072f, 0.265f)
    };
    private bool showAllRisks;
    private readonly string[] riskTargets = new string[35];
    private static readonly string[] ProgressLabels = {
        "予測不能", "四向聴以上", "三向聴", "二向聴", "イーシャンテン", "テンパイの可能性"
    };

    public static void OnBoardReceived(bool reset)
    {
        if (go_global.g_game_type != Constants.GT_MAHJONG)
            return;
        boardRevision++;
        var extension = go_global.g_koma_data_extension;
        var data = go_global.g_koma_data;
        if (go_global.g_player_num == 4
            && data != null && data.Count > Constants.FURO_1P + 3
            && extension != null && extension.Count > RiichiFlags)
        {
            if (reset)
                roundVersion++;
            Discards.Record(data, extension[RiichiFlags], reset);
        }
    }
    private static readonly string[] Honors = { "東", "南", "西", "北", "白", "發", "中" };
    private readonly object workerGate = new object();
    private Process worker;
    private bool disposed;
    private int revision = -1;
    private int visibleRound = -1;
    private Snapshot desired;
    private Snapshot requested;
    private Snapshot displayed;
    private Prediction prediction;
    private Task<string> pending;
    private string error;
    private float retryAt;
    private enum GameMode { Choosing, Standard, Prediction }
    private GameMode mode = GameMode.Choosing;
    private EventSystem suspendedEventSystem;
    private bool assistEnabled;
    private bool showPanel;
    private int selectedOpponent;
    private bool roundEnded;
    private Vector2 scroll;
    // Stage numbers match the folders in the supplied media set. Highest BGM priority first.
    private static readonly int[] MusicPriority = { 6, 5, 4, 3, 2, 1 };
    private Texture2D[] badges;
    private AudioClip[] dangerTracks;
    private AudioSource dangerMusic;
    private Font panelFont;
    private Texture[] tileTextures;
    private GUIStyle labelStyle, buttonStyle, assistButtonStyle, titleStyle, tileStyle, badgeValueStyle, modeButtonStyle;
    private GUIStyle riskStyle, arrowStyle;
    private struct HandRiskMarker
    {
        public Rect label;
        public Vector2 anchor;
        public string target;
    }

    private void Awake()
    {
        activePanel = this;
        tileTextures = GetComponent<Mahjong>()?.NormalmapTexture;
    }

    private sealed class Snapshot
    {
        public string json;
        public int observer;
        public int round;
        public int boardRevision;
        public int[] ownHand;
        public int[] concealedSizes;
    }

    [Serializable]
    private sealed class Prediction
    {
        public int observer;
        public int round_id;
        public int[] remaining;
        public Opponent[] opponents;
        public float display_threshold;
        public int search_samples;
        public string error;
    }

    [Serializable]
    private sealed class Opponent
    {
        public int seat;
        public int concealed_size;
        public float[] expected_counts;
        public int[] display_counts;
        public float[] tile_support;
        public int tenpai_index;
        public bool riichi;
        public bool risk_available;
        public int danger_index;
        public int progress_stage;
        public string progress_label;
        public string progress_short;
        public string progress_detail;
        public int minimum_draws;
        public float turn_estimate;
        public bool turns_beyond_round;
        public string[] routes;
        public int risk_trials;
        public RonRisk[] ron_risks;
    }

    [Serializable]
    private sealed class RonRisk
    {
        public int tile;
        public float probability;
        public int hypothesis_hits;
        public string[] yaku;
    }

    private sealed class PublicDiscards
    {
        private readonly List<int>[] history = FourLists();
        private readonly List<int>[] rivers = FourLists();
        private readonly HashSet<int>[] matchedSinceDraw = FourSets();
        private readonly HashSet<int>[] matchedAfterRiichi = FourSets();
        private readonly int[] sizes = new int[4];
        private readonly int[] publicMeldSizes = new int[4];
        private int riichi;
        private int pendingSeat = -1;
        private int pendingTile;
        private bool started;

        private static List<int>[] FourLists() =>
            new[] { new List<int>(), new List<int>(), new List<int>(), new List<int>() };

        private static HashSet<int>[] FourSets() =>
            new[] { new HashSet<int>(), new HashSet<int>(), new HashSet<int>(), new HashSet<int>() };

        public void Record(List<List<int>> zones, int riichiFlags, bool reset)
        {
            if (reset || !started)
            {
                for (int i = 0; i < 4; i++)
                {
                    history[i].Clear();
                    rivers[i].Clear();
                    matchedSinceDraw[i].Clear();
                    matchedAfterRiichi[i].Clear();
                    sizes[i] = zones[i].Count;
                    publicMeldSizes[i] = zones[Constants.FURO_1P + i].Count;
                }
                started = true;
                pendingSeat = -1;
                riichi = riichiFlags;
            }

            var changed = new bool[4];
            int nextSeat = -1;
            int nextTile = 0;
            bool advanced = false;
            for (int i = 0; i < 4; i++)
            {
                List<int> after = zones[Constants.KAWA_1P + i];
                List<int> before = rivers[i];
                int prefix = 0;
                while (prefix < before.Count && prefix < after.Count && before[prefix] == after[prefix])
                    prefix++;
                bool appended = prefix < after.Count;
                if (appended)
                {
                    for (int j = prefix; j < after.Count; j++)
                        history[i].Add(after[j]);
                    nextSeat = i;
                    nextTile = after[after.Count - 1];
                }
                changed[i] = appended || sizes[i] != zones[i].Count
                    || publicMeldSizes[i] != zones[Constants.FURO_1P + i].Count;
                advanced |= changed[i] || before.Count != after.Count;
                before.Clear();
                before.AddRange(after);
                sizes[i] = zones[i].Count;
                publicMeldSizes[i] = zones[Constants.FURO_1P + i].Count;
            }
            if (advanced && pendingSeat >= 0)
            {
                for (int i = 0; i < 4; i++)
                {
                    if (i == pendingSeat)
                        continue;
                    if (((riichi & riichiFlags) & (1 << i)) != 0)
                        matchedAfterRiichi[i].Add(pendingTile);
                    if (!changed[i])
                        matchedSinceDraw[i].Add(pendingTile);
                }
                pendingSeat = -1;
            }
            for (int i = 0; i < 4; i++)
                if (changed[i])
                    matchedSinceDraw[i].Clear();
            if (nextSeat >= 0)
            {
                pendingSeat = nextSeat;
                pendingTile = nextTile;
            }
            riichi = riichiFlags;
        }

        public void AppendHistory(StringBuilder json)
        {
            json.Append('[');
            for (int i = 0; i < 4; i++)
            {
                if (i > 0)
                    json.Append(',');
                AppendArray(json, history[i]);
            }
            json.Append(']');
        }

        public void AppendPassed(StringBuilder json)
        {
            json.Append('[');
            for (int i = 0; i < 4; i++)
            {
                if (i > 0)
                    json.Append(',');
                var tiles = new SortedSet<int>(matchedSinceDraw[i]);
                tiles.UnionWith(matchedAfterRiichi[i]);
                AppendArray(json, tiles);
            }
            json.Append(']');
        }
    }


    private void Update()
    {
        // IMGUI handles the choice buttons; keep the uGUI controls behind them inactive.
        if (ChoosingMode && suspendedEventSystem == null && EventSystem.current != null)
        {
            suspendedEventSystem = EventSystem.current;
            suspendedEventSystem.enabled = false;
        }
        if (go_global.g_koma_data_lock_flag)
            return;

        if (visibleRound != roundVersion)
        {
            visibleRound = roundVersion;
            revision = -1;
            desired = displayed = null;
            prediction = null;
            error = null;
            retryAt = 0f;
        }
        roundEnded = go_global.finish_flag;
        bool localDecision = !roundEnded && go_global.g_status == Status.select_mov
            && go_global.g_next_player == go_global.g_player
            && !go_global.g_gen_playmessage_flag && !go_global.g_select_flag;

        // A board packet can arrive before the game enters select_mov. Capture it when input opens.
        if (localDecision && revision != boardRevision && boardRevision > 0)
        {
            int nextRevision = boardRevision;
            Snapshot snapshot = Capture();
            if (nextRevision != boardRevision || go_global.g_koma_data_lock_flag)
                return;
            if (!SameObservation(desired, snapshot))
            {
                desired = snapshot;
                error = null;
                retryAt = 0f;
            }
            revision = nextRevision;
        }

        bool canUpdate = assistEnabled && localDecision && desired != null && revision == boardRevision;
        if (pending != null && pending.IsCompleted)
        {
            bool currentRequest = canUpdate && requested == desired;
            try
            {
                string result = pending.GetAwaiter().GetResult();
                if (currentRequest)
                {
                    Prediction response = JsonUtility.FromJson<Prediction>(result);
                    if (response == null || !string.IsNullOrEmpty(response.error))
                        throw new InvalidDataException(response?.error ?? "応答が空です");
                    if (response.observer != requested.observer || !ValidResponse(response, requested))
                        throw new InvalidDataException("予測の座席または枚数が一致しません");
                    prediction = response;
                    displayed = requested;
                    CollectRiskTargets(response, riskTargets);
                    error = null;
                }
            }
            catch (Exception exception)
            {
                if (currentRequest)
                {
                    error = exception.Message;
                    retryAt = Time.realtimeSinceStartup + 4f;
                }
            }
            finally
            {
                pending = null;
                requested = null;
            }
        }

        if (canUpdate && pending == null && desired != displayed && Time.realtimeSinceStartup >= retryAt)
        {
            requested = desired;
            string json = requested.json;
            pending = Task.Run(() => Exchange(json));
        }
    }

    private static bool SameObservation(Snapshot first, Snapshot second)
    {
        return first != null && second != null && first.round == second.round
            && first.boardRevision == second.boardRevision && first.json == second.json;
    }

    private static bool ValidResponse(Prediction response, Snapshot snapshot)
    {
        if (response.observer != snapshot.observer || response.round_id != snapshot.round
            || response.remaining?.Length != 34 || response.opponents?.Length != 3)
            return false;
        for (int offset = 1; offset <= 3; offset++)
        {
            Opponent entry = response.opponents[offset - 1];
            int seat = (snapshot.observer + offset) % 4;
            if (entry == null || entry.seat != seat || entry.expected_counts?.Length != 34
                || entry.display_counts?.Length != 34 || entry.tile_support?.Length != 34
                || entry.danger_index < -40 || entry.danger_index > 100)
                return false;
            int concealedSize = snapshot.concealedSizes[seat];
            int displayedSize = 0;
            for (int tile = 0; tile < 34; tile++)
            {
                if (entry.display_counts[tile] < 0 || entry.display_counts[tile] > 4
                    || float.IsNaN(entry.tile_support[tile]) || entry.tile_support[tile] < 0 || entry.tile_support[tile] > 1)
                    return false;
                displayedSize += entry.display_counts[tile];
            }
            if (entry.concealed_size != concealedSize || displayedSize != concealedSize)
                return false;
            if (entry.risk_available)
            {
                if (entry.ron_risks == null || entry.risk_trials < 0 || entry.risk_trials > response.search_samples)
                    return false;
                foreach (RonRisk risk in entry.ron_risks)
                    if (risk == null || risk.tile < 1 || risk.tile > 34
                        || risk.hypothesis_hits < 0 || risk.hypothesis_hits > entry.risk_trials
                        || float.IsNaN(risk.probability) || risk.probability < 0 || risk.probability > 1)
                        return false;
            }
        }
        return true;
    }

    private static Snapshot Capture()
    {
        int observer = go_global.g_player;
        List<List<int>> data = go_global.g_koma_data;
        List<List<int>> status = go_global.g_koma_data_status;
        List<int> extension = go_global.g_koma_data_extension;
        int lastFuro = Constants.FURO_1P + 3;
        if (go_global.g_game_type != Constants.GT_MAHJONG || go_global.g_player_num != 4
            || observer < 0 || observer >= 4 || data == null || data.Count <= lastFuro
            || status == null || status.Count <= lastFuro || extension == null
            || extension.Count <= RiichiFlags || data[Constants.DORA].Count == 0)
            return null;

        int[] sizes = new int[4];
        int[] melds = new int[4];
        int[] riichi = new int[4];
        for (int seat = 0; seat < 4; seat++)
        {
            sizes[seat] = data[seat].Count;
            riichi[seat] = (extension[RiichiFlags] >> seat) & 1;
            foreach (int flags in status[Constants.FURO_1P + seat])
                if ((flags & 15) != 0)
                    melds[seat]++;

        }
        var json = new StringBuilder(650);
        json.Append("{\"observation\":{\"schema\":\"pifw-mahjong-observation-v2\",\"observer\":").Append(observer);
        json.Append(",\"own_hand\":");
        AppendArray(json, data[observer]);
        json.Append(",\"rivers\":");
        AppendZones(json, data, Constants.KAWA_1P);
        json.Append(",\"meld_tiles\":");
        AppendZones(json, data, Constants.FURO_1P);
        json.Append(",\"meld_counts\":");
        AppendArray(json, melds);
        json.Append(",\"concealed_sizes\":");
        AppendArray(json, sizes);
        json.Append(",\"riichi\":");
        AppendArray(json, riichi);
        json.Append(",\"dora_indicators\":");
        AppendArray(json, data[Constants.DORA]);
        json.Append("},\"public_context\":{\"meld_flags\":");
        AppendZones(json, status, Constants.FURO_1P);
        json.Append(",\"discard_history\":");
        Discards.AppendHistory(json);
        json.Append(",\"passed\":");
        Discards.AppendPassed(json);
        json.Append(",\"riichi_bits\":").Append(extension[RiichiFlags]);
        // The current GUI starts East rounds with seat 1P as the dealer.
        json.Append(",\"dealer\":0,\"round_wind\":0,\"wall_left\":").Append(data[Constants.YAMA].Count);
        json.Append("},\"round_id\":").Append(roundVersion).Append('}');
        return new Snapshot { json = json.ToString(), observer = observer, round = roundVersion,
                              concealedSizes = sizes, ownHand = data[observer].ToArray(), boardRevision = boardRevision };
    }

    // A positive hypothetical hit is an exploratory candidate, not a measured accuracy.
    // Cache this once per accepted response; drawing never runs prediction or ron checks.
    private static void CollectRiskTargets(Prediction response, string[] targets)
    {
        Array.Clear(targets, 0, targets.Length);
        var seatsByTile = new int[35];
        if (response?.opponents == null || response.observer < 0 || response.observer > 3)
            return;
        foreach (Opponent entry in response.opponents)
        {
            if (entry == null || entry.seat < 0 || entry.seat > 3 || entry.seat == response.observer
                || !entry.risk_available || entry.risk_trials <= 0
                || entry.risk_trials > response.search_samples || entry.ron_risks == null)
                continue;
            foreach (RonRisk risk in entry.ron_risks)
                if (risk != null && risk.tile >= 1 && risk.tile <= 34
                    && risk.hypothesis_hits > 0 && risk.hypothesis_hits <= entry.risk_trials
                    && !float.IsNaN(risk.probability) && risk.probability >= 0 && risk.probability <= 1)
                    seatsByTile[risk.tile] |= 1 << entry.seat;
        }
        for (int tile = 1; tile <= 34; tile++)
        {
            var seats = new List<string>(3);
            for (int seat = 0; seat < 4; seat++)
                if ((seatsByTile[tile] & (1 << seat)) != 0)
                    seats.Add($"{seat + 1}P");
            if (seats.Count > 0)
                targets[tile] = string.Join("・", seats);
        }
    }

    private bool CanShowHandRisks()
    {
        if (mode != GameMode.Prediction || !assistEnabled || !CanShowOverlay()
            || !isActiveAndEnabled || go_global.g_koma_data_lock_flag || go_global.finish_flag
            || go_global.g_status != Status.select_mov || go_global.g_next_player != go_global.g_player
            || go_global.g_gen_playmessage_flag || go_global.g_select_flag || !go_global.pointer_m0_enable_flag
            || revision != boardRevision || !HasCurrentPrediction
            || displayed.boardRevision != boardRevision || displayed.round != roundVersion
            || prediction.round_id != roundVersion || displayed.observer != go_global.g_player
            || prediction.observer != go_global.g_player)
            return false;
        int seat = go_global.g_player;
        var zones = go_global.g_koma_data;
        if (seat < 0 || seat > 3 || zones == null || zones.Count <= seat
            || zones[seat] == null || displayed.ownHand == null
            || zones[seat].Count != displayed.ownHand.Length || zones[seat].Count % 3 != 2)
            return false;
        for (int index = 0; index < displayed.ownHand.Length; index++)
            if (zones[seat][index] != displayed.ownHand[index])
                return false;
        return true;
    }

    private static bool CanDiscardHandTile(int index)
    {
        int seat = go_global.g_player;
        var hand = go_global.g_koma_data[seat];
        var extension = go_global.g_koma_data_extension;
        return index >= 0 && index < hand.Count && hand[index] >= 1 && hand[index] <= 34
            && extension != null && extension.Count > RiichiFlags
            && ((extension[RiichiFlags] & (1 << seat)) == 0 || index == hand.Count - 1);
    }

    private static void AppendArray(StringBuilder json, IEnumerable<int> values)
    {
        json.Append('[').Append(string.Join(",", values)).Append(']');
    }

    private static void AppendZones(StringBuilder json, List<List<int>> data, int first)
    {
        json.Append('[');
        for (int seat = 0; seat < 4; seat++)
        {
            if (seat > 0)
                json.Append(',');
            AppendArray(json, data[first + seat]);
        }
        json.Append(']');
    }

    private string Exchange(string observation)
    {
        Process process;
        lock (workerGate)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(MahjongPredictionPanel));
            if (worker == null || worker.HasExited)
            {
                worker?.Dispose();
                worker = null;
                var start = new ProcessStartInfo
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                const string script = "exec ~/WSL/venv/bin/python -B ~/WSL/AI-0810/pifw_live.py";
#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
                start.FileName = "wsl.exe";
                start.Arguments = "-d Ubuntu --exec bash -lc \"" + script + "\"";
#else
                start.FileName = "/bin/bash";
                start.Arguments = "-lc \"" + script + "\"";
#endif
                start.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                worker = Process.Start(start) ?? throw new IOException("予測プロセスを開始できません");
                // Drain the runtime's diagnostic stream without printing startup notices every round.
                worker.ErrorDataReceived += (_, message) =>
                {
                    if (message.Data != null)
                        lock (workerLogGate)
                            workerLog = message.Data;
                };
                worker.BeginErrorReadLine();
            }
            process = worker;
        }

        process.StandardInput.WriteLine(observation);
        process.StandardInput.Flush();
        Task<string> response = process.StandardOutput.ReadLineAsync();
        if (Task.WhenAny(response, Task.Delay(TimeSpan.FromSeconds(30))).GetAwaiter().GetResult() != response)
        {
            lock (workerGate)
                if (!disposed && !process.HasExited)
                    process.Kill();
            throw new TimeoutException("予測の応答が30秒以内に届きませんでした");
        }
        string line = response.GetAwaiter().GetResult();
        if (line == null)
        {
            lock (workerLogGate)
                throw new IOException("予測プロセスが終了しました。 " + workerLog);
        }
        return line;
    }

    private readonly object workerLogGate = new object();
    private string workerLog;

    private void OnDestroy()
    {
        if (activePanel == this)
            activePanel = null;
        lock (workerGate)
        {
            disposed = true;
            if (worker != null)
            {
                try
                {
                    if (!worker.HasExited)
                        worker.Kill();
                }
                catch (InvalidOperationException) { }
                finally
                {
                    worker.Dispose();
                    worker = null;
                }
            }
        }
        if (dangerMusic != null)
            Destroy(dangerMusic);
        if (panelFont != null)
            Destroy(panelFont);
    }

    private static string TileName(int tile)
    {
        if (tile >= 27)
            return Honors[tile - 27];
        return (tile % 9 + 1).ToString(CultureInfo.InvariantCulture) + "萬筒索"[tile / 9];
    }

    private static string RiskTiles(Opponent entry, bool showAll)
    {
        int length = showAll ? entry.ron_risks.Length : Math.Min(3, entry.ron_risks.Length);
        var tiles = new string[length];
        for (int i = 0; i < length; i++)
        {
            RonRisk r = entry.ron_risks[i];
            tiles[i] = $"{TileName(r.tile - 1)}（候補内 {r.hypothesis_hits}/{entry.risk_trials}組）";
        }
        return "ロンされる牌の候補〈試験表示〉  " + string.Join("  ", tiles);
    }

    // Stage 1 is the sole unknown picture. Progress is hand shape, not turns.
    private static int ProgressStage(Opponent entry)
    {
        return entry != null && entry.progress_stage >= 1 && entry.progress_stage <= ProgressLabels.Length
            ? entry.progress_stage : 1;
    }

    private bool HasCurrentPrediction => prediction != null && desired != null
        && displayed != null && displayed.round == desired.round && displayed.json == desired.json
        && string.IsNullOrEmpty(error);

    private void LoadDangerMedia()
    {
        if (dangerMusic != null)
            return;
        badges = new Texture2D[ProgressLabels.Length];
        dangerTracks = new AudioClip[ProgressLabels.Length];
        for (int stage = 1; stage <= badges.Length; stage++)
        {
            badges[stage - 1] = Resources.Load<Texture2D>($"MahjongDanger/Stage{stage}");
            dangerTracks[stage - 1] = Resources.Load<AudioClip>($"MahjongDanger/Music{stage}");
            if (dangerTracks[stage - 1] != null)
                dangerTracks[stage - 1].LoadAudioData();
        }
        dangerMusic = gameObject.AddComponent<AudioSource>();
        dangerMusic.playOnAwake = false;
        dangerMusic.loop = true;
        dangerMusic.spatialBlend = 0f;
    }

    private static int PreferredMusicStage(Prediction visible)
    {
        foreach (int stage in MusicPriority)
            foreach (Opponent opponent in visible.opponents)
                if (ProgressStage(opponent) == stage)
                    return stage;
        return 0;
    }

    private void LateUpdate()
    {
        SyncDangerMusic();
    }

    private void SyncDangerMusic()
    {
        if (mode != GameMode.Prediction || !assistEnabled || !CanShowOverlay() || roundEnded || !HasCurrentPrediction)
        {
            StopDangerMusic();
            return;
        }
        LoadDangerMedia();
        int stage = PreferredMusicStage(prediction);
        if (stage < 1 || stage > dangerTracks.Length)
        {
            StopDangerMusic();
            return;
        }
        AudioClip next = dangerTracks[stage - 1];
        if (dangerMusic.clip == next)
            return;
        dangerMusic.clip = next;
        dangerMusic.Play();
    }

    private void StopDangerMusic()
    {
        if (dangerMusic != null && dangerMusic.clip != null)
        {
            dangerMusic.Stop();
            dangerMusic.clip = null;
        }
    }

    private static Rect AssistRect()
    {
        return new Rect(16f, 8f, 196f, 40f);
    }

    private static Rect PredictionRect()
    {
        Rect rect = AssistRect();
        rect.x = rect.xMax + 8f;
        return rect;
    }

    // Overlay dimensions are in reference units; pointer input uses screen pixels.
    private static float OverlayScale => Mathf.Min(Screen.width / 1344f, Screen.height / 768f);

    private static Rect PanelRect(float scale)
    {
        const float width = 608f, height = 396f;
        return new Rect(Screen.width * 0.51f / scale - width * 0.5f,
                        Screen.height * 0.445f / scale - height * 0.5f, width, height);
    }

    private bool ChoosingMode => mode == GameMode.Choosing && go_global.g_game_type == Constants.GT_MAHJONG;

    private void OnDisable()
    {
        StopDangerMusic();
        RestoreBoardControls();
    }

    private void RestoreBoardControls()
    {
        if (suspendedEventSystem != null)
            suspendedEventSystem.enabled = true;
        suspendedEventSystem = null;
    }

    public static bool BlocksBoardPointer(Vector2 screenPosition)
    {
        if (activePanel == null || !activePanel.isActiveAndEnabled)
            return false;
        if (activePanel.ChoosingMode)
            return true;
        if (!activePanel.CanShowOverlay())
            return false;
        var guiPosition = new Vector2(screenPosition.x, Screen.height - screenPosition.y);
        return AssistRect().Contains(guiPosition)
            || (activePanel.assistEnabled && PredictionRect().Contains(guiPosition))
            || (activePanel.showPanel && PanelRect(OverlayScale).Contains(guiPosition / OverlayScale));
    }

    private bool CanShowOverlay()
    {
        return go_global.g_game_type == Constants.GT_MAHJONG && go_global.g_player_num == 4;
    }

    private static void Fill(Rect rect, Color color)
    {
        Color previous = GUI.color;
        GUI.color = color;
        GUI.DrawTexture(rect, Texture2D.whiteTexture);
        GUI.color = previous;
    }

    private void EnsureStyles()
    {
        if (labelStyle != null)
            return;
        panelFont = Font.CreateDynamicFontFromOSFont(new[] { "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "Arial" }, 14);
        labelStyle = new GUIStyle(GUI.skin.label) { wordWrap = true, fontSize = 15 };
        buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = 15 };
        titleStyle = new GUIStyle(labelStyle) {
            fontSize = 20, alignment = TextAnchor.MiddleCenter, fontStyle = FontStyle.Bold
        };
        tileStyle = new GUIStyle(labelStyle) {
            alignment = TextAnchor.MiddleCenter, fontSize = 14, wordWrap = false
        };
        if (panelFont != null)
            labelStyle.font = buttonStyle.font = titleStyle.font = tileStyle.font = panelFont;
        badgeValueStyle = new GUIStyle(tileStyle) { fontSize = 16, fontStyle = FontStyle.Bold, wordWrap = true };
        assistButtonStyle = new GUIStyle(buttonStyle) { fontSize = 20 };
        modeButtonStyle = new GUIStyle(buttonStyle) { fontSize = 26 };
        riskStyle = new GUIStyle(tileStyle) { fontSize = 13, fontStyle = FontStyle.Bold };
        riskStyle.normal.textColor = new Color(1f, 0.90f, 0.48f);
        arrowStyle = new GUIStyle(riskStyle) { fontSize = 22 };
    }

    private void DrawBoardBadges(float scale)
    {
        if (prediction == null || roundEnded)
            return;
        Vector2 viewport = new Vector2(Screen.width, Screen.height) / scale;
        for (int offset = 1; offset <= 3; offset++)
        {
            int seat = prediction.opponents[offset - 1].seat;
            Vector2 center = DangerBadgeCenters[seat];
            const float width = 152f, height = 101f, icon = 60f;
            float x = Mathf.Clamp(center.x * viewport.x - width * 0.5f, 4f, viewport.x - width - 4f);
            const float seatLabelHeight = 28f;
            float y = Mathf.Clamp(center.y * viewport.y - height * 0.5f, seatLabelHeight + 4f, viewport.y - height - 4f);
            Opponent entry = prediction.opponents[offset - 1];
            int stage = HasCurrentPrediction ? ProgressStage(entry) : 1;
            Fill(new Rect(x, y - seatLabelHeight, width, height + seatLabelHeight), new Color(0.04f, 0.12f, 0.10f, 0.94f));
            GUI.Label(new Rect(x, y - seatLabelHeight, width, seatLabelHeight), $"{seat + 1}P", badgeValueStyle);
            GUI.DrawTexture(new Rect(x + (width - icon) * 0.5f, y + 3f, icon, icon), badges[stage - 1], ScaleMode.ScaleToFit);
            string value = !HasCurrentPrediction ? "更新中" : ProgressLabels[stage - 1];
            GUI.Label(new Rect(x, y + 63f, width, height - 63f), value, badgeValueStyle);
        }
    }

    // Reproduce only the observer's placement. g_koma_goa is indexed by tile
    // type/occurrence, so it must never be treated as seat/hand-index here.
    private static bool TryHandTileAnchor(Camera camera, int index, float scale, out Vector2 anchor, out Rect tileRect)
    {
        anchor = Vector2.zero;
        tileRect = new Rect();
        int seat = go_global.g_player;
        if (camera == null || scale <= 0f || !go_global.g_instance_done_flag
            || go_global.g_koma_init_pos == null || go_global.g_koma_inc_pos == null
            || go_global.g_scale == null || go_global.g_koma_indv_pos == null
            || go_global.g_koma_indv_scale == null || go_global.g_koma_init_euler == null
            || go_global.g_koma_inc_euler == null || go_global.g_koma_indv_euler == null
            || seat >= go_global.g_koma_init_pos.Length || seat >= go_global.g_koma_inc_pos.Length
            || seat >= go_global.g_scale.Length || seat >= go_global.g_koma_init_euler.Length
            || seat >= go_global.g_koma_inc_euler.Length
            || seat >= go_global.g_koma_indv_pos.GetLength(0) || index >= go_global.g_koma_indv_pos.GetLength(1)
            || seat >= go_global.g_koma_indv_scale.GetLength(0) || index >= go_global.g_koma_indv_scale.GetLength(1)
            || seat >= go_global.g_koma_indv_euler.GetLength(0) || index >= go_global.g_koma_indv_euler.GetLength(1))
            return false;
        Vector3 position = go_global.g_koma_init_pos[seat] + go_global.g_koma_inc_pos[seat] * index
            + go_global.g_koma_indv_pos[seat, index];
        Vector3 euler = go_global.g_koma_init_euler[seat] + go_global.g_koma_inc_euler[seat] * index
            + go_global.g_koma_indv_euler[seat, index];
        Vector3 tileScale = Vector3.Scale(go_global.g_scale[seat], go_global.g_koma_indv_scale[seat, index]);
        if (go_global.g_sel_player == seat && go_global.g_sel_pidx == index
            && go_global.g_koma_sel_kt == go_global.g_koma_data[seat][index] - 1)
        {
            position += go_global.g_koma_sel_pos_diff;
            euler += go_global.g_koma_sel_euler_diff;
            tileScale = Vector3.Scale(tileScale, go_global.g_koma_sel_scale_ratio);
        }
        Vector3 center = camera.WorldToScreenPoint(position);
        if (center.z <= 0f || center.x < 0f || center.x > Screen.width || center.y < 0f || center.y > Screen.height)
            return false;
        int tileType = go_global.g_koma_data[seat][index] - 1;
        if (go_global.g_ins_a == null || tileType < 0 || tileType >= go_global.g_ins_a.Length
            || go_global.g_ins_a[tileType] == null)
            return false;
        BoxCollider box = go_global.g_ins_a[tileType].GetComponent<BoxCollider>();
        if (box == null)
            return false;
        // Project the tile prefab's local bounds, including sideways hands,
        // draw gaps and selection offsets, without looking up concealed tiles.
        Quaternion rotation = Quaternion.Euler(euler);
        float top = center.y;
        float bottom = center.y, left = center.x, right = center.x;
        for (int corner = 0; corner < 8; corner++)
        {
            Vector3 unit = new Vector3((corner & 1) == 0 ? -0.5f : 0.5f,
                (corner & 2) == 0 ? -0.5f : 0.5f, (corner & 4) == 0 ? -0.5f : 0.5f);
            Vector3 local = box.center + Vector3.Scale(unit, box.size);
            Vector3 point = camera.WorldToScreenPoint(position + rotation * Vector3.Scale(local, tileScale));
            if (point.z <= 0f)
                return false;
            top = Mathf.Max(top, point.y);
            bottom = Mathf.Min(bottom, point.y);
            left = Mathf.Min(left, point.x);
            right = Mathf.Max(right, point.x);
        }
        anchor = new Vector2(center.x / scale, (Screen.height - top) / scale);
        tileRect = new Rect(left / scale, (Screen.height - top) / scale,
            (right - left) / scale, (top - bottom) / scale);
        return anchor.y >= 30f;
    }

    private static void DrawRiskLine(Vector2 from, Vector2 to)
    {
        Matrix4x4 previous = GUI.matrix;
        try
        {
            float angle = Mathf.Atan2(to.y - from.y, to.x - from.x) * Mathf.Rad2Deg;
            GUI.matrix = previous * Matrix4x4.TRS(new Vector3(from.x, from.y, 0f),
                Quaternion.Euler(0f, 0f, angle), Vector3.one);
            Fill(new Rect(0f, 0f, Vector2.Distance(from, to), 1f), new Color(1f, 0.85f, 0.30f));
        }
        finally { GUI.matrix = previous; }
    }

    private static Rect PlaceRiskLabel(Vector2 anchor, float width, Vector2 viewport, List<Rect> occupied)
    {
        const float height = 21f, gap = 3f, top = 52f;
        var ideal = new Rect(Mathf.Clamp(anchor.x - width / 2f, 4f, viewport.x - width - 4f),
            Mathf.Max(top, anchor.y - 48f), width, height);
        var result = ideal;
        int stagger = 0;
        while (result.y >= top && stagger < 3 && occupied.Exists(previous => result.Overlaps(previous)))
        {
            result.y -= height + gap;
            stagger++;
        }
        if (result.y >= top && !occupied.Exists(previous => result.Overlaps(previous)))
            return result;
        // At the upper edge there may be no room to stagger upward. Search
        // visible rows for the closest free cell instead of clamping labels
        // on top of one another. Leaders preserve the tile correspondence.
        float best = float.PositiveInfinity;
        for (int side = 0; side < 2 && float.IsPositiveInfinity(best); side++)
        {
            float firstRow = side == 0 ? top : Mathf.Max(top, anchor.y + 90f);
            float lastRow = side == 0 ? anchor.y - 48f : viewport.y - height - 4f;
            for (float y = firstRow; y <= lastRow; y += height + gap)
                for (float x = 4f; x <= viewport.x - width - 4f; x += width + gap)
                {
                    var candidate = new Rect(x, y, width, height);
                    float distance = (candidate.center - ideal.center).sqrMagnitude;
                    if (distance < best && !occupied.Exists(previous => candidate.Overlaps(previous)))
                    {
                        result = candidate;
                        best = distance;
                    }
                }
        }
        return result;
    }

    private void DrawHandRisks(float scale)
    {
        if (!CanShowHandRisks())
            return;
        Camera camera = Camera.main;
        Vector2 viewport = new Vector2(Screen.width, Screen.height) / scale;
        var occupied = new List<Rect>();
        var markers = new List<HandRiskMarker>();
        int focusedTile = 0;
        bool focusedSelection = false;
        var hand = go_global.g_koma_data[go_global.g_player];
        var anchors = new Vector2[hand.Count];
        var tileRects = new Rect[hand.Count];
        var visible = new bool[hand.Count];
        for (int index = 0; index < hand.Count; index++)
            if (TryHandTileAnchor(camera, index, scale, out anchors[index], out Rect tileRect))
            {
                visible[index] = true;
                tileRects[index] = tileRect;
                occupied.Add(tileRect); // Labels must also avoid adjacent non-candidate tiles.
            }
        for (int index = 0; index < hand.Count; index++)
        {
            int tile = hand[index];
            if (!CanDiscardHandTile(index) || string.IsNullOrEmpty(riskTargets[tile])
                || !visible[index])
                continue;
            Vector2 anchor = anchors[index];
            string target = riskTargets[tile];
            float width = Mathf.Max(42f, riskStyle.CalcSize(new GUIContent(target)).x + 12f);
            Rect label = PlaceRiskLabel(anchor, width, viewport, occupied);
            occupied.Add(label);
            markers.Add(new HandRiskMarker { label = label, anchor = anchor, target = target });
            Vector2 pointer = Event.current.mousePosition;
            bool hovering = label.Contains(pointer) || tileRects[index].Contains(pointer);
            if (go_global.g_sel_player == go_global.g_player && go_global.g_sel_pidx == index)
            {
                focusedTile = tile;
                focusedSelection = true;
            }
            else if (hovering && !focusedSelection)
                focusedTile = tile;
        }
        foreach (HandRiskMarker marker in markers)
            DrawRiskLine(new Vector2(marker.label.center.x, marker.label.yMax),
                new Vector2(marker.anchor.x, marker.anchor.y - 22f));
        foreach (HandRiskMarker marker in markers)
        {
            Fill(marker.label, new Color(0.18f, 0.09f, 0.02f, 0.96f));
            GUI.Label(marker.label, marker.target, riskStyle);
            GUI.Label(new Rect(marker.anchor.x - 13f, marker.anchor.y - 28f, 26f, 28f), "↓", arrowStyle);
        }
        if (focusedTile != 0)
        {
            string text = riskTargets[focusedTile] + "が上がる可能性";
            float width = Mathf.Max(260f, badgeValueStyle.CalcSize(new GUIContent(text)).x + 24f);
            var caption = new Rect((viewport.x - width) / 2f, 8f, width, 34f);
            Fill(caption, new Color(0.18f, 0.09f, 0.02f, 0.96f));
            GUI.Label(caption, text, badgeValueStyle);
        }
    }

    private void DrawTiles(Opponent entry, float availableWidth)
    {
        const float cellWidth = 49f;
        const float cellHeight = 71f;
        int columns = Mathf.Max(1, Mathf.FloorToInt(availableWidth / (cellWidth + 4f)));
        int column = 0;
        bool any = false;
        for (int tile = 0; tile < 34; tile++)
        {
            int count = entry.display_counts[tile];
            if (count <= 0)
                continue;
            any = true;
            if (column == 0)
                GUILayout.BeginHorizontal();
            Rect cell = GUILayoutUtility.GetRect(cellWidth, cellHeight, GUILayout.Width(cellWidth));
            Texture texture = tileTextures != null && tile < tileTextures.Length ? tileTextures[tile] : null;
            var image = new Rect(cell.x + 7f, cell.y + 1f, 35f, 50f);
            if (texture != null)
                GUI.DrawTexture(image, texture, ScaleMode.ScaleToFit);
            else
                GUI.Label(image, TileName(tile), tileStyle);
            GUI.Label(new Rect(cell.x, cell.y + 51f, cellWidth, 20f), $"×{count}", tileStyle);
            column++;
            if (column == columns)
            {
                GUILayout.EndHorizontal();
                column = 0;
            }
        }
        if (column != 0)
            GUILayout.EndHorizontal();
        if (!any)
            GUILayout.Label("基準を満たす候補なし", labelStyle);
    }

    private void DrawModeChoice()
    {
        float scale = OverlayScale;
        Matrix4x4 previous = GUI.matrix;
        bool enabled = GUI.enabled;
        try
        {
            GUI.matrix = previous * Matrix4x4.Scale(new Vector3(scale, scale, 1f));
            Rect viewport = new Rect(0f, 0f, Screen.width / scale, Screen.height / scale);
            Rect area = PanelRect(scale);
            area.center = viewport.center;
            Fill(viewport, new Color(0f, 0f, 0f, 0.32f));
            Fill(area, new Color(0.03f, 0.16f, 0.12f, 0.98f));
            GUI.Label(new Rect(area.x, area.y + 68f, area.width, 48f), "モードを選択", titleStyle);
            Rect button = new Rect(area.x + 96f, area.y + 140f, area.width - 192f, 68f);
            if (GUI.Button(button, "麻雀", modeButtonStyle))
                SelectMode(GameMode.Standard);
            button.y += 84f;
            GUI.enabled = enabled && go_global.g_player_num == 4;
            if (GUI.Button(button, "手牌予想麻雀", modeButtonStyle))
                SelectMode(GameMode.Prediction);
            GUI.enabled = enabled;
            if (go_global.g_player_num != 4)
                GUI.Label(new Rect(area.x, button.yMax + 8f, area.width, 40f), "手牌予想麻雀は4人対局で利用できます", titleStyle);
        }
        finally
        {
            GUI.enabled = enabled;
            GUI.matrix = previous;
        }
    }

    private void SelectMode(GameMode selected)
    {
        mode = selected;
        assistEnabled = selected == GameMode.Prediction;
        if (assistEnabled)
            LoadDangerMedia();
        RestoreBoardControls();
    }

    private void OnGUI()
    {
        if (ChoosingMode)
        {
            EnsureStyles();
            DrawModeChoice();
            return;
        }
        if (!CanShowOverlay())
            return;

        EnsureStyles();
        if (GUI.Button(AssistRect(), assistEnabled ? "予測アシスト：オン" : "予測アシスト：オフ", assistButtonStyle))
        {
            assistEnabled = !assistEnabled;
            showPanel = false;
            SyncDangerMusic();
        }
        if (!assistEnabled)
            return;

        if (GUI.Button(PredictionRect(), showPanel ? "手牌予測を閉じる" : "手牌予測", assistButtonStyle))
            showPanel = !showPanel;
        float scale = OverlayScale;
        Matrix4x4 previous = GUI.matrix;
        GUI.matrix = previous * Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        try
        {
            if (mode == GameMode.Prediction)
            {
                DrawBoardBadges(scale);
                DrawHandRisks(scale);
            }
            if (showPanel)
                DrawPanel(PanelRect(scale));
        }
        finally
        {
            GUI.matrix = previous;
        }
    }

    private void DrawPanel(Rect area)
    {
        Fill(area, new Color(0.03f, 0.16f, 0.12f, 0.98f));
        GUILayout.BeginArea(new Rect(area.x + 12f, area.y + 10f, area.width - 24f, area.height - 20f));
        GUILayout.Label("相手プレイヤーの手牌予測", titleStyle);
        if (roundEnded)
            GUILayout.Label("終局前の最終予測", labelStyle);
        if (error != null)
            GUILayout.Label("予測を取得できません。 " + error, labelStyle);
        if ((prediction == null || (!roundEnded && !HasCurrentPrediction)) && error == null)
            GUILayout.Label(roundEnded ? "この局の手番予測はありません" : "自分の手番の予測を待っています…", labelStyle);
        if (prediction != null && (roundEnded || HasCurrentPrediction))
        {
            int next = GUILayout.Toolbar(selectedOpponent, Array.ConvertAll(prediction.opponents,
                                                                           entry => $"{entry.seat + 1}P"), buttonStyle);
            if (next != selectedOpponent)
                scroll = Vector2.zero;
            selectedOpponent = next;
            Opponent entry = prediction.opponents[selectedOpponent];
            scroll = GUILayout.BeginScrollView(scroll);
            GUILayout.Label($"候補手牌（{entry.concealed_size}枚・推定）", labelStyle);
            DrawTiles(entry, area.width - 45f);
            GUILayout.Label(entry.progress_label ?? "まだ判断できません", labelStyle);
            GUILayout.Label(entry.progress_detail ?? "予測を更新してください。", labelStyle);
            GUILayout.Label("進行度は試験表示です。危険牌の的中精度は確認目標に達していません。", labelStyle);
            if (entry.routes != null && entry.routes.Length > 0)
                GUILayout.Label("手の狙い候補  " + string.Join("・", entry.routes), labelStyle);
            if (entry.risk_available && entry.risk_trials > 0 && entry.ron_risks.Length > 0)
            {
                showAllRisks = GUILayout.Toggle(showAllRisks, "手元の全牌のロン仮説を表示", buttonStyle);
                GUILayout.Label(RiskTiles(entry, showAllRisks), labelStyle);
            }
            GUILayout.EndScrollView();
        }
        GUILayout.EndArea();
    }

}
