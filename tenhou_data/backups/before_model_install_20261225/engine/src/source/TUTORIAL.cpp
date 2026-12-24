#include "../header/TUTORIAL.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <filesystem>
#include <string>
#include <array>
#include <stdio.h>
#include <regex>
#include <cmath>
#include <algorithm>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

namespace fs = std::filesystem;


// =========================================================
// Scenario クラスの実装
// =========================================================
Scenario::Scenario() {
    init();
}

int current_scenario = 0;

void Scenario::init() {
    msg = "";
    no_view = 1;
    gm = -1;
    pattern = "";
    exclusive_flag = false;
    fontsize = 24;
    fontcolor = 0xffffffff;
    backcolor = 0x000000c0;
    pos_x = 20;
    pos_y = 30;
    width = 450;
    height = 180;
}

bool Scenario::load(std::string file_name) {
    init();
    return true;
}

unsigned int HexStringToUInt(std::string str) {

    if (str.empty()) {
        return 0xFFFFFFFF; // エラー時はとりあえず白（あるいは0）を返す
    }

    // 先頭の "#" を除去（例: "#FF00AA" -> "FF00AA"）
    if (str[0] == '#') {
        str = str.substr(1);
    }
    // 先頭の "0x" や "0X" を除去（例: "0xFF00AA" -> "FF00AA"）
    else if (str.size() > 2 && str[0] == '0' && (str[1] == 'x' || str[1] == 'X')) {
        str = str.substr(2);
    }

    // 変換処理
    try {
        // 第3引数に「16」を指定して16進数として解析
        return static_cast<unsigned int>(std::stoul(str, nullptr, 16));
    }
    catch (const std::invalid_argument& e) {
        std::cerr << "エラー: 16進数として解釈できない文字が含まれています。値: [" << str << "]" << std::endl;
        return 0xFFFFFFFF;
    }
    catch (const std::out_of_range& e) {
        std::cerr << "エラー: 数値が unsigned int の範囲を超えています。値: [" << str << "]" << std::endl;
        return 0xFFFFFFFF;
    }
}

// =========================================================
// CSVから全メンバ変数を安全・確実にパースして読み込む
// =========================================================
int Tutorial::load_all_scenario(std::string dirnames[3]) {

    //std::cout << "DIR = [" << dirname << "]" << std::endl;

    all_scenarios.clear();
    int load_count = 0;
    int idx = 0;

    if (fs::exists(dirnames[0]))
        idx = 0;
    else if (fs::exists(dirnames[1]))
        idx = 1;
    else if (fs::exists(dirnames[2]))
        idx = 2;
    else
    {
        std::cerr << "DIRECTORY NOT FOUND" << std::endl;
        return 0;
    }

    //std::cout << "DIRECTORY FOUND" << std::endl;


    std::vector<fs::path> csv_files;

    // csvを集める
    for (const auto& entry : fs::recursive_directory_iterator(dirnames[idx])) {
        if (entry.is_regular_file() && entry.path().extension() == ".csv") {
            csv_files.push_back(entry.path());
        }
    }

    // ファイル名順
    std::sort(csv_files.begin(), csv_files.end());

    std::cout << "===== CSV ORDER =====" << std::endl;
    for (const auto& p : csv_files) {
        std::cout << p.filename().string() << std::endl;
    }
    std::cout << "=====================" << std::endl;

    // ソート後に読み込む
    for (const auto& path : csv_files) {

        std::ifstream ifs(path.string());
        if (!ifs.is_open()) continue;

        std::string line;
        Scenario current_sc;
        bool has_active_scenario = false;
        bool message_zone = false;

        while (std::getline(ifs, line)) {

            //std::cout << "LINE = [" << line << "]" << std::endl;

            if (line.empty() || line == "\r") continue;
            if (line.rfind("//", 0) == 0) continue; // コメント行を弾く
            if (line.back() == '\r') line.pop_back();

            std::stringstream ss(line);
            std::string key;
            std::getline(ss, key, ',');

            if (key == "gm") {
                // ガード：前のシナリオがあり、かつ gm や msg が有効な場合のみ保存する
                if (has_active_scenario && current_sc.gm != -1 && !current_sc.msg.empty()) {
                    all_scenarios.push_back(current_sc);
                    load_count++;
                }

                current_sc.init();
                message_zone = false;

                std::string gm_val;
                std::getline(ss, gm_val);

                if (!gm_val.empty()) {
                    try {
                        current_sc.gm = std::stoi(gm_val);
                    }
                    catch (...) {
                        current_sc.gm = -1; // 数字じゃなければ無効化
                    }
                }
            }

            if (key == "pattern" || key == "ptn") {
                std::string pattern_val;
                std::getline(ss, pattern_val);

                if (!pattern_val.empty() && current_sc.gm != -1) {
                    current_sc.pattern = pattern_val;
                    try {
                        current_sc.re = std::regex(pattern_val);
                        has_active_scenario = true; // 正規表現のコンパイルが成功したら有効
                    }
                    catch (...) {
                        has_active_scenario = false; // 正規表現が壊れていたら弾く
                    }
                }
                continue;
            }

            if ((key == "no_view" || key == "nov") && has_active_scenario) {
                std::string no_view_str;
                std::getline(ss, no_view_str);
                if (!no_view_str.empty()) current_sc.no_view = std::stoi(no_view_str);
                continue;
            }

            if ((key == "exclusive") && has_active_scenario) {
                std::string exclusive_flag_str;
                std::getline(ss, exclusive_flag_str);
                if (!exclusive_flag_str.empty()) current_sc.exclusive_flag = (bool)std::stoi(exclusive_flag_str);
                //std::cerr << "ex:" << current_sc.exclusive_flag << " " << exclusive_flag_str << std::endl;
                continue;
            }

            if (key == "pos" && has_active_scenario) {
                std::string x, y;
                std::getline(ss, x, ','); std::getline(ss, y);
                if (!x.empty()) current_sc.pos_x = std::stoi(x);
                if (!y.empty()) current_sc.pos_y = std::stoi(y);
                continue;
            }

            if (key == "size" && has_active_scenario) {
                std::string w, h;
                std::getline(ss, w, ','); std::getline(ss, h);
                if (!w.empty()) current_sc.width = std::stoi(w);
                if (!h.empty()) current_sc.height = std::stoi(h);
                continue;
            }

            if (key == "font" && has_active_scenario) {
                std::string fontsize_str, fcolor, bcolor;
                std::getline(ss, fontsize_str, ',');
                std::getline(ss, fcolor, ','); std::getline(ss, bcolor);
                if (!fontsize_str.empty()) current_sc.fontsize = std::stoi(fontsize_str);
                if (!fcolor.empty()) current_sc.fontcolor = HexStringToUInt(fcolor);
                if (!bcolor.empty()) current_sc.backcolor = HexStringToUInt(bcolor);
                continue;
            }

            if ((key == "message" || key == "msg") && has_active_scenario) {
                message_zone = true;
                continue;
            }

            // メッセージ本文の追加（不正な文字化け行や空行は追加しない）
            if (message_zone && has_active_scenario && !line.empty()) {
                if (!current_sc.msg.empty()) current_sc.msg += "\n";
                current_sc.msg += line;
            }
        }

        // 最後のブロックの安全チェックガード
        if (has_active_scenario &&
            current_sc.gm != -1 &&
            !current_sc.msg.empty())
        {
            //std::cout << "SAVE : " << current_sc.pattern << std::endl;
            all_scenarios.push_back(current_sc);
            load_count++;
        }
    }

    /*
    std::cout << "======================" << std::endl;
    std::cout << "Loaded " << load_count << " scenarios" << std::endl;

    for (size_t i = 0; i < all_scenarios.size(); i++)
    {
        std::cout
            << "gm=" << all_scenarios[i].gm
            << " pattern=" << all_scenarios[i].pattern
            << std::endl;
    }

    std::cout << "======================" << std::endl;
    */

    return load_count;
}

// =========================================================
// 🎯 ゲーム側から指定されたゲームモード(gm)用のシナリオを抽出する
// =========================================================
int Tutorial::set_gm(int gm)
{
    std::cout << "===== SET_GM ORDER =====" << std::endl;

    scenarios.clear();

    // ゲームモードに対応するシナリオだけ抽出
    for (size_t i = 0; i < all_scenarios.size(); i++) {

        if (all_scenarios[i].gm == std::abs(gm) ||
            all_scenarios[i].gm == -1 ||
            gm == -11)
        {
            scenarios.push_back(all_scenarios[i]);

            std::cout << "[SET_GM] "
                << scenarios.size() - 1
                << " : "
                << all_scenarios[i].msg
                << std::endl;
        }
    }

    // 新しいゲームモードなので先頭から開始
    current_scenario = 0;

    std::cout << "===== SCENARIOS AFTER SET_GM =====" << std::endl;

    for (size_t i = 0; i < scenarios.size(); i++) {
        std::cout << "SCENARIO[" << i << "] "
            << "no_view=" << scenarios[i].no_view
            << " exclusive=" << scenarios[i].exclusive_flag
            << " pattern=" << scenarios[i].pattern
            << " msg=" << scenarios[i].msg.substr(0, 20)
            << std::endl;
    }

    std::cout << "==================================" << std::endl;

    std::cout << "========================" << std::endl;

    return static_cast<int>(scenarios.size());
}

// =========================================================
// message と pattern の正規表現マッチング
// =========================================================
int Tutorial::check_scenario(const KOMA_DATA& current_km)
{
    int scn = 0; // 有効なシナリオ数

    // すでにチュートリアルを表示中なら、
    // 次のシナリオを消費しない
    if (!tms.empty()) {
        return 0;
    }

    // シナリオを上から順番にチェック
    for (size_t i = 0; i < scenarios.size(); i++) {

        if ((scenarios[i].no_view > 0) &&
            std::regex_search(koma_data_string, scenarios[i].re)) {

            // メッセージをセット
            set_message(scenarios[i]);

            // 実際に表示待ちに入れたシナリオだけ消費
            scenarios[i].no_view--;

            scn++;

            // 1回の判定では1シナリオだけ
            return scn;
        }
    }

    return scn;
}

// =========================================================
// 🎯 Unity通信用のコマンド送信（拡張GUI情報対応版）
// =========================================================
void Tutorial::call_scenario(int index) {
    if (index >= 0 && index < static_cast<int>(scenarios.size())) {
        Scenario& sc = scenarios[index];

        std::fprintf(stderr, "\n==================================================\n");
        std::fprintf(stderr, "【TUTORIAL MATCHED】\n%s\n", sc.msg.c_str());
        std::fprintf(stderr, "==================================================\n\n");
        fflush(stderr);

        // Unity通信用にメッセージ内の改行文字 '\n' を安全な '_br_' に一時置換します
        std::string safe_msg = sc.msg;
        std::replace(safe_msg.begin(), safe_msg.end(), '\n', ' '); // 改行をスペースにするか、Unity側が'_br_'等で受けるなら置換

        // 🚀 Unityに送る最強の1行GUIコマンド
        // 形式: tuto_gui [X] [Y] [幅] [高さ] [フォントサイズ] [文字色] [背景色] [メッセージテキスト]
        std::cout << "tuto_gui "
            << sc.pos_x << " "
            << sc.pos_y << " "
            << sc.width << " "
            << sc.height << " "
            << sc.fontsize << " "
            << sc.fontcolor << " "
            << sc.backcolor << " "
            << safe_msg << std::endl;

        std::cout << std::flush;
    }
}

void Tutorial::set_message(Scenario& sc)
{
    // すでにチュートリアルが表示待ちなら、新しいものを追加しない
    if (!tms.empty()) {
        return;
    }

    TutorialMessage tm_data;

    tm_data.msg = sc.msg;
    tm_data.fontsize = sc.fontsize;
    tm_data.fontcolor = sc.fontcolor;
    tm_data.backcolor = sc.backcolor;
    tm_data.pos_x = sc.pos_x;
    tm_data.pos_y = sc.pos_y;
    tm_data.width = sc.width;
    tm_data.height = sc.height;

    tms.push_back(tm_data);

    std::cout << "ADD : " << tm_data.msg << std::endl;
}