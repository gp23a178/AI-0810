#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <regex>
#include "KOMA_DATA.h"

// ---------------------------------------------------------
// 1つのシナリオ用 csv ファイルのデータを格納するためのクラス
// ---------------------------------------------------------
class Scenario {
public:
    int gm;
    std::string msg;
    int no_view;    // 表示回数
    std::string pattern;
    std::regex re;
    bool exclusive_flag; // 排他フラグ true のときは同時に他のmsgは出さない

    // 表示レイアウト
    int fontsize;
    unsigned int fontcolor;
    unsigned int backcolor;
    int pos_x;
    int pos_y;
    int width;
    int height;

    Scenario();
    void init();
    bool load(std::string file_name);
};

class TutorialMessage {
public:
    std::string msg; // 表示するメッセージ
    int fontsize = 20;   // 表示フォントサイズ
    unsigned int fontcolor = 0xffffffff;  // 表示フォントカラー(RBGA)
    unsigned int backcolor = 0x000000c0;  // 背景カラー(RBGA)
    int pos_x = 50;    // 💡 確実に画面内に映るように初期値を -50 から 50 に変更
    int pos_y = 50;
    int width = 350;
    int height = 200;
};

// ---------------------------------------------------------
// 全てのシナリオを格納し、チュートリアルに必要な処理を行うクラス
// ---------------------------------------------------------
class Tutorial {
public:
    std::vector<Scenario> all_scenarios;
    std::vector<Scenario> scenarios;

    int load_all_scenario(string dirnames[3]);
    int set_gm(int gm);
    int check_scenario(const KOMA_DATA& current_km);
    void call_scenario(int index);
    void set_message(Scenario& sc);
    string koma_data_string;

    vector<TutorialMessage> tms;

    void print_all_scenarios() {
        for (size_t i = 0; i < all_scenarios.size(); i++) {
            std::cerr << "gm=" << all_scenarios[i].gm <<" nv=" << all_scenarios[i].no_view << " ex=" << all_scenarios[i].exclusive_flag << " pattern=" << all_scenarios[i].pattern << std::endl;
        }
    }

    void print_scenarios() {
        for (size_t i = 0; i < scenarios.size(); i++) {
            std::cerr << "gm=" << scenarios[i].gm << " pattern=" << scenarios[i].pattern << std::endl;
        }
    }

    void print_no_view() {
        std::cerr << "no_view = (";
        for (size_t i = 0; i < scenarios.size(); i++) {
            std::cerr << scenarios[i].no_view << " ";
        }
        std::cerr << ")" << std::endl;
    }
    void print_exclusive() {
        std::cerr << "exclusive= (";
        for (size_t i = 0; i < scenarios.size(); i++) {
            std::cerr << scenarios[i].exclusive_flag << " ";
        }
        std::cerr << ")" << std::endl;
    }
};