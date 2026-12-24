#pragma once
#include "BOARD.h"

#if TF_MODE
#include "AZ_MCTS.h"
class AI : public AZ_MCTS
#else
class AI : public BOARD
#endif
{
public:
	
	int m_level = 2;							//AIの強さを表す変数(0は最弱, 1は強い, 2は最強を表す)
	int m_search_depth = 2;						//探索の深さ
	int m_AI_select = AI_NegaScout;				//プレイするゲームを指定する変数
	int m_ordering = 0;							//オーダリングを選択
	int m_ordering_depth = 2;					//オーダリングの深さ
	int m_po_thread_num = 1;						//プレイアウト並列数

	// AI.cpp から移動
	int leaf;
	double dResult;
	int result_value;

	AI& operator=(const AI& other) {
		if (this != &other) { //自己代入のチェック
			//既定クラス
			game_select = other.game_select;
			width = other.width;
			height = other.height;
			set_player_num(other.get_player_num());
			//legal = other.legal;
			//自身のクラス
			m_level = other.m_level;
			m_search_depth = other.m_search_depth;
			m_AI_select = other.m_AI_select;
			m_ordering = other.m_ordering;
			m_ordering_depth = other.m_ordering_depth;
			m_po_thread_num = other.m_po_thread_num;
			reset_Board(other.m_level); // 高速化を行うなら既定クラスの定義を行う方法もある（現状は debug_AIの冒頭処理のみなので高速化不要）
		}
		return *this; //チェーン代入のため自身の参照を返す
	}

	void set_AI_parameter(int level, int depth, int AI_select, int ordering, int ordering_depth);
	TE ComputerAI_ab(int player_name, bool uw_enable = true);  //コンピュータの手番処理

	//合法手取得
	vector <TE> GetAllMoves(int player_name, bool uw_enable = true);

	//NSOのため
	vector <TE> GetOneMoves(int player_name, bool uw_enable = true);

	//合法手の中からランダムな1手を抽出
	int GetRandomMovePointer(size_t legal_size);

	//合法手のあるプレイヤを探索
	int search_can_mov_player(int player_name)
	{
		int next_player = get_next_player(player_name);
		for (int i = 0; i < get_player_num(); i++) {
			if (check_legal_exist(next_player)) {
				return next_player;
			}
			next_player = get_next_player(next_player);
		}
		return -1; //検出できない場合負の値を返す
	}

	//AlphaBeta
	int AlphaBeta(int depth, int player_name, int alpha, int beta, TE* pmov);

	//NegaScout
	vector<int> NegaScout(int depth, int player_name, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//MinMax
	vector<int> MinMax(int depth, int player_name, TE* pmov, bool uw_enable = false);

	//ParanoidSearch
	vector<int> ParanoidSearch(int depth, int player_name, int primal_player, int prev_player, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//ParanoidScoutSearch
	vector<int> ParanoidScoutSearch(int depth, int player_name, int primal_player, int prev_player, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//BestReply
	vector<int> BestReply(int depth, int player_name, int primal_player, int prev_player, int target_player, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//BestReply
	vector<int> BestReplyScout(int depth, int player_name, int primal_player, int prev_player, int target_player, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//MaxBeta
	vector<int> MaxBeta(int depth, int player_name, int alpha, int beta, TE* pmov, bool uw_enable = false);

	//MTD-f (Memory Test Drive)
	int MTD(int depth, int f, int player_name, TE* pmov);

	//不完全情報ゲーム用
	int IIG(int player_name, TE* pmov);

	//原始モンテカルロ(PMC)
	int PrimalMonteCarlo(int player_name,TE* pmov, bool uw_enable = false);

	//UCT(UCB 　applied to Trees)
	int UCT(int player_name, TE* pmov, bool uw_enable = false);
	double GetUCB(int playouts, int child_node_playouts,float child_node_value);
	int PlayOut(int player_name, int scope_player, int PlayoutLimit, bool uw_enable);

	void ordering(vector<TE>& legal_te, int player_name, int m_ordering);
	void random_ordering(vector<TE>& legal_te);
	void amount_ordering(vector<TE>& legal_te, int player_name);
	void size_ordering(vector<TE>& legal_te,int player_name);
	void value_ordering(vector<TE>& legal_te,int player_name);
	vector<int> ordering_count; 
	void ordering_sortDescending(vector<TE>& legal_te, vector<int>& ordering_count);
	void ordering_sortAscending(vector<TE>& legal_te, vector<int>& ordering_count);
};

class TreeNode : public AI{
public:
	//AI tmp_board;					// ノードに関連付けられたゲームの状態
	TE put_mov;						// ノードに関連付けられた行動
	TreeNode* parent;				// このノードの親ノードを示します。ルートノードの場合は親が存在しないため、デフォルトで nullptr となります。
	vector<TreeNode*> children;		// 子ノードのベクターを保持。このノードから展開された子ノードが格納される。
	int playouts;					// このノードのプレイアウト回数を追跡します。UCT アルゴリズムでは、各ノードの訪問回数が重要です。
	float value;						// このノードの累積報酬を追跡します。報酬はプレイアウトの結果から得られる評価を表します。

	//AIクラスのインスタンスと親ノードへのポインタを受け取り、ノードのプレイアウト回数と価値を初期化します。
	//TreeNode(AI tmp_board, TE put_mov = {}, TreeNode* parent = nullptr) : tmp_board(tmp_board),put_mov(put_mov),parent(parent), playouts(0), value(0) {}
	TreeNode(TE put_mov, TreeNode* parent = nullptr) : put_mov(put_mov),parent(parent), playouts(0), value(0) {}

	//ノードの展開関数
	void Expand(AI& board, TreeNode* Expand_node, int player_name, bool uw_enable = true);

	// デストラクタ
	~TreeNode() {
		// children リストの全ての子ノードを解放する
		for (TreeNode* child : children) {
			delete child;
		}
	}

	//ノード情報確認。デバッグ用
	void GetNode_information() {
		printf("\nノード情報：\n");
		printf("ノードのボード情報↓\n");
		//tmp_board.Print_Board(1);
		printf("子ノードの数：%d\n", (int)children.size());
		printf("子ノードのボード情報↓\n");
		//for (int i = 0; i < (int)children.size(); i++) {
		//	children[i] -> tmp_board.Print_Board(1);
		//}

		printf("playouts = %d\n",playouts);
		printf("value = %.1lf\n", value);

	}
};
