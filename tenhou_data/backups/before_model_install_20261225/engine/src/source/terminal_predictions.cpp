#include "terminal_predictions.h"

#ifdef __linux__
#include "RULES_and_MAKE_MOVE.h"
#include <array>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
extern bool verbose_flag;
extern char color_code_kd[][15];

namespace {
using Counts = std::array<unsigned char, 34>;
using Hands = std::array<Counts, 4>;

class PredictionWorker {
    int channel = -1;
    pid_t child = -1;
    bool unavailable = false;

    void close_worker() {
        if (channel >= 0) close(channel);
        channel = -1;
        if (child > 0) {
            kill(child, SIGKILL);
            while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
            child = -1;
        }
    }

    bool start() {
        const char* home = std::getenv("HOME");
        if (!home) return false;
        std::string python = std::string(home) + "/WSL/venv/bin/python";
        const char* relative = "src/source/peculiar/terminal_predictions.py";
        std::error_code ec;
        auto executable = std::filesystem::read_symlink("/proc/self/exe", ec);
        auto script = executable.parent_path().parent_path() / relative;
        if (ec || !std::filesystem::is_regular_file(script, ec)) script = relative;
        std::string path = script.string();
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair) != 0) return false;
        posix_spawn_file_actions_t actions;
        int err = posix_spawn_file_actions_init(&actions);
        if (!err) {
            err = posix_spawn_file_actions_adddup2(&actions, pair[1], STDIN_FILENO);
            if (!err) err = posix_spawn_file_actions_adddup2(&actions, STDERR_FILENO, STDOUT_FILENO);
            if (!err) err = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
            char no_cache[] = "-B";
            char* args[] = {python.data(), no_cache, path.data(), nullptr};
            pid_t pid;
            if (!err) err = posix_spawn(&pid, python.c_str(), &actions, nullptr, args, environ);
            if (!err) child = pid;
            posix_spawn_file_actions_destroy(&actions);
        }
        close(pair[1]);
        if (err) { close(pair[0]); return false; }
        channel = pair[0];
        return true;
    }

public:
    ~PredictionWorker() { close_worker(); }
    bool predict(const std::string& request, Hands& hands) {
        if (unavailable) return false;
        if ((channel >= 0 || start()) &&
            send(channel, request.data(), request.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(request.size())) {
            pollfd fd{channel, POLLIN, 0};
            int ready;
            do { ready = poll(&fd, 1, 30000); } while (ready < 0 && errno == EINTR);
            if (ready > 0) {
                auto size = recv(channel, hands.data(), sizeof(hands), MSG_TRUNC);
                if (size == sizeof(hands)) return true;
                if (size == 1) return false; // Model rejected this particular position.
            }
        }
        std::fprintf(stderr, "手牌予測を開始または継続できません。実手牌のみ表示します。\n");
        close_worker();
        unavailable = true;
        return false;
    }
};
}

bool print_terminal_predictions(RULES_and_MAKE_MOVE& board, FILE* output) {
    if (!verbose_flag || output != stderr || board.game_select != GM_MAHJONG) return false;
    auto first = board.mahjong_public_observation(0);
    if (first.empty()) return false;
    auto second = board.mahjong_public_observation(1);
    if (second.empty()) return false;
    static PredictionWorker worker;
    Hands predictions{};
    if (!worker.predict("[" + first + "," + second + "]", predictions)) return false;
    const bool color = isatty(fileno(output));
    const char* highlight = "\033[1;92m";
    for (int seat = 0; seat < 4; ++seat) {
        Counts actual{};
        auto remaining = predictions[seat];
        int matched = 0;
        int size = board.get_koma_data_size(seat);
        std::fprintf(output, "p%d,", seat + 1);
        for (int i = 0; i < size; ++i) {
            int tile = board.get_koma_data(seat, i) & 0x3f;
            const auto& name = board.koma_command_name[board.get_object_idx(tile)];
            bool hit = false;
            if (tile >= 1 && tile <= 34) {
                ++actual[tile - 1];
                if (remaining[tile - 1] > 0) {
                    --remaining[tile - 1];
                    ++matched;
                    hit = true;
                }
            }
            if (color) std::fputs(hit ? highlight : color_code_kd[seat], output);
            std::fprintf(output, "%s,", name.c_str());
            if (color) std::fputs("\033[0m", output);
        }
        std::fprintf(output, "\np%d',", seat + 1);
        for (int t = 0; t < 34; ++t) {
            for (int n = 0; n < predictions[seat][t]; ++n) {
                bool highlight_copy = color && n < actual[t];
                if (highlight_copy) std::fputs(highlight, output);
                std::fprintf(output, "%s,", board.koma_command_name[board.get_object_idx(t + 1)].c_str());
                if (highlight_copy) std::fputs("\033[0m", output);
            }
        }
        std::fprintf(output, "  Match rete: %.1f%% (%d/%d)\n", size ? 100.0 * matched / size : 0.0, matched, size);
    }
    return true;
}
#else
bool print_terminal_predictions(RULES_and_MAKE_MOVE&, FILE*) { return false; }
#endif
