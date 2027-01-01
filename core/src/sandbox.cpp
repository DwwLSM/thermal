#include "thermal/sandbox.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace thermal {

namespace {

std::string trim_copy(std::string_view sv) {
    std::size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    std::size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

bool contains_forbidden_shell_meta(std::string_view cmd) {
    // Reject command chaining, subshells, pipes, and redirections to prevent allowlist bypass.
    for (std::size_t i = 0; i < cmd.size(); ++i) {
        const char ch = cmd[i];
        if (ch == ';' || ch == '|' || ch == '&' || ch == '`' || ch == '\n' || ch == '\r' ||
            ch == '>' || ch == '<') {
            return true;
        }
        if (ch == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(') {
            return true;
        }
    }
    return false;
}

bool matches_allowlist_entry(const std::string& trimmed_cmd, const std::string& allowed_raw) {
    const std::string allowed = trim_copy(allowed_raw);
    if (allowed.empty()) {
        return false;
    }
    if (trimmed_cmd == allowed) {
        return true;
    }
    if (trimmed_cmd.size() > allowed.size() &&
        trimmed_cmd.compare(0, allowed.size(), allowed) == 0) {
        const char next = trimmed_cmd[allowed.size()];
        return std::isspace(static_cast<unsigned char>(next)) != 0;
    }
    return false;
}

void append_capped(std::string& dst, const char* data, std::size_t len, std::size_t cap, bool& truncated) {
    if (dst.size() >= cap) {
        truncated = true;
        return;
    }
    const std::size_t remaining = cap - dst.size();
    if (len > remaining) {
        dst.append(data, remaining);
        truncated = true;
    } else {
        dst.append(data, len);
    }
}

}  // namespace

bool AllowlistSandbox::is_command_allowed(
    const std::string& command,
    const std::vector<std::string>& allowlist) const {
    const std::string trimmed = trim_copy(command);
    if (trimmed.empty() || contains_forbidden_shell_meta(trimmed)) {
        return false;
    }
    for (const auto& entry : allowlist) {
        if (matches_allowlist_entry(trimmed, entry)) {
            return true;
        }
    }
    return false;
}

CommandResult LocalCommandRunner::run(
    const CommandRequest& request,
    const std::vector<std::string>& allowlist) {
    CommandResult result{};
    const auto started = std::chrono::steady_clock::now();

    if (!sandbox_.is_command_allowed(request.command, allowlist)) {
        result.allowed = false;
        result.exit_code = -1;
        result.rejection_reason = "Command rejected by allowlist policy: " + request.command;
        return result;
    }
    result.allowed = true;

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE out_read = nullptr, out_write = nullptr;
    HANDLE err_read = nullptr, err_write = nullptr;

    if (!CreatePipe(&out_read, &out_write, &sa, 0) || !CreatePipe(&err_read, &err_write, &sa, 0)) {
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        if (err_read) CloseHandle(err_read);
        if (err_write) CloseHandle(err_write);
        result.exit_code = -1;
        result.stderr_text = "Failed to create process pipes";
        return result;
    }

    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(STARTUPINFOA);
    si.hStdOutput = out_write;
    si.hStdError = err_write;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.dwFlags |= STARTF_USESTDHANDLES;

    PROCESS_INFORMATION pi{};
    std::string cmd_line = "cmd.exe /c " + request.command;
    std::string work_dir = request.working_dir.empty()
        ? std::filesystem::current_path().string()
        : request.working_dir.string();

    BOOL created = CreateProcessA(
        nullptr,
        cmd_line.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        work_dir.c_str(),
        &si,
        &pi);

    CloseHandle(out_write);
    CloseHandle(err_write);

    if (!created) {
        CloseHandle(out_read);
        CloseHandle(err_read);
        result.exit_code = -1;
        result.stderr_text = "CreateProcessA failed for command: " + request.command;
        return result;
    }

    bool out_trunc = false;
    bool err_trunc = false;
    const std::size_t cap = request.max_output_bytes;

    auto drain_pipe = [](HANDLE pipe, std::string& target, std::size_t max_bytes, bool& truncated) {
        std::array<char, 4096> buf{};
        DWORD bytes_read = 0;
        while (ReadFile(pipe, buf.data(), static_cast<DWORD>(buf.size()), &bytes_read, nullptr) &&
               bytes_read > 0) {
            append_capped(target, buf.data(), static_cast<std::size_t>(bytes_read), max_bytes, truncated);
        }
    };

    std::thread out_thread(drain_pipe, out_read, std::ref(result.stdout_text), cap, std::ref(out_trunc));
    std::thread err_thread(drain_pipe, err_read, std::ref(result.stderr_text), cap, std::ref(err_trunc));

    const DWORD timeout_ms = request.timeout.count() > 0
        ? static_cast<DWORD>(request.timeout.count())
        : INFINITE;
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        result.timed_out = true;
        TerminateProcess(pi.hProcess, 124);
        WaitForSingleObject(pi.hProcess, 2000);
        result.exit_code = 124;
    } else {
        DWORD code = 1;
        if (GetExitCodeProcess(pi.hProcess, &code)) {
            result.exit_code = static_cast<int>(code);
        } else {
            result.exit_code = -1;
        }
    }

    out_thread.join();
    err_thread.join();

    CloseHandle(out_read);
    CloseHandle(err_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    result.output_truncated = out_trunc || err_trunc;
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        result.exit_code = -1;
        result.stderr_text = "Failed to create pipes";
        return result;
    }

    pid_t pid = fork();
    if (pid == 0) {
        if (!request.working_dir.empty()) {
            (void)chdir(request.working_dir.c_str());
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        execl("/bin/sh", "sh", "-c", request.command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }

    close(out_pipe[1]);
    close(err_pipe[1]);

    fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    bool out_open = true;
    bool err_open = true;
    bool truncated = false;
    const auto deadline = started + request.timeout;
    std::array<char, 4096> buf{};

    while (out_open || err_open) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            result.timed_out = true;
            kill(pid, SIGKILL);
            break;
        }
        auto remaining_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd fds[2]{};
        fds[0].fd = out_open ? out_pipe[0] : -1;
        fds[0].events = POLLIN;
        fds[1].fd = err_open ? err_pipe[0] : -1;
        fds[1].events = POLLIN;

        int rc = poll(fds, 2, static_cast<int>(std::min<std::int64_t>(remaining_ms, 100)));
        if (rc > 0) {
            if (out_open && (fds[0].revents & (POLLIN | POLLHUP))) {
                ssize_t n = read(out_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    append_capped(result.stdout_text, buf.data(), static_cast<std::size_t>(n),
                                  request.max_output_bytes, truncated);
                } else {
                    out_open = false;
                }
            }
            if (err_open && (fds[1].revents & (POLLIN | POLLHUP))) {
                ssize_t n = read(err_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    append_capped(result.stderr_text, buf.data(), static_cast<std::size_t>(n),
                                  request.max_output_bytes, truncated);
                } else {
                    err_open = false;
                }
            }
        }
    }

    close(out_pipe[0]);
    close(err_pipe[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    if (result.timed_out) {
        result.exit_code = 124;
    } else if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else {
        result.exit_code = -1;
    }
    result.output_truncated = truncated;
#endif

    const auto finished = std::chrono::steady_clock::now();
    result.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(finished - started).count();
    return result;
}

}  // namespace thermal
